"""Train Qwen multimodal LoRA adapters on the official RoboMME MemER dataset."""

import argparse
import errno
import hashlib
import importlib.metadata
import json
import shutil
import math
import os
import random
import socket
import subprocess
from collections import OrderedDict
from pathlib import Path

import av
import numpy as np
import torch
from numpy._core.multiarray import _reconstruct
from agentmem.agent.overlay_reader import OverlayDataset
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from qwen_vl_utils import fetch_image, fetch_video, vision_process
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler
from torchvision.io import video as torchvision_video
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer import set_rng_state_for_device
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.training_args import ParallelMode

DEFAULTS = {
    "expected_global_batch_size": 64,
    "num_train_epochs": 2,
    "init_adapter_path": None,
    "learning_rate": 1e-4,
    "weight_decay": 0.1,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_epsilon": 1e-8,
    "max_grad_norm": 1.0,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "max_length": 3200,
    "image_max_tokens": 256,
    "video_max_tokens": 64,
    "video_max_frames": 10,
    "save_steps": 100,
    "save_total_limit": 2,
    "logging_steps": 100,
    "dataset_num_workers": 4,
    "video_cache_size": 8,
    "seed": 42,
    "data_seed": 42,
    "eval_dataset_path": None,
    "eval_dataset_index_path": None,
    "eval_steps": 1000,
    "media_roots": None,
}

_ORIGINAL_AV_OPEN = av.open
_ORIGINAL_READ_FROM_STREAM = torchvision_video._read_from_stream


class _SingleThreadVideoFrame:
    def __init__(self, frame):
        self.frame = frame

    def __getattr__(self, name):
        return getattr(self.frame, name)

    def to_rgb(self):
        return self.frame.to_rgb(threads=1)


def read_video_single_thread(ele):
    """Use qwen-vl-utils' torchvision reader with one FFmpeg decoder thread."""
    original_open = av.open
    original_read_from_stream = torchvision_video._read_from_stream

    def open_single_thread(*args, **kwargs):
        container = _ORIGINAL_AV_OPEN(*args, **kwargs)
        for stream in container.streams.video:
            stream.thread_count = 1
        return container

    def read_from_stream_single_thread(*args, **kwargs):
        frames = _ORIGINAL_READ_FROM_STREAM(*args, **kwargs)
        return [_SingleThreadVideoFrame(frame) if isinstance(frame, av.VideoFrame) else frame for frame in frames]

    av.open = open_single_thread
    torchvision_video._read_from_stream = read_from_stream_single_thread
    try:
        return vision_process._read_video_torchvision(ele)
    finally:
        av.open = original_open
        torchvision_video._read_from_stream = original_read_from_stream


def sha256(path):
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class JsonlDataset(OverlayDataset):
    """Load a task subset of the shared overlay through its byte-offset index."""

    def __init__(self, data_path, index_path=None, media_roots=None):
        super().__init__(Path(data_path).parent, media_roots=media_roots)
        if index_path is not None:
            self.index = np.load(index_path, mmap_mode="r")

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["_line_number"] = index + 1
        return sample


class RankBatchSampler(Sampler):
    """Match Swift's rank sharding while preserving incomplete per-rank batches."""

    def __init__(self, dataset_size, batch_size, seed):
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        total_size = math.ceil(self.dataset_size / world_size) * world_size
        indices += indices[: total_size - self.dataset_size]
        indices = indices[rank:total_size:world_size]
        for start in range(0, len(indices), self.batch_size):
            yield indices[start : start + self.batch_size]

    def __len__(self):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        samples = math.ceil(self.dataset_size / world_size)
        return math.ceil(samples / self.batch_size)

    def set_epoch(self, epoch):
        self.epoch = epoch


class EpochDataLoader(DataLoader):
    """Forward Trainer epoch changes to the rank-aware batch sampler."""

    def set_epoch(self, epoch):
        self.batch_sampler.set_epoch(epoch)


class SwiftParityTrainer(Trainer):
    """Use the official Swift rank sharding rather than padding distributed samples."""

    def get_train_dataloader(self):
        sampler = RankBatchSampler(len(self.train_dataset), self.args.per_device_train_batch_size, self.args.data_seed)
        return EpochDataLoader(
            self.train_dataset,
            batch_sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=self.args.dataloader_persistent_workers,
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Precompute Qwen3-VL mRoPE positions with Swift's per-timestamp video grids."""
        mm_token_type_ids = inputs.pop("mm_token_type_ids")
        video_grid_thw = inputs.get("video_grid_thw")
        position_video_grid = None
        if video_grid_thw is not None:
            position_video_grid = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            position_video_grid[:, 0] = 1
        base_model = self.model.get_base_model()
        position_ids, _ = base_model.model.get_rope_index(
            inputs["input_ids"],
            mm_token_type_ids,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=position_video_grid,
            attention_mask=inputs.get("attention_mask"),
        )
        inputs["position_ids"] = position_ids
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

    def _load_optimizer_and_scheduler(self, checkpoint):
        """Restore trusted local optimizer state despite the fixed Torch 2.5 runtime."""
        if checkpoint is None:
            return
        require_complete_checkpoint(checkpoint, self.args.output_dir)
        if self.is_deepspeed_enabled:
            scheduler_path = Path(checkpoint) / "scheduler.pt"
            self.lr_scheduler.load_state_dict(torch.load(scheduler_path, weights_only=True))
            return
        optimizer_path = Path(checkpoint) / "optimizer.pt"
        scheduler_path = Path(checkpoint) / "scheduler.pt"
        self.optimizer.load_state_dict(
            torch.load(
                optimizer_path,
                map_location=self.args.device if self.args.world_size > 1 else "cpu",
                weights_only=True,
            )
        )
        self.lr_scheduler.load_state_dict(torch.load(scheduler_path, weights_only=True))

    def _load_rng_state(self, checkpoint):
        """Restore only this run's marked local RNG state with a minimal NumPy allowlist."""
        if checkpoint is None:
            return
        require_complete_checkpoint(checkpoint, self.args.output_dir)
        rng_name = f"rng_state_{self.args.process_index}.pth" if self.args.world_size > 1 else "rng_state.pth"
        rng_path = Path(checkpoint) / rng_name
        numpy_globals = [
            _reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
        with torch.serialization.safe_globals(numpy_globals):
            state = torch.load(rng_path, weights_only=True)
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.random.set_rng_state(state["cpu"])
        if torch.cuda.is_available():
            set_rng_state_for_device(
                "CUDA",
                torch.cuda,
                state,
                self.args.parallel_mode == ParallelMode.DISTRIBUTED,
            )


class JsonlLogCallback(TrainerCallback):
    """Append main-rank Trainer metrics to a durable JSONL stream."""

    def __init__(self, output_dir):
        self.path = Path(output_dir) / "train_metrics.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            row = {"step": state.global_step, "epoch": state.epoch, **(logs or {})}
            try:
                with self.path.open("a") as stream:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
            except OSError as error:
                if error.errno not in (errno.EDQUOT, errno.ENOSPC):
                    raise
                print(json.dumps({"metrics_write_error": str(error), "metrics": row}), flush=True)


class CheckpointCompleteCallback(TrainerCallback):
    """Mark a checkpoint resumable only after every rank finishes saving its state."""

    def on_save(self, args, state, control, **kwargs):
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if state.is_world_process_zero:
            checkpoint = Path(args.output_dir) / f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
            required = [
                checkpoint / "adapter_model.safetensors",
                checkpoint / "trainer_state.json",
                checkpoint / "scheduler.pt",
            ]
            rng_files = (
                [checkpoint / "rng_state.pth"]
                if args.world_size == 1
                else [checkpoint / f"rng_state_{rank}.pth" for rank in range(args.world_size)]
            )
            if not all(path.is_file() for path in required + rng_files):
                raise RuntimeError(f"Incomplete checkpoint files at {checkpoint}")
            if args.deepspeed:
                tag = checkpoint / f"global_step{state.global_step}"
                optimizer_shards = list(tag.glob("*optim_states.pt"))
                if len(optimizer_shards) < args.world_size:
                    raise RuntimeError(f"Incomplete DeepSpeed optimizer shards at {tag}")
            elif not (checkpoint / "optimizer.pt").is_file():
                raise RuntimeError(f"Missing optimizer state at {checkpoint}")
            marker = {"global_step": state.global_step, "world_size": args.world_size}
            marker_path = checkpoint / "checkpoint_complete.json"
            temporary_marker = marker_path.with_suffix(".json.tmp")
            temporary_marker.write_text(json.dumps(marker) + "\n")
            os.replace(temporary_marker, marker_path)


class PreserveEpochCheckpoints(TrainerCallback):
    """Keep full checkpoints at the ends of epochs three and four."""

    def on_epoch_end(self, args, state, control, **kwargs):
        if round(state.epoch) in (3, 4):
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        epoch = round(state.epoch)
        if epoch not in (3, 4) or abs(state.epoch - epoch) > 1e-6:
            return
        if state.is_world_process_zero:
            source = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            target = Path(args.output_dir) / "epoch_checkpoints" / f"epoch-{epoch}" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copytree(source, target)
            assert (target / "checkpoint_complete.json").is_file()
            (target.parent / "epoch.json").write_text(json.dumps({"epoch": epoch, "step": state.global_step, "checkpoint": str(target)}))
        if torch.distributed.is_initialized():
            torch.distributed.barrier()


class StopAfterSaveCallback(TrainerCallback):
    """Stop a smoke process after a chosen completed checkpoint without changing its horizon."""

    def __init__(self, stop_after_step):
        self.stop_after_step = stop_after_step

    def on_save(self, args, state, control, **kwargs):
        if self.stop_after_step and state.global_step >= self.stop_after_step:
            control.should_training_stop = True
        return control


def get_last_complete_checkpoint(output_dir):
    """Return the newest checkpoint with an explicit post-save completion marker."""
    checkpoints = []
    for path in Path(output_dir).glob(f"{PREFIX_CHECKPOINT_DIR}-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
            marker = json.loads((path / "checkpoint_complete.json").read_text())
            trainer_state = json.loads((path / "trainer_state.json").read_text())
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            continue
        if marker["global_step"] == step == trainer_state["global_step"]:
            checkpoints.append((step, path))
    return str(max(checkpoints)[1]) if checkpoints else None


def require_complete_checkpoint(path, output_dir):
    """Reject explicit resume targets that may have been interrupted while saving."""
    checkpoint = Path(path).resolve()
    output = Path(output_dir).resolve()
    if checkpoint.parent != output:
        raise ValueError(f"Checkpoint is outside this run's output directory: {checkpoint}")
    expected_step = int(checkpoint.name.rsplit("-", 1)[1])
    marker = checkpoint / "checkpoint_complete.json"
    if not marker.is_file():
        raise ValueError(f"Checkpoint has no completion marker: {checkpoint}")
    marker_state = json.loads(marker.read_text())
    if marker_state["global_step"] != expected_step:
        raise ValueError(f"Checkpoint marker step mismatch: {checkpoint}")
    trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    if trainer_state["global_step"] != expected_step:
        raise ValueError(f"Trainer state step mismatch: {checkpoint}")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if marker_state["world_size"] != world_size:
        raise ValueError(f"Checkpoint world size mismatch: {checkpoint}")
    return str(checkpoint)


class MemerCollator:
    """Expand official MemER media and grounding fields into supervised Qwen tensors."""

    def __init__(self, processor, config, enforce_length=True):
        self.processor = processor
        self.config = config
        self.enforce_length = enforce_length
        self.patch_size = processor.image_processor.patch_size
        self.image_tag = "<|vision_start|><|image_pad|><|vision_end|>"
        self.video_tag = "<|vision_start|><|video_pad|><|vision_end|>"
        self.video_cache = OrderedDict()

    def fetch_cached_video(self, path):
        """Cache deterministic qwen-vl-utils video samples within one worker."""
        cached = self.video_cache.pop(path, None)
        if cached is None:
            cached = fetch_video(
                {"video": path},
                image_patch_size=self.patch_size,
                return_video_sample_fps=True,
                return_video_metadata=True,
            )[0]
        self.video_cache[path] = cached
        while len(self.video_cache) > self.config["video_cache_size"]:
            self.video_cache.popitem(last=False)
        return cached

    def expand_bbox(self, sample):
        messages = [dict(message) for message in sample["messages"]]
        objects = sample["objects"]
        if objects["ref"]:
            raise ValueError(f"Non-empty objects.ref at line {sample['_line_number']}")
        images = sample["images"]
        if objects["bbox"] and not images:
            raise ValueError(f"Bounding boxes without images at line {sample['_line_number']}")
        width = height = None
        if objects["bbox"]:
            if isinstance(images[0], Image.Image):
                width, height = images[0].size
            else:
                with Image.open(images[0]) as image:
                    width, height = image.size
        boxes = []
        for box in objects["bbox"]:
            normalized = []
            for x, y in zip(box[::2], box[1::2]):
                normalized.extend([round(x / width * 1000), round(y / height * 1000)])
            points = ",".join(f"({x},{y})" for x, y in zip(normalized[::2], normalized[1::2]))
            boxes.append(f"<|box_start|>{points}<|box_end|>")
        box_index = 0
        for message in messages:
            parts = message["content"].split("<bbox>")
            if len(parts) > 1:
                output = parts[0]
                for part in parts[1:]:
                    if box_index >= len(boxes):
                        raise ValueError(f"Missing bbox at line {sample['_line_number']}")
                    output += boxes[box_index] + part
                    box_index += 1
                message["content"] = output
        if box_index != len(boxes):
            raise ValueError(f"Unused bbox at line {sample['_line_number']}")
        return messages

    def encode_sample(self, sample):
        messages = self.expand_bbox(sample)
        full_text = (
            self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            .replace("<image>", self.image_tag)
            .replace("<video>", self.video_tag)
        )
        prefix_text = (
            self.processor.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            .replace("<image>", self.image_tag)
            .replace("<video>", self.video_tag)
        )
        raw_full_ids = self.processor.tokenizer(full_text, add_special_tokens=False).input_ids
        raw_prefix_ids = self.processor.tokenizer(prefix_text, add_special_tokens=False).input_ids
        if raw_full_ids[: len(raw_prefix_ids)] != raw_prefix_ids:
            raise ValueError(f"Assistant prefix mismatch at line {sample['_line_number']}")
        images = [fetch_image({"image": path}, image_patch_size=self.patch_size) for path in sample["images"]]
        videos = []
        video_metadata = []
        for path in sample.get("videos", []):
            video, metadata = self.fetch_cached_video(path)
            videos.append(video)
            video_metadata.append(metadata)
        processor_args = {
            "text": [full_text],
            "images": images or None,
            "videos": videos or None,
            "return_tensors": "pt",
            "do_sample_frames": False,
        }
        if video_metadata:
            processor_args["video_metadata"] = video_metadata
        encoded = self.processor(**processor_args)
        length = encoded["input_ids"].shape[1]
        prefix_length = len(raw_prefix_ids) + length - len(raw_full_ids)
        if not 0 < prefix_length < length:
            raise ValueError(f"No assistant supervision at line {sample['_line_number']}")
        if self.enforce_length and length > self.config["max_length"]:
            raise ValueError(f"Unindexed overlength sample at line {sample['_line_number']}: {length}")
        labels = encoded["input_ids"].clone()
        labels[:, :prefix_length] = -100
        encoded["labels"] = labels
        encoded["_length"] = length
        encoded["_supervised_tokens"] = length - prefix_length
        return encoded

    def __call__(self, samples):
        rows = [self.encode_sample(sample) for sample in samples]
        batch = {}
        pad_keys = {"input_ids", "attention_mask", "mm_token_type_ids", "labels"}
        for key in set().union(*(row.keys() for row in rows)) - {"_length", "_supervised_tokens"}:
            if key in pad_keys:
                values = [row[key].squeeze(0) for row in rows if key in row]
                padding_value = -100 if key == "labels" else 0
                batch[key] = pad_sequence(values, batch_first=True, padding_value=padding_value)
            else:
                values = [row[key] for row in rows if key in row]
                batch[key] = torch.cat(values, dim=0)
        if not (batch["labels"] != -100).any(dim=1).all():
            raise ValueError("A batch item has no supervised assistant tokens")
        return batch


def merged_config(path):
    """Load a model config over the immutable official recipe defaults."""
    config = {**DEFAULTS, **json.loads(Path(path).read_text())}
    config["global_batch_size"] = (
        config["expected_world_size"] * config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    )
    if config.get("formal", True) and config["global_batch_size"] != config["expected_global_batch_size"]:
        raise ValueError(
            f"Expected global batch {config['expected_global_batch_size']}, got {config['global_batch_size']}"
        )
    return config


def write_effective_config(config, output_dir, targets):
    """Persist exact inputs and locked runtime versions without overwriting another run."""
    project_dir = Path(__file__).resolve().parent
    versions = {}
    for name in ("torch", "torchvision", "transformers", "peft", "accelerate", "wandb", "deepspeed"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    effective = {
        **config,
        "dataset_sha256": sha256(config["dataset_path"]),
        "dataset_manifest_sha256": sha256(config["dataset_manifest_path"]),
        "dataset_index_sha256": sha256(config["dataset_index_path"]),
        "requirements_sha256": sha256(project_dir / "requirements.txt"),
        "model_config_sha256": sha256(Path(config["model_path"]) / "config.json"),
        "lora_target_modules": targets,
        "versions": versions,
    }
    path = Path(output_dir) / "effective_config.json"
    text = json.dumps(effective, indent=2, sort_keys=True) + "\n"
    if path.exists():
        previous = json.loads(path.read_text())
        current = dict(effective)
        # Local cache locations change after preemption; content hashes remain mandatory.
        for key in ("dataset_path", "dataset_manifest_path", "dataset_index_path"):
            previous.pop(key)
            current.pop(key)
        if previous != current:
            raise ValueError(f"Effective config changed for existing run: {path}")
    path.write_text(text)
    runtime = {
        "host": socket.gethostname(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "rank": int(os.environ.get("RANK", "0")),
        "resume_from": os.environ.get("MEMER_RESUME_FROM", ""),
    }
    with (Path(output_dir) / "runtime_environment.jsonl").open("a") as stream:
        stream.write(json.dumps(runtime, sort_keys=True) + "\n")


def scan_dataset(config, processor):
    """Build a shared, audited max-length index before distributed training."""
    dataset = JsonlDataset(config["dataset_path"], media_roots=config["media_roots"])
    collator = MemerCollator(processor, config, enforce_length=False)
    kept = []
    dropped = []
    lengths = []
    supervised = []
    for index in range(len(dataset)):
        encoded = collator.encode_sample(dataset[index])
        length = encoded["_length"]
        lengths.append(length)
        supervised.append(encoded["_supervised_tokens"])
        if length <= config["max_length"]:
            kept.append(index + 1)
        else:
            dropped.append({"line_number": index + 1, "length": length})
        if (index + 1) % 100 == 0:
            print(json.dumps({"scanned": index + 1, "kept": len(kept), "dropped": len(dropped)}), flush=True)
    result = {
        "dataset_path": config["dataset_path"],
        "dataset_sha256": sha256(config["dataset_path"]),
        "source_samples": len(dataset),
        "max_length": config["max_length"],
        "kept_samples": len(kept),
        "kept_line_numbers": kept,
        "overlength_dropped": dropped,
        "scan_model_path": config["model_path"],
        "scan_model_config_sha256": sha256(Path(config["model_path"]) / "config.json"),
        "length_min": min(lengths),
        "length_max": max(lengths),
        "supervised_tokens_min": min(supervised),
        "supervised_tokens_max": max(supervised),
    }
    output = Path(config["dataset_index_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = np.asarray(kept, dtype=np.int64) - 1
    with output.open("wb") as stream:
        np.save(stream, np.asarray(dataset.index[selected]))
    output.with_suffix(".scan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if not isinstance(value, list)}, indent=2))


def main():
    """Validate, scan, or launch the configured AgentMem VLM training run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--disable-deepspeed", action="store_true")
    args = parser.parse_args()
    if not args.scan_only:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    config = merged_config(args.config)
    vision_process.IMAGE_MAX_TOKEN_NUM = config["image_max_tokens"]
    vision_process.VIDEO_READER_BACKENDS["torchvision"] = read_video_single_thread
    vision_process.VIDEO_MAX_TOKEN_NUM = config["video_max_tokens"]
    vision_process.FPS_MAX_FRAMES = config["video_max_frames"]
    set_seed(config["seed"])
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    if args.scan_only:
        scan_dataset(config, processor)
        return
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.max_steps < 0 and world_size != config["expected_world_size"]:
        raise ValueError(f"Expected world size {config['expected_world_size']}, got {world_size}")
    if not Path(config["dataset_index_path"]).is_file():
        raise FileNotFoundError("Run --scan-only before training")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    wandb_dir = output_dir / "wandb"
    wandb_dir.mkdir(exist_ok=True)
    os.environ["WANDB_DIR"] = str(wandb_dir)
    existing_checkpoint = get_last_complete_checkpoint(output_dir)
    resume = args.resume_from_checkpoint
    if resume == "auto":
        resume = require_complete_checkpoint(existing_checkpoint, output_dir) if existing_checkpoint else None
    elif resume is not None:
        resume = require_complete_checkpoint(resume, output_dir)
    elif resume is None and existing_checkpoint:
        raise ValueError(f"Existing checkpoint requires explicit resume: {existing_checkpoint}")
    os.environ["MEMER_RESUME_FROM"] = resume or ""
    model = AutoModelForImageTextToText.from_pretrained(
        config["model_path"], dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model.config.use_cache = False
    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and "language_model.layers." in name
    ]
    if not targets:
        raise ValueError("No language all-linear LoRA targets found")
    if config["init_adapter_path"]:
        model = PeftModel.from_pretrained(model, config["init_adapter_path"], is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=config["lora_rank"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
                target_modules=targets,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if int(os.environ.get("RANK", "0")) == 0:
        write_effective_config(config, output_dir, targets)
        processor.save_pretrained(output_dir)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=config["run_name"],
        num_train_epochs=config["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        adam_beta1=config["adam_beta1"],
        adam_beta2=config["adam_beta2"],
        adam_epsilon=config["adam_epsilon"],
        max_grad_norm=config["max_grad_norm"],
        lr_scheduler_type=config["lr_scheduler_type"],
        warmup_ratio=config["warmup_ratio"],
        bf16=True,
        tf32=False,
        optim="adamw_torch",
        gradient_checkpointing=False,
        save_strategy="steps",
        save_steps=config["save_steps"],
        save_total_limit=config["save_total_limit"],
        eval_strategy="steps" if config["eval_dataset_path"] else "no",
        eval_steps=config["eval_steps"],
        per_device_eval_batch_size=config["per_device_train_batch_size"],
        prediction_loss_only=True,
        load_best_model_at_end=bool(config["eval_dataset_path"]),
        metric_for_best_model="eval_loss" if config["eval_dataset_path"] else None,
        greater_is_better=False,
        save_only_model=False,
        logging_strategy="steps",
        logging_steps=config["logging_steps"],
        logging_first_step=True,
        report_to=["wandb"],
        dataloader_num_workers=config["dataset_num_workers"],
        dataloader_drop_last=False,
        dataloader_persistent_workers=True,
        remove_unused_columns=False,
        seed=config["seed"],
        data_seed=config["data_seed"],
        deepspeed=None if args.disable_deepspeed else str(Path(__file__).parent / "deepspeed_zero2.json"),
    )
    dataset = JsonlDataset(config["dataset_path"], config["dataset_index_path"], config["media_roots"])
    eval_dataset = (
        JsonlDataset(config["eval_dataset_path"], config["eval_dataset_index_path"], config["media_roots"])
        if config["eval_dataset_path"]
        else None
    )
    callbacks = [JsonlLogCallback(output_dir), CheckpointCompleteCallback(), PreserveEpochCheckpoints()]
    if args.stop_after_step:
        callbacks.append(StopAfterSaveCallback(args.stop_after_step))
    trainer = SwiftParityTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=MemerCollator(processor, config),
        processing_class=processor,
        callbacks=callbacks,
    )
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.save_model()
    trainer.save_state()
    if trainer.is_world_process_zero():
        (output_dir / "train_result.json").write_text(json.dumps(result.metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
