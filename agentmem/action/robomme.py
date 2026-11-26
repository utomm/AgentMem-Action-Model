"""RoboMME observation/action conversion for the exported raw Pi0.5 policy."""

from pathlib import Path

import numpy as np
from PIL import Image
import sentencepiece as spm
import torch
import yaml

from .policy import ActionPolicy


class RoboMMEPolicy:
    """Preserve the ego/wrist, quantile-normalization and delta-qpos contract."""

    def __init__(self, checkpoint, device="cpu"):
        root = Path(checkpoint)
        self.policy = ActionPolicy(root, device)
        metadata = yaml.safe_load((root / "inference_metadata.yaml").read_text())
        processor = yaml.safe_load((root / "inference_config.yaml").read_text())["processor"]
        if metadata["action_mode"] != "delta" or metadata["control_mode"] != "qpos":
            raise ValueError("Expected the RoboMME delta-qpos checkpoint")
        if not processor["preformatted_prompt"] or processor["discrete_state_input"]:
            raise ValueError("Expected preformatted RoboMME prompts")
        self.stats = metadata["norm_stats"]
        self.max_tokens = processor["max_token_length"]
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(root / "paligemma_tokenizer.model"))

    def predict(self, ego, wrist, state, prompt, noise=None):
        """Return absolute joint/gripper commands for one observation.

        Args:
            ego: Uint8 [H,W,3] head image.
            wrist: Uint8 [H,W,3] wrist image.
            state: Float [8] current joint/gripper state.
            prompt: Already serialized task/subgoal/steering string.
            noise: Optional float tensor [1,horizon,32].

        Returns:
            Float32 [horizon,8] absolute joint/gripper commands.
        """
        images = []
        for value in [ego, wrist]:
            image = Image.fromarray(np.asarray(value, dtype=np.uint8))
            ratio = max(image.width / 224, image.height / 224)
            width, height = int(image.width / ratio), int(image.height / ratio)
            resized = image.resize((width, height), Image.Resampling.BILINEAR)
            padded = Image.new("RGB", (224, 224), 0)
            padded.paste(resized, ((224 - width) // 2, (224 - height) // 2))
            images.append(np.asarray(padded, dtype=np.float32) / 255 * 2 - 1)
        state = np.asarray(state, dtype=np.float32)
        low = np.asarray(self.stats["state"]["q01"], dtype=np.float32)
        span = np.asarray(self.stats["state"]["q99"], dtype=np.float32) - low + 1e-6
        normalized = np.pad((state - low) / span * 2 - 1, (0, 24))
        ids = self.tokenizer.encode(prompt, add_bos=True)[:self.max_tokens]
        mask = [True] * len(ids) + [False] * (self.max_tokens - len(ids))
        ids += [0] * (self.max_tokens - len(ids))
        output = self.policy.predict(
            torch.from_numpy(np.stack(images)[None]), torch.ones(1, 2, dtype=torch.bool),
            torch.from_numpy(normalized[None]), torch.tensor([ids]), torch.tensor([mask]), noise,
        ).float().cpu().numpy()[0, :, :8]
        low = np.asarray(self.stats["actions"]["q01"], dtype=np.float32)
        span = np.asarray(self.stats["actions"]["q99"], dtype=np.float32) - low + 1e-6
        actions = (output + 1) / 2 * span + low
        actions[:, :7] += state[:7]
        return actions.astype(np.float32)
