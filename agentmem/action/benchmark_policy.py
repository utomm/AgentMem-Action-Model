"""Frozen benchmark observation and action contracts without trainer dependencies."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import sentencepiece as spm
import torch
import yaml

from .action_chunk import EndEffectorActionChunk
from .policy import ActionPolicy
from .pose import EndEffectorPose


class BenchmarkPolicy:
    """Load the exported action model and its benchmark-specific preprocessing."""

    def __init__(self, checkpoint, benchmark, device='cuda:0'):
        self.root = Path(checkpoint)
        self.benchmark = benchmark
        self.metadata = yaml.safe_load((self.root / 'inference_metadata.yaml').read_text())
        config = yaml.safe_load((self.root / 'inference_config.yaml').read_text())
        self.processor = config['processor']
        self.stats = self.metadata['norm_stats']
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(self.root / 'paligemma_tokenizer.model'))
        self.policy = ActionPolicy(self.root, device)
        expected = {'robomme': ('delta', 'qpos'), 'rmbench': ('abs', 'qpos'),
                    'robodojo': ('abs', 'qpos'), 'libero_mem': ('delta', 'eef')}
        if (self.metadata['action_mode'], self.metadata['control_mode']) != expected[benchmark]:
            raise ValueError('Checkpoint action contract does not match this benchmark')

    def scale(self, value, key, inverse=False):
        """Normalize or denormalize [...,D] according to the frozen benchmark."""
        low = np.asarray(self.stats[key]['q01'], dtype=np.float32)
        high = np.asarray(self.stats[key]['q99'], dtype=np.float32)
        value = np.asarray(value, dtype=np.float32)
        if self.benchmark in ('rmbench', 'robodojo'):
            span = np.where(high - low < 1e-6, 1., high - low)
            return (value + 1) * span / 2 + low if inverse else (value - low) * 2 / span - 1
        if self.benchmark == 'robomme':
            span = high - low + 1e-6
            return (value + 1) / 2 * span + low if inverse else (value - low) / span * 2 - 1
        if inverse:
            return ((np.clip(value, -1, 1) + 1) * .5 * (high - low + 1e-8) + low).astype(np.float32)
        return ((np.clip(value, low, high) - low) / (high - low + 1e-8) * 2 - 1).astype(np.float32)

    def prepare(self, observation):
        """Return unbatched model arrays and the raw state for output conversion."""
        bimanual = self.benchmark in ('rmbench', 'robodojo')
        state = np.asarray(observation['state'] if bimanual else observation['observation/state'], dtype=np.float32)
        raw_images = ([observation['images'][k] for k in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')]
                      if bimanual else [observation[k] for k in ('observation/image', 'observation/wrist_image')])
        images = []
        for raw in raw_images:
            image = Image.fromarray(np.asarray(raw, dtype=np.uint8))
            if bimanual:
                image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR)
                images.append(np.asarray(image, dtype=np.float32) / 127.5 - 1)
            elif self.benchmark == 'robomme':
                ratio = max(image.width / 224, image.height / 224)
                w, h = int(image.width / ratio), int(image.height / ratio)
                resized = image.resize((w, h), Image.Resampling.BILINEAR)
                image = Image.new('RGB', (224, 224), 0)
                image.paste(resized, ((224 - w) // 2, (224 - h) // 2))
                images.append(np.asarray(image, dtype=np.float32) / 255 * 2 - 1)
            else:
                image = image.resize((224, 224), Image.Resampling.LANCZOS)
                images.append(np.asarray(image, dtype=np.float32) / 255 * 2 - 1)
        masks = [True] * len(images)
        if self.benchmark == 'libero_mem':
            pose = EndEffectorPose(translation=state[:3], rotation=state[3:9], rotation_type='rot6d')
            state = np.concatenate([pose.translation, pose.to_rotation('rot6d'), state[9:10]]).astype(np.float32)
            normalized = self.scale(np.pad(state, (0, 32 - len(state))), 'state')
            images.append(np.full_like(images[0], -1)); masks.append(False)
        else:
            normalized = np.pad(self.scale(state, 'state'), (0, 32 - len(state)))
        prompt = observation['prompt']
        cleaned = prompt.strip().replace('_', ' ').replace('\n', ' ')
        if self.processor.get('preformatted_prompt', False):
            ids = self.tokenizer.encode(prompt, add_bos=True)
        elif self.processor.get('discrete_state_input', True):
            bins = np.digitize(normalized, bins=np.linspace(-1, 1, 257)[:-1]) - 1
            text = f"Task: {cleaned}, State: {' '.join(map(str, bins))};\nAction: "
            ids = self.tokenizer.encode(text, add_bos=True)
        else:
            ids = self.tokenizer.encode(cleaned, add_bos=True) + self.tokenizer.encode('\n')
        length = self.processor['max_token_length']
        mask = [True] * min(len(ids), length) + [False] * max(0, length - len(ids))
        ids = ids[:length] + [0] * max(0, length - len(ids))
        return dict(images=np.stack(images), image_masks=np.asarray(masks), state=normalized,
                    tokenized_prompt=np.asarray(ids), tokenized_prompt_mask=np.asarray(mask)), state

    def recover(self, actions, state):
        """Convert normalized [H,32] predictions to native environment commands."""
        if self.benchmark == 'libero_mem':
            actions = self.scale(actions, 'actions', True)
            clipped_state = self.scale(self.scale(np.pad(state, (0, 22)), 'state'), 'state', True)
            ref = EndEffectorPose(translation=clipped_state[:3], rotation=clipped_state[3:9], rotation_type='rot6d')
            poses = EndEffectorActionChunk.from_xyz_rot6d(actions[:, :9]).to_absolute_chunking(ref)
            return np.asarray([np.concatenate([p.translation, p.to_rotation('rot6d'), a[9:10]])
                               for p, a in zip(poses.poses, actions)], dtype=np.float32)
        dim = 8 if self.benchmark == 'robomme' else 14
        actions = self.scale(actions[:, :dim], 'actions', True)
        if self.benchmark == 'robomme':
            actions[:, :7] += state[:7]
        return actions.astype(np.float32)

    def infer(self, observation, noise=None):
        """Predict a native action chunk from one websocket observation dictionary."""
        arrays, state = self.prepare(observation)
        tensors = {k: torch.from_numpy(v[None]) for k, v in arrays.items()}
        actions = self.policy.predict(**tensors, noise=noise).float().cpu().numpy()[0]
        return {'actions': self.recover(actions, state)}
