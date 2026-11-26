"""Inference on already processed tensors, independent of EVA and its trainer."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import Pi0, Pi0Config


class ActionPolicy:
    """Load the complete exported Pi0.5 action model without training code."""

    def __init__(self, checkpoint, device="cpu"):
        root = Path(checkpoint)
        self.config = json.loads((root / "config.json").read_text())
        if self.config["model_type"] != "eva_openpi" or self.config.get("vlm_backend"):
            raise ValueError("Only self-contained EVA OpenPI exports are supported")
        config = Pi0Config(
            dtype=self.config["pi_dtype"],
            paligemma_variant=self.config["paligemma_variant"],
            action_expert_variant=self.config["action_expert_variant"],
            siglip_config=self.config["siglip_config"],
            action_dim=self.config["action_dim"],
            action_horizon=self.config["action_horizon"],
            pi05=self.config["pi05"],
        )
        with torch.device("meta"):
            self.model = Pi0(config)
        index = root / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        weights = {}
        for filename in files:
            for name, value in load_file(root / filename).items():
                if not name.startswith("model."):
                    raise ValueError(f"Unexpected checkpoint tensor: {name}")
                key = name.removeprefix("model.")
                if key in weights:
                    raise ValueError(f"Duplicate tensor: {key}")
                weights[key] = value
        self.model.load_state_dict(weights, strict=True, assign=True)
        self.model.to(device=device, dtype=self.model.embed_dtype).eval()
        self.device = torch.device(device)

    @torch.inference_mode()
    def predict(self, images, image_masks, state, tokenized_prompt, tokenized_prompt_mask, noise=None):
        """Predict normalized padded actions using the checkpoint's Euler step count.

        Args:
            images: Float [B,V,224,224,3] in [-1,1], already preprocessed.
            image_masks: Bool [B,V].
            state: Float [B,D], already normalized and padded.
            tokenized_prompt: Integer [B,T], PaliGemma tokens.
            tokenized_prompt_mask: Bool [B,T].
            noise: Optional float [B,H,D] for reproducible sampling.

        Returns:
            Float [B,H,D] normalized actions; NOT environment-ready commands.
        """
        tensors = [images, image_masks, state, tokenized_prompt, tokenized_prompt_mask]
        return self.model.sample_actions(
            *(t.to(self.device) for t in tensors),
            num_steps=self.config["inference_cfg"]["num_steps"],
            noise=noise.to(self.device) if noise is not None else None,
        )
