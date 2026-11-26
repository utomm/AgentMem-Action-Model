"""Run a processed observation NPZ through a standalone action checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .policy import ActionPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    policy = ActionPolicy(args.checkpoint, args.device)
    with np.load(args.inputs, allow_pickle=False) as data:
        inputs = {name: torch.from_numpy(data[name]) for name in ["images", "image_masks", "state", "tokenized_prompt", "tokenized_prompt_mask"]}
        noise = torch.from_numpy(data["noise"]) if "noise" in data.files else None
    actions = policy.predict(**inputs, noise=noise)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, actions.float().cpu().numpy())


if __name__ == "__main__":
    main()
