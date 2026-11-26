# VLM training

The default recipe trains a fresh Qwen3-VL-4B-Instruct LoRA for **3 epochs**. First complete [data preparation](data.md), then run the command for your benchmark:

```bash
source .venv-train/bin/activate

NPROC_PER_NODE=8 bash agentmem/agent/train.sh configs/agentmem/robomme.json
NPROC_PER_NODE=8 bash agentmem/agent/train.sh data/prepared/rmbench/actual_training_v1/train.json
NPROC_PER_NODE=8 bash agentmem/agent/train.sh data/prepared/robodojo_mem/actual_training_v1/train.json
NPROC_PER_NODE=8 bash agentmem/agent/train.sh data/prepared/libero_mem/actual_training_v1/train.json
```

The default global batch is 64: 8 GPUs × batch 4 × accumulation 2. Adjust the GPU count and accumulation in the configuration for your hardware. The launcher resumes complete checkpoints automatically.

## Short test

```bash
python -m agentmem.agent.smoke \
  --config data/prepared/libero_mem/actual_training_v1/train.json \
  --output outputs/libero_smoke --gpus 1 --steps 3
```

This uses up to 32 samples and saves a checkpoint in a separate output directory.

## Use your model

Pass the saved checkpoint to evaluation with `--vlm-adapter /path/to/checkpoint`. Use `--vla-checkpoint /path/to/export` to select a VLA export.

W&B defaults to offline mode. Set `WANDB_MODE=online WANDB_PROJECT=agentmem` to enable online tracking.

This repository includes VLM training and VLA inference. A unified **4-benchmark, 42-task VLM** is in training.
