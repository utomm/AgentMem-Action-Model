# AgentMem

[Paper](https://arxiv.org/abs/2609.11308) | [Project website](https://agent-mem-action-model.github.io/) | [Models & annotations](https://huggingface.co/collections/you2who/agentmem-models-and-annotations-6b07deecb14d1c8e0abb5070)

**AgentMem** combines a vision-language Agent with persistent memory and an Action model for robot control. This repository, **agent-mem-act**, provides VLM training and local evaluation on RoboMME, RMBench, RoboDojo-Mem and LIBERO-Mem.

## Setup

Follow [installation](docs/installation.md), then download the models for your benchmark:

```bash
python -m agentmem.assets --benchmarks robomme --components base vlm vla
```

Models and annotations are available in the [Hugging Face collection](https://huggingface.co/collections/you2who/agentmem-models-and-annotations-6b07deecb14d1c8e0abb5070). Each benchmark has separate VLM, VLA and annotation repositories.

## Evaluate

```bash
python -m agentmem.eval --benchmark robomme \
  --vlm-python .venv-agent/bin/python \
  --vla-python .venv-action/bin/python \
  --env-python .venv-robomme/bin/python \
  --tasks ButtonUnmaskSwap --episodes 1
```

VLM and VLA default to `cuda:0` and `cuda:1`. Set `--vlm-device` and `--vla-device` to choose devices, including a shared GPU with enough memory. Logs and videos are off by default; enable them with `--save-logs --save-video --output outputs/my_run`.

See [evaluation](docs/evaluation.md) for the other benchmarks.

## Train

Prepare the original data and our annotations using [data preparation](docs/data.md), then:

```bash
source .venv-train/bin/activate
NPROC_PER_NODE=8 bash agentmem/agent/train.sh configs/agentmem/robomme.json
```

The default VLM recipe trains a fresh LoRA from Qwen3-VL-4B-Instruct for 3 epochs. See [training](docs/training.md) for other benchmarks and a short test. A unified 4-benchmark, 42-task VLM is in training.

## Files

- `agentmem/`: Agent training, memory, VLA inference and evaluation clients.
- `configs/`: Training, evaluation and model-download configurations.
- `environments/`: Four simulator-fork submodules.
- `models/`, `data/`, `outputs/`: Local models, datasets and run outputs.

## License

AgentMem-authored code uses [CC BY 4.0](LICENSE). Third-party components retain their original licenses; see [NOTICE](NOTICE) and [licenses/](licenses/).
