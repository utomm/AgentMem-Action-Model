# AgentMem

[Paper](https://arxiv.org/abs/2609.11308) | [Project website](https://agent-mem-action-model.github.io/) | [Models & annotations](https://huggingface.co/collections/you2who/agentmem-models-and-annotations-6b07deecb14d1c8e0abb5070)

**AgentMem** combines a vision-language Agent with persistent memory and an Action model for robot control. This repository, **agent-mem-act**, provides VLM training and local evaluation on RoboMME, RMBench, RoboDojo-Mem and LIBERO-Mem.

## Setup

Follow [installation](docs/installation.md), then download the models for your benchmark:

```bash
python -m agentmem.assets --benchmarks robomme --components base vlm vla
```

The default is our [4-in-1 VLM](https://huggingface.co/you2who/AgentMem-4in1-VLM): one shared LoRA for all four benchmarks and 42 tasks. Download it once; each benchmark keeps its own VLA and annotations. The previous per-benchmark VLMs remain available with `--vlm-variant benchmark` on both download and evaluation commands.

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

The default VLM recipe trains a fresh LoRA from Qwen3-VL-4B-Instruct for 3 epochs. See [training](docs/training.md) for other benchmarks and a short test. The shared 4-in-1 checkpoint is trained for 3 epochs.

## Results

| Benchmark | Episodes | Per-benchmark VLM SR | 4-in-1 VLM SR | Difference |
|---|---:|---:|---:|---:|
| RoboMME | 800/800 | 70.13% | 66.63% | −3.50 pp |
| LIBERO-Mem | 1000/1000 | 54.10% | 56.20% | +2.10 pp |
| RMBench | 1000/1000 | 62.70% | 63.40% | +0.70 pp |
| RoboDojo-Mem | 300/300 | 30.33% | 32.33% | +2.00 pp |

RoboMME and LIBERO-Mem use up to three generation attempts for invalid Agent outputs. RMBench and RoboDojo retain completed original cases; RoboDojo resumed cases use this retry policy. Six unstable sorting layouts count as failures (sorting: 1/50; overall: 97/300). LIBERO-Mem uses hold-v1 without action striding; relaxed SR is **57.80%** and completion is **77.84%**.

## Files

- `agentmem/`: Agent training, memory, VLA inference and evaluation clients.
- `configs/`: Training, evaluation and model-download configurations.
- `environments/`: Four simulator-fork submodules.
- `models/`, `data/`, `outputs/`: Local models, datasets and run outputs.

## License

AgentMem-authored code uses [CC BY 4.0](LICENSE). Third-party components retain their original licenses; see [NOTICE](NOTICE) and [licenses/](licenses/).
