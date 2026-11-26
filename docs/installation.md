# Installation

Use Linux with an NVIDIA GPU. Run the following commands from the repository root. Model services and simulators use separate Python environments.

## Downloads

```bash
git submodule update --init --recursive
uv venv --python 3.11 .venv-download
uv pip install --python .venv-download/bin/python -e .
source .venv-download/bin/activate
hf auth login
```

## VLM inference

```bash
uv venv --python 3.11 .venv-agent
uv pip install --python .venv-agent/bin/python --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.7.0 torchvision==0.22.0
uv pip install --python .venv-agent/bin/python -r requirements/inference.txt
uv pip install --python .venv-agent/bin/python -e .
```

## VLA inference

```bash
uv venv --python 3.10 .venv-action
uv pip install --python .venv-action/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0
uv pip install --python .venv-action/bin/python -r agentmem/action/requirements.txt
uv pip install --python .venv-action/bin/python -e .
```

## VLM training

```bash
uv venv --python 3.11 .venv-train
uv pip install --python .venv-train/bin/python -r agentmem/agent/requirements.txt
uv pip install --python .venv-train/bin/python -e .
```

The training requirements use CUDA 12.1 for A100/H20. Choose a compatible PyTorch build for other GPUs. RoboDojo data preparation also needs `opencv-python-headless`.

## Simulators

Install each simulator and its assets according to the README in its submodule:

| Benchmark | Submodule | Suggested environment |
|---|---|---|
| RoboMME | `environments/robomme` | `.venv-robomme` |
| RMBench | `environments/rmbench` | `.venv-rmbench` |
| RoboDojo-Mem | `environments/robodojo` | `.venv-robodojo` |
| LIBERO-Mem | `environments/libero_mem` | `.venv-libero` |

For RoboDojo, install the policy adapter after initializing submodules:

```bash
python environments/robodojo/scripts/install_amam_overlay.py
```

RoboDojo evaluation also takes `--extensions /path/to/conveyor/extension`. LIBERO's local path configuration is generated automatically; set `LIBERO_CONFIG_PATH` to use your own configuration.
