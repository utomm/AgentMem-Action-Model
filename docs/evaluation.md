# Evaluation

After [installation](installation.md) and [model download](data.md), run:

```bash
python -m agentmem.eval --benchmark robomme \
  --vlm-python .venv-agent/bin/python \
  --vla-python .venv-action/bin/python \
  --env-python .venv-robomme/bin/python \
  --tasks ButtonUnmaskSwap --episodes 1
```

The command starts both model services, runs the simulator and prints the results. Model paths are selected automatically from the asset configuration. All four environments use the shared 4-in-1 VLM by default, with their original benchmark-specific VLA. Use `--vlm-variant benchmark` for the previous VLM, or `--vlm-adapter` for any local adapter.

## Other benchmarks

Use the same command with the following arguments:

| Benchmark | `--benchmark` | `--env-python` | Example `--tasks` |
|---|---|---|---|
| RoboMME | `robomme` | `.venv-robomme/bin/python` | `ButtonUnmaskSwap VideoPlaceOrder PatternLock` |
| RMBench | `rmbench` | `.venv-rmbench/bin/python` | `blocks_ranking_try swap_T press_button` |
| RoboDojo-Mem | `robodojo` | `.venv-robodojo/bin/python` | `cover_blocks swap_T press_by_number` |
| LIBERO-Mem | `libero_mem` | `.venv-libero/bin/python` | `0 1 2` |

RoboDojo additionally requires `--extensions /path/to/conveyor/extension`. `--episodes` is the number of episodes per task. Use `--seed` to select the seed, and RoboMME's `--episode-start` to select its starting episode.

Invalid JSON or schema fields trigger up to two corrective regenerations (three total attempts). Only a valid output updates memory. RoboDojo evaluation has no fixed wall-clock timeout.

## Devices

Defaults are `--vlm-device cuda:0 --vla-device cuda:1 --env-device 0`. Assign both models to `cuda:0` for a single-GPU run if memory permits, or place the simulator on another GPU.

## Models and outputs

- `--vlm-base`: Qwen base directory.
- `--vlm-adapter`: your trained LoRA checkpoint.
- `--vla-checkpoint`: complete VLA inference export.
- `--sim-root`: an alternative simulator checkout.
- `--save-logs --save-video --output outputs/my_run`: retain logs and videos in a new directory.

Logs and videos are off by default. LIBERO-Mem reports strict success, relaxed success and completion separately; its default uses hold-v1 models and replan16 without action striding.
