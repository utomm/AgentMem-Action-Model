# Data preparation

Use the download environment for downloads and the training environment for preparation.

## Download

```bash
# Models for evaluation.
python -m agentmem.assets --benchmarks robomme --components base vlm vla

# Original data and our training annotations.
python -m agentmem.assets --benchmarks robomme --components base annotations original
```

Replace `robomme` with `rmbench`, `robodojo_mem` or `libero_mem`, or list several benchmarks. The downloader verifies checksums and extracts the annotation packages. The default shared 4-in-1 VLM is downloaded once even when several benchmarks are selected. Use `--vlm-variant benchmark` to download the previous per-benchmark adapters.

| Content | Directory |
|---|---|
| Qwen base | `models/base/Qwen3-VL-4B-Instruct/` |
| Default shared VLM | `models/shared/vlm/all4_epoch3_step119361/` |
| Per-benchmark VLM / VLA | `models/<benchmark>/<vlm-or-vla>/<version>/` |
| Original demonstrations | `data/original/<benchmark>/` |
| Our annotations | `data/annotations/<benchmark>/actual_training_v1/` |
| Prepared inputs | `data/prepared/<benchmark>/actual_training_v1/` |

Repository IDs and versions are listed in [the asset configuration](../configs/agentmem/huggingface_assets.json). Original images/videos are downloaded from the upstream datasets; our packages provide the corresponding labels and mappings.

## RoboMME

```bash
python -m agentmem.agent.prepare_robomme \
  --annotations data/annotations/robomme/actual_training_v1 \
  --data-root data/original/robomme \
  --output data/prepared/robomme/actual_training_v1
```

This reads the official LeRobot dataset, maps episode IDs and prepares the labeled frames automatically.

## RMBench

```bash
python -m agentmem.agent.prepare --benchmark rmbench \
  --data-root data/original/rmbench
```

The preparer extracts the required HDF5 episodes from the downloaded archives and binds our annotations. The package uses absolute-action (`abs`) supervision.

## RoboDojo-Mem

```bash
mkdir -p data/prepared/robodojo_mem/numeric
tar -xzf data/annotations/robodojo_mem/actual_training_v1/source_mapping/robodojo_numeric_metadata.tar.gz \
  -C data/prepared/robodojo_mem/numeric

python data/annotations/robodojo_mem/actual_training_v1/source_mapping/decode_robodojo_cache.py \
  --manifest data/annotations/robodojo_mem/actual_training_v1/source_mapping/cache_manifest.json \
  --metadata-root data/prepared/robodojo_mem/numeric \
  --video-root data/original/robodojo_mem/data/RoboDojo_lerobot_v21_video \
  --output data/prepared/robodojo_mem/media --workers 4

python -m agentmem.agent.prepare --benchmark robodojo_mem \
  --data-root data/prepared/robodojo_mem/media
```

The decoder aligns the original camera videos with the included numeric metadata.

## LIBERO-Mem

```bash
python -m agentmem.agent.prepare --benchmark libero_mem \
  --data-root data/original/libero_mem
```

The package includes hold-v1 supervision, including the terminal `Keep the arm still.` subtask.

Preparation writes `train.json` for the HDF5 benchmarks. VLM supervision is under each annotation package's `vlm/`; VLA labels and normalization are under `vla/`.
