#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-agentmem}"
export WANDB_LOG_MODEL="${WANDB_LOG_MODEL:-false}"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
config="${1:-configs/agentmem/robomme.json}"
if [ "$#" -gt 0 ]; then shift; fi
"${AGENTMEM_PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" --module agentmem.agent.train_dense --config "$config" --resume-from-checkpoint auto "$@"
