#!/usr/bin/env bash
# Launch StyleCom training with Accelerate.
#
# Usage:
#   bash train/script/train_stylecom.sh [CONFIG_PATH]
#
# Optional environment variables:
#   CUDA_VISIBLE_DEVICES   (default: 0,1,2,3,4,5,6,7)
#   NUM_PROCESSES          (default: 8)
#   MAIN_PROCESS_PORT      (default: 41354)
#   WANDB_API_KEY          (optional, enables Weights & Biases logging)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

CONFIG_PATH="${1:-train/config/stylecom.yaml}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMINI_CONFIG="${CONFIG_PATH}"
export TOKENIZERS_PARALLELISM=true

NUM_PROCESSES="${NUM_PROCESSES:-8}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-41354}"

echo "Starting StyleCom training"
echo "  Config:        ${OMINI_CONFIG}"
echo "  GPUs:          ${CUDA_VISIBLE_DEVICES} (num_processes=${NUM_PROCESSES})"
echo "  Master port:   ${MAIN_PROCESS_PORT}"

accelerate launch \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  --num_processes "${NUM_PROCESSES}" \
  -m omini.train_flux.train_stylecom
