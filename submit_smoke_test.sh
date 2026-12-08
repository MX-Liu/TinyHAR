#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WANDB_MODE=online TINYHAR_PARTITION="${TINYHAR_PARTITION:-RTXA6000,RTXA6000-EI,A100-40GB}" \
    TINYHAR_TIME="${TINYHAR_TIME:-02:00:00}" \
    exec "$project_dir/run.sh" --manuscript-profile acc --model mlphar_reference --dataset-workers "${TINYHAR_DATASET_WORKERS:-8}" \
    --seed 1 --epochs 1 --wandb-project tinyhar-manuscript-reference-backbone-smoke
