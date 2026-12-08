#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
TINYHAR_PARTITION="${TINYHAR_PARTITION:-RTXA6000,RTXA6000-EI,A100-40GB,A100-RP}" TINYHAR_MAX_JOBS=30 \
    exec "$project_dir/run_manuscript.sh" --group-datasets --dataset-workers "${TINYHAR_DATASET_WORKERS:-8}" \
    --wandb-project tinyhar-manuscript-reference-backbone "$@"
