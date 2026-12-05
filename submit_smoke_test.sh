#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WANDB_MODE=online TINYHAR_MAX_JOBS=1 TINYHAR_TIME="${TINYHAR_TIME:-01:00:00}" \
    exec "$project_dir/run_manuscript.sh" --study headline --datasets dg --case-index 0 \
    --seed 1 --epochs 1 --wandb-project tinyhar-manuscript-smoke
