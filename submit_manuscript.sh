#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
TINYHAR_MAX_JOBS=20 exec "$project_dir/run_manuscript.sh" --group-datasets --wandb-project tinyhar-manuscript "$@"
