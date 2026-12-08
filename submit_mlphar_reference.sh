#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec "$project_dir/submit_manuscript.sh" --wandb-project tinyhar-mlphar-reference "$@" --study reference
