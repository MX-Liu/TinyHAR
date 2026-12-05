#!/bin/bash
set -euo pipefail

python3 -c 'import sys; sys.exit("WHAR requires Python 3.11 or newer." if sys.version_info < (3, 11) else 0)'
job_dir="$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/tinyhar.${SLURM_JOB_ID:-local}.XXXXXX")"
trap 'rm -rf -- "$job_dir"' EXIT
python3 -m venv --system-site-packages "$job_dir/venv"
python="$job_dir/venv/bin/python"
"$python" -m pip install -r requirements-whar.txt
"$python" -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU is visible to PyTorch"'
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    export TINYHAR_RUN_DIR="Run_logs/arrays/${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}"
fi
"$python" -u train_all.py "$@"
