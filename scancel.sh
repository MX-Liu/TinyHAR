#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
    echo "Usage: $0 JOB_ID [JOB_ID ...]" >&2
    exit 2
fi
for id in "$@"; do
    if [[ ! "$id" =~ ^[0-9]+(_[0-9]+)?$ ]]; then
        echo "Invalid Slurm job ID: $id" >&2
        exit 2
    fi
done
exec scancel "$@"
