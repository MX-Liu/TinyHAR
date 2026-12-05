#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
scratch_dir="${TINYHAR_SCRATCH_DIR:-/netscratch/$USER}"
image="${TINYHAR_CONTAINER_IMAGE:-/enroot/nvcr.io_nvidia_pytorch_26.04-py3.sqsh}"

if [[ ! -r "$image" ]]; then
    echo "Container image unavailable: $image. Set TINYHAR_CONTAINER_IMAGE to a Pegasus squashfs file." >&2
    exit 1
fi

export WHAR_DATASETS_DIR="${WHAR_DATASETS_DIR:-$scratch_dir/tinyhar/datasets}"
mkdir -p "$project_dir/output" "$WHAR_DATASETS_DIR"
export WHAR_DATASETS_DIR="$(cd -- "$WHAR_DATASETS_DIR" && pwd -P)"
mounts="$scratch_dir:$scratch_dir,/ds:/ds:ro,$project_dir:$project_dir"
case "$WHAR_DATASETS_DIR/" in
    "$scratch_dir/"*|"$project_dir/"*) ;;
    *) mounts="$mounts,$WHAR_DATASETS_DIR:$WHAR_DATASETS_DIR" ;;
esac

slurm_args=(
    --parsable --partition="${TINYHAR_PARTITION:-batch}"
    --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task="${TINYHAR_CPUS:-12}"
    --mem="${TINYHAR_MEMORY:-64G}" --time="${TINYHAR_TIME:-2-00:00}"
    --chdir="$project_dir" --container-image="$image" --container-workdir="$project_dir"
    --container-mounts="$mounts" --export=ALL
)
if [[ "${1:-}" != "--sweep" ]]; then
    exec sbatch "${slurm_args[@]}" --job-name=tinyhar --dependency=singleton \
        --output="$project_dir/output/console.%j.out" --error="$project_dir/output/console.%j.err" \
        "$project_dir/install.sh" "$@"
fi

max_jobs="${TINYHAR_MAX_JOBS:-20}"
array_size="${TINYHAR_ARRAY_SIZE:-500}"
if [[ ! "$max_jobs" =~ ^[1-9][0-9]*$ || ! "$array_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "TINYHAR_MAX_JOBS and TINYHAR_ARRAY_SIZE must be positive integers." >&2
    exit 2
fi
count="$(python3 "$project_dir/train_all.py" --array-size "$@")"
slurm_args+=(--job-name=tinyhar-sweep
    --output="$project_dir/output/console.%A_%a.out" --error="$project_dir/output/console.%A_%a.err")
previous_job=""
for ((offset = 0; offset < count; offset += array_size)); do
    size=$((count - offset))
    if ((size > array_size)); then size=$array_size; fi
    batch_args=("${slurm_args[@]}" "--array=0-$((size - 1))%$max_jobs")
    if [[ -n "$previous_job" ]]; then batch_args+=("--dependency=afterany:$previous_job"); fi
    submitted="$(sbatch "${batch_args[@]}" "$project_dir/install.sh" "$@" --array-offset "$offset")"
    printf '%s\n' "$submitted"
    previous_job="${submitted%%;*}"
done
