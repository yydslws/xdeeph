#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/nibr2-depth5-short-20261013-v1
#SBATCH --output=/share/lws/projects/xdeeph/experiments/nibr2-depth5-short-20261013-v1/control/%x-%A-%a.log
#SBATCH --error=/share/lws/projects/xdeeph/experiments/nibr2-depth5-short-20261013-v1/control/%x-%A-%a.err
set -euo pipefail
TASK_ROOT=/share/lws/projects/xdeeph/experiments/nibr2-depth5-short-20261013-v1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$TASK_ROOT/control/mpl" XDG_CACHE_HOME="$TASK_ROOT/control/xdg-cache" TMPDIR="$TASK_ROOT/control/runtime"
args=("$@")
for task_i in "${!args[@]}"; do
 if [[ "${args[$task_i]}" == '${SLURM_ARRAY_TASK_ID}' ]]; then args[$task_i]="${SLURM_ARRAY_TASK_ID}"; fi
done
exec /share/lws/environments/deeph/bin/python -B "${args[@]}"
