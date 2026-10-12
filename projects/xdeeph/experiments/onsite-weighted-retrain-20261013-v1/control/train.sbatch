#!/bin/bash
#SBATCH --job-name=onsite-weight-train
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1
#SBATCH --output=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/train-%j.log
#SBATCH --error=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/train-%j.err
set -euo pipefail
TASK_ROOT=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1
exec > "$TASK_ROOT/control/train-${SLURM_JOB_ID}.log" 2> "$TASK_ROOT/control/train-${SLURM_JOB_ID}.err"
export PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export TMPDIR="$TASK_ROOT/control/runtime" TMP="$TASK_ROOT/control/runtime" TEMP="$TASK_ROOT/control/runtime"
export MPLCONFIGDIR="$TASK_ROOT/control/mpl" XDG_CACHE_HOME="$TASK_ROOT/control/xdg-cache" PYTHONPYCACHEPREFIX="$TASK_ROOT/control/pycache"
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=8589934592 JAX_COMPILATION_CACHE_DIR="$TASK_ROOT/control/jax-cache"
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code"
unset JAX_PLATFORMS JAX_PLATFORM_NAME
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
exec /share/lws/environments/deeph-xlafix/bin/python -B control/train.py
