#!/bin/bash
#SBATCH --job-name=batch-forward-pilot
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a04g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/batch-forward-check-20261009-v1/pilot-slurm.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/batch-forward-check-20261009-v1/pilot-slurm.err
set -euo pipefail
CHECK_OUT=/share/lws/projects/xdeeph/experiments/batch-forward-check-20261009-v1
export TMPDIR="$CHECK_OUT/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR="$CHECK_OUT/jax-cache"
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH='/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code'
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_X64=0
unset JAX_PLATFORMS JAX_PLATFORM_NAME
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph-xlafix/bin/python "$CHECK_OUT/infer.py" "$CHECK_OUT/jobs/capacity-scan-gaussian-n160-long-fp32-b2" > "$CHECK_OUT/jobs/capacity-scan-gaussian-n160-long-fp32-b2/inference.log" 2>&1
