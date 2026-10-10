#!/bin/bash
#SBATCH --job-name=bd-T7-rest
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/batch-dependence-20261010/T7-rest-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/batch-dependence-20261010/T7-rest-%j.err
set -euo pipefail
export TMPDIR=/share/lws/projects/xdeeph/experiments/batch-dependence-20261010/tmp/T7-rest
export XDG_CACHE_HOME=$TMPDIR/cache PYTHONPYCACHEPREFIX=$TMPDIR/pycache MPLCONFIGDIR=$TMPDIR/matplotlib
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/experiments/batch-dependence-20261010/jax-cache
export JAX_ENABLE_COMPILATION_CACHE=true JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH=/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
unset JAX_PLATFORMS JAX_PLATFORM_NAME
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/batch-dependence-20261010/capture_norm_789.py /share/lws/projects/xdeeph/experiments/batch-dependence-20261010/T7/n2
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/batch-dependence-20261010/capture_norm_789.py /share/lws/projects/xdeeph/experiments/batch-dependence-20261010/T7/n4
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/batch-dependence-20261010/capture_norm_789.py /share/lws/projects/xdeeph/experiments/batch-dependence-20261010/T7/n8
