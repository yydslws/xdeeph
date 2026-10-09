#!/bin/bash
#SBATCH --job-name=shared-cache-CrI3-G160-short-seed44
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/CrI3-G160-short-seed44
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export JAX_ENABLE_X64=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export TMPDIR=/share/lws/projects/xdeeph/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export MPLCONFIGDIR="$TMPDIR/matplotlib" XDG_CACHE_HOME="$TMPDIR/cache"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX"
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
export JAX_LOG_COMPILES=1
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch/shared-jax-cache/CrI3-G160
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/train_guard.py /share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/CrI3-G160-short-seed44
