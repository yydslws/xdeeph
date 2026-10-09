#!/bin/bash
#SBATCH --job-name=prepared-CrI3-G160-short-seed43
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/control/fp64-x64in-followup-20261009/training-prepared/CrI3-G160-short-seed43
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
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/control/fp64-x64in-followup-20261009/training-prepared/CrI3-G160-short-seed43/jax-cache
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/control/fp64-x64in-followup-20261009/training-prepared/gpu_telemetry.py /share/lws/projects/xdeeph/control/fp64-x64in-followup-20261009/training-prepared/CrI3-G160-short-seed43/gpu-telemetry.jsonl &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/control/fp64-x64in-followup-20261009/training-prepared/train_guard.py /share/lws/projects/xdeeph/control/fp64-x64in-followup-20261009/training-prepared/CrI3-G160-short-seed43
