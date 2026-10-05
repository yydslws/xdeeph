#!/bin/bash
#SBATCH --job-name=xDeepH-recovery-DTR-NiBr2-G128-short
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/control/xlafix-20261005/per-run-cache-20261005/dtr/NiBr2-G128-short
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export JAX_COMPILATION_CACHE_DIR=/share/lws/cache/jax-deeph-xlafix/runs/NiBr2-G128-short/DTR
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=/share/lws/projects/xdeeph/tmp/xlafix-recovery-dtr-NiBr2-G128-short
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache"
export MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
exec /share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/control/xlafix-20261005/per-run-cache-20261005/dtr-runtime.py register --material NiBr2 --run-id retrain-20261002-basis-gaussian-default128 --stage short --basis-type gaussian --basis-num 0
