#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_ENABLE_X64=0
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false"
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
export TMPDIR=/share/lws/projects/xdeeph/experiments/synthetic-shift-task-vector-20261104-v1/scratch/syn-train-N-0-attempt2
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl" XDG_CACHE_HOME="$TMPDIR/cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/experiments/synthetic-shift-task-vector-20261104-v1/cache/training
exec /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/synthetic-shift-task-vector-20261104-v1/control/profiled_train.py N 0
