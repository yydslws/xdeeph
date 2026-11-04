#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export JAX_ENABLE_X64=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export TMPDIR=/share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/training/lr10/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/matplotlib" XDG_CACHE_HOME="$TMPDIR/cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/training/lr10/inputs/.jax_jit_cache
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
exec /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/control/watch_train.py /share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/training/lr10
