#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
C=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control
exec /share/lws/environments/deeph/bin/python -B "$C/parallel_worker.py" "$1" "${SLURM_ARRAY_TASK_ID:-0}"
