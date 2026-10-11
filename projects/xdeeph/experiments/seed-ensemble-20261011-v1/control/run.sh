#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
C=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control
# Our tasks alone share this lock. Never lock or modify another experiment's files.
exec 9>/tmp/xdeeph-seed-ensemble-20261011-v1.lock
flock -n 9 || { echo 'another ensemble task holds node local reservation; refusing startup'; exit 75; }
exec /share/lws/environments/deeph/bin/python -B "$C/worker.py" "$1" "${SLURM_ARRAY_TASK_ID:-0}"
