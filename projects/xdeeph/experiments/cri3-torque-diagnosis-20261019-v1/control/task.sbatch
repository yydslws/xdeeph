#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
TASK_CONTROL=/share/lws/projects/xdeeph/experiments/cri3-torque-diagnosis-20261019-v1/control
if [[ "${3:-}" == full ]]; then
  exec srun -n 1 --cpu-bind=cores bash "$TASK_CONTROL/full-entry.sh" "$@"
else
  exec srun -n 1 --cpu-bind=cores /share/lws/environments/deeph/bin/python -B "$TASK_CONTROL/diagnose.py" "$@"
fi
