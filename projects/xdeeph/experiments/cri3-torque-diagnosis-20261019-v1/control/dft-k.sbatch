#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec srun -n 1 --cpu-bind=cores /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/cri3-torque-diagnosis-20261019-v1/control/dft_k_worker.py "$1"
