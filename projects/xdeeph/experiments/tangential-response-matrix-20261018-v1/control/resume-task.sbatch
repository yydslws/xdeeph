#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec srun --cpu-bind=cores /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/tangential-response-matrix-20261018-v1/control/resume_run.py "$@"
