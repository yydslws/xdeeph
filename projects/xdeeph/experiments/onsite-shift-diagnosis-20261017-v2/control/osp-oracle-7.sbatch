#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec srun --cpu-bind=cores /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/onsite-shift-diagnosis-20261017-v2/control/diagnosis_parallel.py decomposition 7
