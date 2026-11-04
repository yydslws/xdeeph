#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/weight-interpolation-radius-20261104-v1/control/evaluate.py endpoint 13 original
