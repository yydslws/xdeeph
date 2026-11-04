#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/control/finish_training.py
