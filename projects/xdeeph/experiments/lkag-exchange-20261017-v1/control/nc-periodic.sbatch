#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/control/check_periodic.py
