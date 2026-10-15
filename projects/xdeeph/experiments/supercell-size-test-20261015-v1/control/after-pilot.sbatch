#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd /share/lws/projects/xdeeph
exec /share/lws/environments/deeph-xlafix/bin/python -B experiments/supercell-size-test-20261015-v1/control/workflow.py submit-formal
