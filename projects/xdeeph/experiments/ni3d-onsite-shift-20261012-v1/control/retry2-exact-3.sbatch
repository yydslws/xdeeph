#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/share/lws/projects/xdeeph/experiments/ni3d-onsite-shift-20261012-v1/control/mpl
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/ni3d-onsite-shift-20261012-v1/control/retry2_worker.py exact 3 "$SLURM_ARRAY_TASK_ID"
