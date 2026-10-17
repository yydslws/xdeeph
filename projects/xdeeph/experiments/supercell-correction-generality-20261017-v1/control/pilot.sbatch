#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /share/lws/projects/xdeeph
/share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/supercell-correction-generality-20261017-v1/control/workflow.py pilot "$SLURM_ARRAY_TASK_ID"
