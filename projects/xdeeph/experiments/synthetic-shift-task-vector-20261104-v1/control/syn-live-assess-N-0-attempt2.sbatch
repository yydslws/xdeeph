#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export TMPDIR=/share/lws/projects/xdeeph/experiments/synthetic-shift-task-vector-20261104-v1/scratch/syn-live-assess-N-0-attempt2
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl" XDG_CACHE_HOME="$TMPDIR/cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/synthetic-shift-task-vector-20261104-v1/control/workflow.py assess_live N 0
