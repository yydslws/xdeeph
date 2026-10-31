#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/share/lws/projects/xdeeph/experiments/onsite-shift-graph-fourier-20261031-v1/control/mpl
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/onsite-shift-graph-fourier-20261031-v1/control/report.py
