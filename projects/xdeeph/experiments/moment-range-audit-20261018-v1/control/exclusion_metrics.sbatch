#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec srun --cpu-bind=cores /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/moment-range-audit-20261018-v1/control/exclusion_metrics.py
