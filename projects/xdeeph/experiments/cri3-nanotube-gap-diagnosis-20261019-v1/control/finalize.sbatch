#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /share/lws/projects/xdeeph
/share/lws/environments/deeph/bin/python -B experiments/cri3-nanotube-gap-diagnosis-20261019-v1/control/common.py after
/share/lws/environments/deeph/bin/python -B experiments/cri3-nanotube-gap-diagnosis-20261019-v1/control/finalize.py
