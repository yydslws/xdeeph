#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /share/lws/projects/xdeeph
/usr/bin/time -v /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/cri3-nanotube-bands-paper-20261016-v1/control/aggregate.py
