#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
cd /share/lws/projects/xdeeph
exec /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/supercell-size-test-20261015-v1/control/workflow.py aggregate
