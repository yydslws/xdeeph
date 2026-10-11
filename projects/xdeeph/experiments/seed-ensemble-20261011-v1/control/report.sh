#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/report.py
