#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/analysis-recovery.py
