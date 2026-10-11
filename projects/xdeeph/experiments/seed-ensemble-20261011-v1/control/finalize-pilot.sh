#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
C=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control
/share/lws/environments/deeph/bin/python -B "$C/submit.py" full > "$C/full-submission.log" 2>&1
/share/lws/environments/deeph/bin/python -B "$C/report.py"
