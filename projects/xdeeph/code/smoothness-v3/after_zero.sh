#!/bin/bash
# A perturbation screen remains blocked until zero-input consistency is recorded.
set -euo pipefail

material=$1
run_id=$2
root=${XDEEPH_DATA_ROOT:-/share/lws/projects/xdeeph/legacy}
tools="${XDEEPH_TOOLS_ROOT:-/share/lws/projects/xdeeph/code/smoothness-v3}"
python="/share/lws/environments/deeph/bin/python"

"$python" "$tools/score.py" "$material" "$run_id" --zero-only
