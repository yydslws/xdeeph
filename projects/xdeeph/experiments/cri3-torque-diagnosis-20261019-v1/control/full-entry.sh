#!/bin/bash
set -euo pipefail
TASK_CONTROL=/share/lws/projects/xdeeph/experiments/cri3-torque-diagnosis-20261019-v1/control
# A lock only on this new experiment prevents duplicate work from two dispatch stages.
/share/lws/environments/deeph/bin/python -B "$TASK_CONTROL/scope_gate.py" "$1" "$2" || exit 0
exec 9>"$TASK_CONTROL/claim-${1}-${2}.lock"
flock -n 9 || exit 0  # running duplicate retains ownership; do no duplicate numerical work
DONE_PATH=$(/share/lws/environments/deeph/bin/python -B - "$1" "$2" <<'ENDPY'
import sys,json
from pathlib import Path
E=Path('/share/lws/projects/xdeeph/experiments/cri3-torque-diagnosis-20261019-v1')
O=E.parent/'tangential-response-matrix-20261018-v1/control'
ms=json.loads((O/'models.json').read_text());ms=[m for m in ms if m['material']=='CrI3' or m['id']=='NiBr2-G96-long'];m=ms[int(sys.argv[1])];s=json.loads((O/'selection.json').read_text())[m['material']]['selected'][int(sys.argv[2])]['id']
print(E/'tasks'/m['id']/s/'completion.json')
ENDPY
)
if [[ -f "$DONE_PATH" ]]; then
  /share/lws/environments/deeph/bin/python -B -c 'import json,sys; assert json.load(open(sys.argv[1]))["done"]' "$DONE_PATH"
  exit 0
fi
exec /share/lws/environments/deeph/bin/python -B "$TASK_CONTROL/reduced_worker.py" "$@"
