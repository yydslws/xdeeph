#!/bin/bash
set -euo pipefail
cd /share/lws/projects/xdeeph
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
E=/share/lws/projects/xdeeph/experiments/cri3-wide-degrees-20261012-v1
/share/lws/environments/deeph/bin/python -B "$E/control/closeout-audit.py"
/share/lws/environments/deeph/bin/python -B - <<'PY'
import json
from pathlib import Path
p=Path('experiments/cri3-wide-degrees-20261012-v1');a=json.loads((p/'control/closeout-receipt-audit.json').read_text())
assert not a['missing'],a['missing']
assert a['complete']==a['expected']==dict(degrees=720,bridge=20,**{'bridge-old':20})
PY
/share/lws/environments/deeph/bin/python -B "$E/summarize.py"
