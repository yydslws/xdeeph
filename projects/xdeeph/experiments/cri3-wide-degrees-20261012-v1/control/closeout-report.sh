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
/share/lws/environments/deeph/bin/python -B - <<'PYBACKUP'
from pathlib import Path
import datetime,json
E=Path('experiments/cri3-wide-degrees-20261012-v1')
# Only derived CSV outputs of this experiment's original summarize.py.
names=['task-device-summary.csv','all-direction-residuals.csv','R-S-SNR-model-summary.csv','R-S-SNR-basis-summary.csv','basis-summary.csv','all-models.csv','budget-paired-hierarchical-CI.csv','family-CI.csv','basis-paired-hierarchical-CI.csv','new-old-budget-comparison.csv','new-old-family-comparison.csv','basis-rankings.csv','bridge-angle-directions.csv','bridge-angle-summary.csv']
existing=[E/n for n in names if (E/n).exists()]
if existing:
 dest=E/'control'/'previous-summary-attempts'/datetime.datetime.now().strftime('%Y%m%dT%H%M%S');dest.mkdir(parents=True,exist_ok=False)
 ledger=[]
 for p in existing:
  ledger.append(dict(source=str(p),backup=str(dest/p.name),bytes=p.stat().st_size));p.rename(dest/p.name)
 (dest/'manifest.json').write_text(json.dumps(ledger,indent=2)+'\n')
PYBACKUP
/share/lws/environments/deeph/bin/python -B "$E/summarize.py"
