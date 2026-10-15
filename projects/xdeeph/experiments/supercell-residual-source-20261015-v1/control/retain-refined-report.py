import json,time,os
from pathlib import Path
E=Path('/share/lws/projects/xdeeph/experiments/supercell-residual-source-20261015-v1');C=E/'control'
while not (C/'refined-done.json').exists():time.sleep(2)
# The refining process writes its report before publishing done.
(C/'refined-report.md').write_text((E/'report.md').read_text())
