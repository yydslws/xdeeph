import json,sys
from pathlib import Path
E=Path(__file__).resolve().parent.parent
p=E/'completion.json'
if p.exists() and json.loads(p.read_text()).get('done'): print('analysis already complete')
else:
 sys.path.insert(0,str(E/'control'))
 import analyze
 analyze.analyze()
