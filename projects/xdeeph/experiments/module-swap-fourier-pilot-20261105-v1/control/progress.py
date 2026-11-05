"""Read-only compact pilot status; does not run numerical work."""
import json
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control'
state=json.loads((C/'status.json').read_text())
print('stage:',state['status'])
for m in json.loads((C/'models.json').read_text()):
 root=E/'metrics'/m['id']
 if root.exists():
  scan=len(list((root/'scan').glob('*/*.npz')))
  mae=sum(len(json.loads(p.read_text())) for p in (root/'mae').glob('*/values.json'))
  done=sum(json.loads(p.read_text()).get('status')=='done' for p in root.glob('scan/*/receipt.json'))
  print(m['id'],f'scan={scan}/360',f'chunks={done}/12',f'val={mae}/100' if not m.get('is_reference') else '')
errors=[(p.name,json.loads(p.read_text())['error']) for p in C.glob('error-*.json')]
print('errors:',errors)
