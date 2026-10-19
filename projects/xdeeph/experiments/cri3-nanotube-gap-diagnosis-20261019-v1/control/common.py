import json,hashlib,csv
from pathlib import Path
R=Path('/share/lws/projects/xdeeph'); E=R/'experiments/cri3-nanotube-gap-diagnosis-20261019-v1'; O=R/'experiments/cri3-nanotube-bands-paper-20261016-v1'; C=E/'control'
models=json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text())[:4]
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def csvout(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
 import sys
 if sys.argv[1]=='before':
  paths=set(json.loads((O/'control/sha256-before.json').read_text()))
  paths.update(str(p) for p in O.rglob('*') if p.is_file())
  paths.update(str(p) for p in [R/'HANDOFF.md',R/'AGENTS.md',Path('/share/lws/AGENTS.md'),R/'code/common/moment_clip.py',C/'predeclared.md'])
  paths.update(str(p) for p in (R/'experiments/accuracy-vs-paper-20261016-v1/paper-si').glob('*.txt'))
  paths.update(str(p) for p in (R/'experiments/accuracy-vs-paper-20261016-v1/paper-si').glob('*.pdf'))
  save(C/'sha256-before.json',{p:sha(p) for p in sorted(paths)})
 else:
  before=json.loads((C/'sha256-before.json').read_text());after={p:sha(p) for p in before};save(C/'sha256-after.json',after);save(C/'sha256-check.json',dict(files=len(before),changed=[p for p in before if before[p]!=after[p]]))
