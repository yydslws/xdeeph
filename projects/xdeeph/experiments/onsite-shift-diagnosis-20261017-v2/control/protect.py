"""Read-only source inventory; no checkpoint/graph mutations."""
import hashlib,json
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];V=R/'experiments/onsite-shift-correction-20261017-v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def prepare():
 files=set()
 for base in [V/'control',R/'experiments/cri3-j-error-decomposition-20261016-v1/control',R/'control/storage-slim-20261011/v2',R/'control/robust-implied-exchange-20261010-v1',R/'experiments/ni3d-onsite-shift-20261012-v1/control']:
  files.update(base.glob('*.py'))
 # Existing receipt is an inventory only; recompute hashes before numerical reads.
 for p in (V/'models').glob('*/**/sha256-before.json'):
  files.update(Path(x) for x in json.loads(p.read_text()))
 files.update(V.glob('*.csv'));files.update([V/'report.md',V/'completion.json',V/'control/models.json',V/'control/full-resources.json'])
 for m in json.loads((V/'control/models.json').read_text()):
  files.update(p for p in Path(m['source_model']).rglob('*') if p.is_file());files.add(Path(m['split']))
  files.update((V/'models'/m['id']/'train').glob('*.npz'));files.update((V/'models'/m['id']/'validation').glob('*.npz'))
 for base in [R/'experiments/cri3-exchange-j-20261016-v1/overlap',R/'code/evaluation']:
  files.update(base.glob('*.npz' if base.name=='overlap' else '*.py'))
 files.update([R/'control/energy-validation-20261009-v1/analyze_energy.py',R/'experiments/cri3-exchange-j-20261016-v1/control/reservation.py',R/'experiments/cri3-nanotube-bands-paper-20261016-v1/control/geometry.py'])
 files={p for p in files if p.is_file()}
 out={str(p):sha(p) for p in sorted(files)}
 (E/'control/sha256-before.json').write_text(json.dumps(out,indent=2)+'\n')
 print('protected',len(out),flush=True)
 return out
if __name__=='__main__':prepare()
