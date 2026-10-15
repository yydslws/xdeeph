import ast,json,hashlib,os
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-spiral-energy-20261016-v1';C=E/'control';old=R/'experiments/supercell-size-test-20261015-v1/control'
assert not (C/'sha256-before.json').exists(), 'Refuse to replace an existing protection baseline'
models=json.loads((old/'models.json').read_text());(C/'models.json').write_text(json.dumps(models,indent=2)+'\n')
# Copy only pure reusable definitions; never execute another experiment's initialization.
src=(old/'workflow.py').read_text(); names=['rd','csvout','validation','payload','metadata','write_graph','config','fm_graph']
parts=[]
for node in ast.parse(src).body:
 if isinstance(node,ast.FunctionDef) and node.name in names:
  text=ast.get_source_segment(src,node)
  if node.name=='fm_graph':text=text.replace("load(C/'preflight.json')", "load(OLD/'preflight.json')")
  parts.append(text)
(C/'geometry.py').write_text('import os,io,json,zipfile,tomllib,itertools\nfrom pathlib import Path\nimport numpy as np\nR=Path("/share/lws/projects/xdeeph")\nOLD=R/"experiments/supercell-size-test-20261015-v1/control"\nC=Path(__file__).parent\nload=lambda p:json.loads(Path(p).read_text())\nMODELS=load(C/"models.json")\n'+ '\n\n'.join(parts)+'\n')
# Historical 24GiB peak includes verbose full-module captures. New runner retains scalars only.
est=dict(share_estimated_bytes=512*2**20,share_limit_bytes=20*2**30,confirm_over_20gib=False,components={'statistics_receipts_logs_and_scripts':256*2**20,'one_structure_raw_audit_upper_bound':128*2**20,'sha_manifests_and_figures':128*2**20},pilot_local_reserve_bytes=36*2**30,policy='formal scratch reservation is measured pilot peak times 1.5; only owned local scratch removed')
(C/'space-estimate.json').write_text(json.dumps(est,indent=2)+'\n')
paths={R/'HANDOFF.md',Path('/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')}
roots=[R/'experiments/supercell-size-test-20261015-v1',R/'experiments/supercell-residual-source-20261015-v1']
for m in models: roots.append(Path(m['source']));paths.add(Path(m['split']))
for root in roots:paths.update(p for p in root.rglob('*') if p.is_file())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
hashes={str(p):sha(p) for p in sorted(paths)}
(C/'sha256-before.json').write_text(json.dumps(hashes,indent=2)+'\n')
(C/'protected-roots.json').write_text(json.dumps([str(p) for p in roots],indent=2)+'\n')
print('Protected files:',len(hashes),flush=True)
