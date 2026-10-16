import os,json,hashlib,shutil,ast
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-spiral-bands-paper-20261016-v1';C=E/'control';old=R/'experiments/nibr2-spiral-energy-20261016-v1/control'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
models=json.loads((R/'experiments/supercell-size-test-20261015-v1/control/models.json').read_text())
paths={R/'HANDOFF.md',R/'AGENTS.md',Path('/share/lws/AGENTS.md'),Path('/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz'),R/'experiments/supercell-size-test-20261015-v1/control/models.json',R/'experiments/supercell-size-test-20261015-v1/control/preflight.json',R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py',R/'experiments/smoothness-hopping-bands-20261014-v1/control/workflow.py',R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml'}
paths.update(old/n for n in ['geometry.py','workflow.py','runner.py','prepare.py','pilot.sbatch'])
paths.update(old/('padding-reference-'+m['id']+'.json') for m in models)
# Protect all source files of the residual method (no raw results are read).
r=R/'experiments/supercell-residual-source-20261015-v1'
paths.update(p for p in r.rglob('*.py') if p.is_file())
for m in models:
 s=Path(m['source']);paths.update([s/'train.toml',s/'variables.json',Path(m['split'])])
 for kind in ['params','states']:paths.update(p for p in (s/kind/(m['kind']+'.pytree')/('epoch_'+str(m['epoch']))).rglob('*') if p.is_file())
assert not (C/'sha256-before.json').exists()
(C/'sha256-before.json').write_text(json.dumps({str(p):sha(p) for p in sorted(paths)},indent=2))
(C/'models.json').write_text(json.dumps(models,indent=2))
for n in ['geometry.py','runner.py']:shutil.copy2(old/n,C/n)
for m in models:shutil.copy2(old/('padding-reference-'+m['id']+'.json'),C/('padding-reference-'+m['id']+'.json'))
# Reuse pure definitions without running old initialization or writing old experiment files.
src=(old/'workflow.py').read_text();wanted=['Monitor','model_copy','infer','discard','blocks']
parts=[ast.get_source_segment(src,n) for n in ast.parse(src).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted]
(C/'reused.py').write_text('\n\n'.join(parts)+'\n')
src=(R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py').read_text()
parts=[ast.get_source_segment(src,n) for n in ast.parse(src).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ['tree_bytes','Reservation']]
(C/'reservation.py').write_text('\n\n'.join(parts)+'\n')
est=dict(share_estimated_bytes=1024*2**20,components={'scripts_receipts_figures_csv':512*2**20,'source_data_and_audit':512*2**20},limit_bytes=20*2**30,pilot_local_reserve_bytes=36*2**30)
(C/'space-estimate.json').write_text(json.dumps(est,indent=2));print('Protected',len(paths),'files; estimated /share growth 1 GiB',flush=True)
