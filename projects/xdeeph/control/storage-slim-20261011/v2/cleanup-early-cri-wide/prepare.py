"""Read-only verification of the user-selected first CrI3 wide raw batch."""
import os,json,csv,hashlib,math,stat,subprocess
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');C=Path(__file__).resolve().parent
P=R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot';J=P/'jobs'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def csvrows(p):
 assert p.stat().st_size>0
 return list(csv.DictReader(p.open()))
plan=read(P/'job-plan.json');assert len(plan)==60 and {e['seed'] for e in plan}=={42,43,44}
assert read(P/'completion.json')['done'];protocol=read(P/'protocol.json');assert len(protocol['structures'])==20
allrows=csvrows(P/'all-direction-residuals.csv');assert len(allrows)==1920
summary={int(r['seed']):r for r in csvrows(P/'seed-summary.csv')};pairs=csvrows(P/'paired-seed-ratios.csv');assert len(pairs)==3
jobs=[];deletions=[];protected=[R/'HANDOFF.md'];sources=set();seen=set();raw_allocated=0
for e in plan:
 seed=e['seed'];sid=e['structure_id'];job=Path(e['directory']);assert job==J/f'seed{seed}'/sid
 completion=read(job/'completion.json');assert completion['done'] and completion['seed']==seed and completion['structure']==sid and completion['directions']==32
 info=read(e['manifest']);assert info['structure_id']==sid and len(info['records'])==195
 rr=csvrows(job/'direction-residuals.csv');assert len(rr)==32
 expected={(int(a),float(z)) for a in info['magnetic_atoms'] for z in [0,45,90,135]}
 assert {(int(r['atom']),float(r['azimuth_deg'])) for r in rr}==expected
 for r in rr:
  assert int(r['seed'])==seed and r['structure_id']==sid
  for k in ['residual','residual_norm','response_norm','zero_noise_norm','SNR']:
   assert math.isfinite(float(r[k])) and (k!='residual' or float(r[k])>0)
 agg=[r for r in allrows if int(r['seed'])==seed and r['structure_id']==sid];assert rr==agg
 runtime=read(job/'runtime.json');assert runtime['jax_enable_x64'] and all('cpu' in v for v in runtime['devices'])
 states={r['state_id'] for r in info['records']};files=list((job/'outputs').rglob('*.h5'))
 assert len(files)==195 and {f.parent.name for f in files}==states
 for fi,f in enumerate(files):
  assert f.name=='hamiltonian_pred.h5' and f.resolve().is_relative_to(job/'outputs') and str(f) not in seen
  assert not any(parent.is_symlink() for parent in [f,*f.parents] if parent.is_relative_to(J))
  st=f.lstat();assert stat.S_ISREG(st.st_mode) and st.st_size>8 and st.st_nlink==1
  if fi==0:
   with f.open('rb') as raw:assert raw.read(8)==b'\x89HDF\r\n\x1a\n'
  seen.add(str(f));raw_allocated+=st.st_blocks*512
  deletions.append(dict(path=str(f),size_bytes=st.st_size,allocated_bytes=st.st_blocks*512,device=st.st_dev,inode=st.st_ino,nlink=st.st_nlink,mtime_ns=st.st_mtime_ns,category='original_inference_hamiltonian',experiment='first-CrI3-wide-pilot-20261010',model=f'CrI3-G160-short-seed{seed}',structure=sid,analysis_results=';'.join(str(x) for x in [job/'direction-residuals.csv',job/'completion.json',P/'all-direction-residuals.csv',P/'seed-summary.csv',P/'completion.json']),action='delete_user_authorized_20261011'))
 cfg=__import__('tomllib').loads((job/'config.toml').read_text());model=Path(cfg['model']['model_dir']);sources.add(str(model))
 jobs.append(dict(seed=seed,structure=sid,job=str(job),raw_files=len(files),raw_bytes=sum(f.stat().st_size for f in files),analysis_complete=True))
 print('VERIFIED',seed,sid,len(files),flush=True)
for seed in [42,43,44]:
 rows=sorted((r for r in allrows if int(r['seed'])==seed),key=lambda r:(r['structure_id'],int(r['atom']),float(r['azimuth_deg'])))
 values=np.array([float(r['residual']) for r in rows]);assert len(values)==640
 assert np.isclose(float(np.exp(np.log(values).mean())),float(summary[seed]['geometric_DTR']),rtol=1e-14,atol=0)
 assert np.isclose(float(values.mean()),float(summary[seed]['arithmetic_DTR']),rtol=1e-14,atol=0)
# Only exact HDF5 candidates will be unlinked; hash all retained job files and metadata.
protected += [p for p in J.rglob('*') if p.is_file() and str(p) not in seen]
protected += [p for p in P.iterdir() if p.is_file()]
protected += list((P/'inputs').glob('*/manifest.json'))
for source in sources:protected += [p for p in Path(source).rglob('*') if p.is_file()]
# Protect input graph identity without rereading tens of GiB; no candidate is under inputs.
graphs={info['graph']:None for info in [read(e['manifest']) for e in plan]}
for name in graphs:
 st=Path(name).stat();graphs[name]=dict(size_bytes=st.st_size,device=st.st_dev,inode=st.st_ino,mtime_ns=st.st_mtime_ns)
# Preserve active scripts and explicit imported algorithm/dependency plans.
active=read(C/'active-jobs.json');protected += [Path(r['Command']) for r in active]
protected += [R/'control/basis-seeds-followup-20261010-v1'/name for name in ['wide_followup.py','supplement_cri_existing.py','report.py','ni_existing_short_wide.py','ni_existing_all_report.py','extra-resource-gate.sh','nibr2_full_inputs.py'] if (R/'control/basis-seeds-followup-20261010-v1'/name).is_file()]
protected += [R/'control/se-taylor-wide-v1/run.py',R/'control/dtr-seed-variance-20261010-v1/wide.py']
# Current formal wide reuses pilot CSV/receipt/config, never pilot raw; retain those.
for base in [R/'results/summaries/se-taylor-wide-v1',R/'control/basis-seeds-followup-20261010-v1',R/'results/summaries/basis-seeds-followup-20261010-v1/CrI3']:
 protected += [p for p in base.glob('*.json') if p.is_file()]
protected=list(dict.fromkeys(p.resolve() for p in protected))
(C/'preservation.json').write_text(json.dumps(dict(before={str(p):sha(p) for p in protected},input_graph_identity_before=graphs),indent=2)+'\n')
with (C/'deletion-manifest.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(deletions[0]));w.writeheader();w.writerows(deletions);f.flush();os.fsync(f.fileno())
(C/'preflight.json').write_text(json.dumps(dict(ready=True,authorization='User explicitly requested deleting the 227 GiB first CrI3 wide original inference output batch on 2026-10-11; no compact or new audit copies generated',scope=str(J),raw_files=len(deletions),raw_bytes=sum(r['size_bytes'] for r in deletions),raw_allocated_bytes=raw_allocated,jobs=jobs,active_dependencies='Queued wide tasks reuse inputs/manifest and their own node-local outputs; queued basis/existing reports reuse stored CSV and runtime/config/completion. No active/queued command executes original wide.run_task or reads old jobs/outputs. All these statistical and input dependencies preserved.',protected_files=len(protected)),indent=2)+'\n')
print('READY',len(deletions),sum(r['size_bytes'] for r in deletions)/2**30,'GiB',flush=True)
