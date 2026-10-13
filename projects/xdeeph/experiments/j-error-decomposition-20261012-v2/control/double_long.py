from tasklib import *
import sys
C=R/'experiments/nibr2-double-long-20261011-v1/control'
sys.path.insert(0,str(C))
import storage_slim as slim, local_space
local_space.install(slim)
plan=C/'evaluation-models.json';D=E/'double-long'
mode=sys.argv[1]
if mode=='prepare':
 models=load(plan);assert len(models)>=2
 refs=[dict(m,reference_only=True) for m in load(M/'models.json') if m.get('trajectory')=='NiBr2-existing-G96']
 assert len(refs)==5
 models=models+refs;D.mkdir(exist_ok=False);save(D/'models.json',models)
 size=load(R/'control/storage-slim-20261011/v2/measured-sizes.json')['NiBr2']['stats_only_bytes'];estimate=len(models)*300*size+512*2**20
 save(D/'space-estimate.json',dict(estimated_GiB=estimate/2**30,mode='stats-only'));assert estimate<=20*2**30
 paths=[plan,R/'HANDOFF.md']
 for m in models:
  p=Path(m['source_model']);paths+=[p/'train.toml',p/'variables.json']
  for kind in ['params','states']:paths+=list((p/kind/f'{m["kind"]}.pytree'/f'epoch_{m["epoch"]}').rglob('*'))
 hashes={str(p):dict(start_sha256=sha(p)) for p in paths if p.is_file()};save(D/'preservation-check.json',dict(files=hashes))
 sys.exit(0)
models=load(D/'models.json')
if mode=='worker':
 index=int(sys.argv[2]);assert 0<=index<len(models)
 os.environ.update(J_ERROR_MODEL_PLAN=str(D/'models.json'),J_ERROR_MODEL_DEST=str(D/'models'),J_ERROR_ONLY_ATTRIBUTION='1')
 # Import run() directly: bypass the original fixed two-slot main entry.
 import worker
 worker.run(index)
 sys.exit(0)
assert mode=='reduce'
hashes=load(D/'preservation-check.json')['files']
from metrics import contribution
x=np.load(M/'reference.npz')['X'];draws=np.load(E/'bootstrap-structure-indices.npy');defs=load(E/'layer-definitions.json');position=defs['labels']['position'];bins_rows=[];gap_rows=[]
for m in models:
 a=np.load(D/'models'/m['id']/'binned-statistics.npz');bins=np.column_stack([a[k+'_contribution'] for k in ['position','orbital','spin']]);total=a['total_first_order'];linear,c=contribution(x,total,bins);boots=[]
 for start in range(0,2000,25):
  q=draws[start:start+25];l,cc=contribution(x[q],total[q],bins[q]);boots.append(cc)
 b=np.concatenate(boots);offset=0
 for kind in ['position','orbital','spin']:
  labs=defs['labels'][kind] if kind!='spin' else defs['spin_labels']
  for i,label in enumerate(labs):
   z=offset+i;lo,hi=np.quantile(b[:,z],[.025,.975]);bins_rows.append(dict(model=m['id'],epoch=m['epoch'],decomposition=kind,bin=label,contribution=c[z],CI95_low=lo,CI95_high=hi))
  offset+=len(labs)
 for name,cols in [('Br_onsite_gap',['Br_onsite']),('Ni_semicore_onsite_gap',['Ni_onsite_semicore_touch']),('Ni_valence_onsite_gap',['Ni_onsite_valence']),('Ni_onsite_gap',['Ni_onsite_semicore_touch','Ni_onsite_valence'])]:
  ix=[position.index(label) for label in cols];lo,hi=np.quantile(b[:,ix].sum(1),[.025,.975]);gap_rows.append(dict(model=m['id'],epoch=m['epoch'],quantity=name,value=c[ix].sum(),CI95_low=lo,CI95_high=hi))
csvout(D/'corrected-bin-contributions.csv',bins_rows);csvout(D/'corrected-onsite-gap.csv',gap_rows)
for p,v in hashes.items():v['end_sha256']=sha(p);v['unchanged']=v['start_sha256']==v['end_sha256']
save(D/'preservation-check.json',dict(files=hashes,all_unchanged=all(v['unchanged'] for v in hashes.values())));save(D/'completion.json',dict(done=True,models=len(models),double_long_models=len(load(plan)),reference_models=len(models)-len(load(plan)),source_plan=str(plan),CPU_only=True))
