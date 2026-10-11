"""Bind unmodified storage-slim v2 algorithms to this experiment's plans/destinations."""
import os,sys,json,importlib.util,csv,hashlib
from pathlib import Path
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-double-long-20261011-v1';C=E/'control';V=R/'control/storage-slim-20261011/v2';O=R/'results/summaries/basis-seeds-followup-20261010-v1';sys.path.insert(0,str(V))
import storage_slim as st
st.BASE=E;st.CACHE=C/'unused-readonly-cache';st.POLICY.update(mode='stats-only',models=[],structures=[])
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def load(p):return json.loads(Path(p).read_text())
def models():
 outputs=list((C/'training/outputs').glob('*/model'));assert len(outputs)==1;src=outputs[0]
 out=[]
 for kind in ['latest','best']:
  for p in sorted((src/'params'/f'{kind}.pytree').glob('epoch_*'),key=lambda p:int(p.name[6:])):
   ep=int(p.name[6:]);out.append(dict(id=f'NiBr2-G96-double-long-seed42-{kind}-epoch{ep}',source_model=str(src),epoch=ep,kind=kind,seed=42,material='NiBr2',basis='G96',trajectory='NiBr2-G96-double-long-seed42'))
 assert sum(m['kind']=='latest' for m in out)==15,[(m['kind'],m['epoch']) for m in out]
 assert len(out)==16;return out
T=[x for x in load(O/'NiBr2/tasks.json') if x['model']=='NiBr2-G96-long'];assert len(T)==20
W=module('experiment_wide',V/'wide-slim.py');M=module('experiment_mechanism',V/'mechanism-slim.py');M.B=E
read_m=M.read
active=[]
def reader(p):return active if Path(p)==M.M/'models.json' else read_m(p)
M.read=reader
resolve=W.resolve
def wide(model,ix,dest):
 entry=dict(T[ix],model=model['id']);W.resolve=lambda *args:(entry,Path(model['source_model']),model['epoch'],model['kind'],O)
 # Ensure audit lookup sees the full 20-structure list even though stats-only stores no raw.
 wr=W.read;W.read=lambda p:[dict(x,model=model['id']) for x in T] if Path(p)==O/'NiBr2/tasks.json' else wr(p)
 try:return W.run('basis','NiBr2',ix,dest)
 finally:W.resolve=resolve;W.read=wr
def mechanism(model):
 global active
 active=[model];M.task(0);return E/'new-results/mechanism'/model['id']
def pilot():
 m=dict(id='pilot-original-G96-long-seed42',source_model=str(R/'checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model'),epoch=661,kind='best',seed=42,trajectory='pilot')
 d=wide(m,0,C/'pilot/wide');comp=[]
 a=list(csv.DictReader((Path(T[0]['directory'])/'direction-residuals.csv').open()));b=list(csv.DictReader((d/'direction-residuals.csv').open()));assert len(a)==len(b)==36
 for i,(x,y) in enumerate(zip(a,b)):
  for k in ['structure_id','atom','azimuth_deg']:assert x[k]==y[k]
  for k in ['residual','residual_norm','response_norm','zero_noise_norm','SNR']:
   delta=abs(float(x[k])-float(y[k]));comp.append(dict(protocol='wide',row=i,field=k,old=float(x[k]),new=float(y[k]),absolute_difference=delta));assert delta<=1e-15,(k,delta)
 md=mechanism(m);new=load(md/'completion.json');ref=load(O/'mechanism/models/NiBr2-existing-G96-epoch661/completion.json')
 # Check the old trajectory final parameters are the same original model before comparison.
 oldmodel=Path(next(x for x in load(O/'mechanism/models.json') if x['id']=='NiBr2-existing-G96-epoch661')['source_model'])
 pp=Path(m['source_model'])/'params/best.pytree/epoch_661';qq=oldmodel/'params/latest.pytree/epoch_661'
 # Metadata can differ; compare array payloads by relative path.
 payload=[p for p in pp.rglob('*') if p.is_file() and not p.name.startswith('_')];assert payload
 hashes=[]
 for p in payload:
  q=qq/p.relative_to(pp);assert q.is_file();assert st.sha(p)==st.sha(q),(p,q);hashes.append(dict(original=str(p),trajectory=str(q),sha256=st.sha(p)))
 for k in ['validation_mae','valence_exchange_ratio','DFT_valence_J13','model_valence_J13','Br_onsite_gap','Ni_onsite_gap','Ni_semicore_onsite_gap','Ni_valence_onsite_gap']:
  delta=abs(new[k]-ref[k]);comp.append(dict(protocol='mechanism',row=0,field=k,old=ref[k],new=new[k],absolute_difference=delta));assert delta<=1e-12,(k,delta)
 for k in ['energies','first_order_components','shared_weights']:
  import numpy as np
  with np.load(md/'per-structure.npz') as a,np.load(O/'mechanism/models/NiBr2-existing-G96-epoch661/per-structure.npz') as b:
   delta=float(np.max(np.abs(a[k]-b[k])));comp.append(dict(protocol='mechanism-array',row=0,field=k,old=0,new=delta,absolute_difference=delta));assert delta<=1e-12,(k,delta)
 st.write(C/'pilot-comparison.csv',comp);st.save(C/'pilot-complete.json',dict(passed=True,comparisons=len(comp),max_difference=max(x['absolute_difference'] for x in comp),parameter_identity=hashes,wide_structure=T[0]['structure_id'],precision='CPU N3 fp64 bs1 float64 magnetic moments'))
 print('PILOT PASS',flush=True)
if __name__=='__main__':
 if sys.argv[1]=='pilot':pilot()
 elif sys.argv[1]=='plan':st.save(C/'evaluation-models.json',models())
 elif sys.argv[1]=='wide':
  ix=int(sys.argv[2]);ms=load(C/'evaluation-models.json');m=ms[ix//20];wide(m,ix%20,E/'metrics/wide'/m['id']/T[ix%20]['structure_id'])
 elif sys.argv[1]=='mechanism':mechanism(load(C/'evaluation-models.json')[int(sys.argv[2])])
