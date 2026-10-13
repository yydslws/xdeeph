"""Bind unmodified storage-slim v2 algorithms to this experiment's plans/destinations."""
import os,sys,json,importlib.util,csv,hashlib
from pathlib import Path
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-double-long-20261011-v1';C=E/'control';V=R/'control/storage-slim-20261011/v2';O=R/'results/summaries/basis-seeds-followup-20261010-v1';sys.path.insert(0,str(V))
import storage_slim as st
import local_space
local_space.install(st)
st.BASE=E;st.CACHE=C/'unused-readonly-cache';st.POLICY.update(mode='stats-only',models=[],structures=[])
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def load(p):return json.loads(Path(p).read_text())
def models():
 outputs=list((C/'training/outputs').glob('*/model'));assert len(outputs)==1;src=outputs[0]
 out=[]
 for kind in ['latest','best','final']:
  for p in sorted((src/'params'/f'{kind}.pytree').glob('epoch_*'),key=lambda p:int(p.name[6:])):
   ep=int(p.name[6:])
   if kind=='latest' and ep==1:continue  # automatic initialization snapshot; retained, outside 89-epoch periodic schedule
   out.append(dict(id=f'NiBr2-G96-double-long-seed42-{kind}-epoch{ep}',source_model=str(src),epoch=ep,kind=kind,seed=42,material='NiBr2',basis='G96',trajectory='NiBr2-G96-double-long-seed42'))
 periodic=[m for m in out if m['kind']=='latest'];assert len(periodic)>=1
 audit=load(C/'checkpoint-integrity-20261013.json');assert audit['all_readable']
 history={int(ep):float(v) for ep,v in __import__('re').findall(r'\[train\] Epoch\s+(\d+).*?Val-Loss\s+([\d.eE+-]+)',(src.parent/'deepx.log').read_text())}
 for m in out:
  assert any(r['kind']==m['kind'] and r['epoch']==m['epoch'] and r['params']['readable'] and r['states']['readable'] for r in audit['checkpoints'])
  m.update(validation_mae=history[m['epoch']],actual_periodic_count=len(periodic),actual_checkpoint_count=len(out),total_epoch=max(history))
 st.save(C/'evaluation-inventory.json',dict(periodic_count=len(periodic),checkpoint_count=len(out),periodic_epochs=[m['epoch'] for m in periodic],best_epochs=[m['epoch'] for m in out if m['kind']=='best'],final_epochs=[m['epoch'] for m in out if m['kind']=='final'],initialization_epoch_excluded=1,next_periodic_epoch=audit['next_periodic_epoch'],actual_final_epoch=max(history)))
 return out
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
def pilot(compare_only=False):
 m=dict(id='pilot-original-G96-long-seed42',source_model=str(R/'checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model'),epoch=661,kind='best',seed=42,trajectory='pilot')
 d=C/'pilot/wide' if compare_only else wide(m,0,C/'pilot/wide');comp=[]
 a=list(csv.DictReader((Path(T[0]['directory'])/'direction-residuals.csv').open()));b=list(csv.DictReader((d/'direction-residuals.csv').open()));assert len(a)==len(b)==36
 for i,(x,y) in enumerate(zip(a,b)):
  for k in ['structure_id','atom','azimuth_deg']:assert x[k]==y[k]
  for k in ['residual','residual_norm','response_norm','zero_noise_norm','SNR']:
   delta=abs(float(x[k])-float(y[k]));comp.append(dict(protocol='wide',row=i,field=k,old=float(x[k]),new=float(y[k]),absolute_difference=delta));assert delta<=1e-15,(k,delta)
 md=E/'new-results/mechanism'/m['id'] if compare_only else mechanism(m);new=load(md/'completion.json')
 # The existing-G96 trajectory is a separate run, so compare against original seed42 predictions.
 import numpy as np
 prior=R/'results/NiBr2/band-exchange-first-order-20261010-v1'
 with np.load(prior/'analysis-data.npz') as z:
  names=list(map(str,z['models']));ids=list(map(str,z['structures'][:300]));x=z['X'][:300];dft=z['dft'][:300];pe=z['pred'][names.index('G96-long'),:300]
 oldrows={r['structure_id']:r for r in csv.DictReader((prior/'first-order-training-energies.csv').open()) if r['model']=='G96-long'}
 keys=['Ni_onsite_semicore','Ni_onsite_valence','Br_onsite','Ni_Br_hopping','Br_Br_hopping','Ni_Ni_hopping'];parts=np.array([[float(oldrows[s][k]) for k in keys] for s in ids])
 beta,_,_=M.regress(x,np.column_stack([dft[:,2],pe[:,2]]),huber=True);j=-beta[0,0]/27
 total=parts.sum(1);bb,aa,info=M.regress(x,total[:,None],huber=True);res=total-(x@bb[0,:,0]+aa[0,0]);weights=np.minimum(1,M.DELTA*info['scale'][0][0]/np.maximum(abs(res),1e-30));design=np.column_stack([np.ones(300),x]);sw=np.sqrt(weights);contrib=-np.linalg.lstsq(design*sw[:,None],parts*sw[:,None],rcond=None)[0][1]/27
 ref=dict(validation_mae=3.104780e-5,valence_exchange_ratio=float(j[1]/j[0]),DFT_valence_J13=float(j[0]),model_valence_J13=float(j[1]),Br_onsite_gap=float(contrib[2]),Ni_onsite_gap=float(contrib[0]+contrib[1]),Ni_semicore_onsite_gap=float(contrib[0]),Ni_valence_onsite_gap=float(contrib[1]))
 for k in ref:
  delta=abs(new[k]-ref[k]);comp.append(dict(protocol='mechanism',row=0,field=k,old=ref[k],new=new[k],absolute_difference=delta));assert delta<=1e-8,(k,delta)
 with np.load(md/'per-structure.npz') as z:
  assert list(map(str,z['structures']))==ids
  for k,v in [('energies',pe),('first_order_components',parts),('shared_weights',weights)]:
   delta=float(np.max(np.abs(z[k]-v)));comp.append(dict(protocol='mechanism-array',row=0,field=k,old=0,new=delta,absolute_difference=delta));assert delta<=1e-8,(k,delta)
 hashes=[dict(path=str(prior/n),sha256=st.sha(prior/n)) for n in ['analysis-data.npz','first-order-training-energies.csv']]
 itemrows=[]
 with np.load(md/'per-structure.npz') as z:
  for k,v in [('energies',pe),('first_order_components',parts),('shared_weights',weights)]:
   vv=z[k]
   for i,sid in enumerate(ids):
    for j,(old,newval) in enumerate(zip(np.atleast_1d(v[i]),np.atleast_1d(vv[i]))):
     itemrows.append(dict(structure_id=sid,field=k,component=j,old=float(old),new=float(newval),absolute_difference=abs(float(old)-float(newval))))
 st.write(C/'pilot-mechanism-per-structure-comparison.csv',itemrows)
 st.write(C/'pilot-comparison.csv',comp);st.save(C/'pilot-complete.json',dict(passed=True,comparisons=len(comp),max_difference=max(x['absolute_difference'] for x in comp),reference_sources=hashes,wide_structure=T[0]['structure_id'],precision='CPU N3 fp64 bs1 float64 magnetic moments'))
 print('PILOT PASS',flush=True)
if __name__=='__main__':
 if sys.argv[1]=='pilot':pilot()
 elif sys.argv[1]=='compare-pilot':pilot(True)
 elif sys.argv[1]=='plan':st.save(C/'evaluation-models.json',models())
 elif sys.argv[1]=='wide':
  ix=int(sys.argv[2]);ms=load(C/'evaluation-models.json');m=ms[ix//20];wide(m,ix%20,E/'metrics/wide'/m['id']/T[ix%20]['structure_id'])
 elif sys.argv[1]=='mechanism':mechanism(load(C/'evaluation-models.json')[int(sys.argv[2])])
