import sys
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
from shared import *
from worker import update_handoff
E=Path(__file__).resolve().parents[1];C=E/'control';T=R/'experiments/tangential-response-matrix-20261018-v1';OLD=R/'experiments/lkag-exchange-20261017-v1'

def infer(mi,chunk):
 m=load(C/'models.json')[mi];split=load(m['split']);allids=split['train']+split['validate'];assert len(allids)==400
 ids=allids[chunk*50:(chunk+1)*50];root=E/'metrics'/m['id']/'inference'/f'{chunk:03d}';out=root/'structures';out.mkdir(parents=True,exist_ok=True);geometry_cache=[None,None]
 def measure(sid,rec,counts,pred,dft,t,graph,i):
  total=0.;number=0;mask=(rec['mask']&rec['shape_mask']).reshape(-1,2,2,19,19)
  for e,k in enumerate(rec['edge_key']):
   n,q=counts[k[3]],counts[k[4]];valid=mask[e,:,:,:n,:q].transpose(0,2,1,3).reshape(2*n,2*q);err=abs(pred[e]-dft[e]);total+=float(err[valid].sum());number+=int(valid.sum())
  value=dict(structure=sid,supervised_MAE=total/number,physical_MAE=float(np.mean(np.concatenate([abs(a-b).ravel() for a,b in zip(pred,dft)]))))
  if sid in split['train']:
   if geometry_cache[0] is None:
    geometry_cache[:]=[p.energy.geometry(graph,i),rec['overlap'].copy()]
   g=geometry_cache[0]
   if not (np.array_equal(rec['edge_key'],g[0]) and np.array_equal(counts,g[1]) and np.array_equal(rec['lattice'],g[2]) and np.array_equal(rec['overlap'],geometry_cache[1])):
    g=p.energy.geometry(graph,i)
   ev,_=p.energy.eigens(pred,g);value['energy_eV']=float(ev[:,108:288].sum(axis=1).mean())
  save(out/f'{sid}.json',value);print('DONE',m['id'],sid,flush=True)
 infer_task(E,m,ids,root,measure,audit=chunk==0)

def physics(mi,si):
 m=load(C/'models.json')[mi];sid=load(T/'control/selection.json')['NiBr2']['selected'][si]['id'];root=E/'metrics'/m['id']/'response'/sid
 # Reuse exact response and converged frozen-field code without mutating their historical modules/files.
 sys.path.insert(0,str(OLD/'control'))
 import nc_workflow as nc
 nc.E=E;nc.C=C
 import importlib.util
 spec=importlib.util.spec_from_file_location('new_tangent_response',T/'control/response.py');resp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=resp;spec.loader.exec_module(resp)
 setup(E)
 def measure(sid,rec,counts,pred,dft,t,graph,i):
  class OverlapReceipt:
   def add(self,*args):pass
  _,S=p.sb_for(rec,'NiBr2',OverlapReceipt())
  # DFT reference outputs are exact same source structure, immutable shared baseline.
  for name,H in [('DFT',dft),('model',pred)]:
   out=root/name;out.mkdir(parents=True,exist_ok=True)
   if name=='DFT':
    prior=T/'pilot'/'NiBr2-G96-long'/sid/'DFT/result-final.json'
    if not prior.exists():prior=T/'full'/'NiBr2-G96-long'/sid/'DFT/result.json'
    if prior.exists():
     v=load(prior);assert v['passed'];save(out/'tangent.json',dict(**v,reused_source=str(prior),source_sha256=p.slim.sha(prior)))
    else:
     v=resp.solve(rec,counts,S,H,288,12,8,False);assert v['passed'];save(out/'tangent.json',v)
    prior=OLD/'noncollinear/full/NiBr2-G96-long'/sid/'DFT/result.json'
    if not prior.exists():prior=OLD/'noncollinear/pilot/NiBr2-G96-long'/sid/'DFT/result.json'
    if prior.exists():save(out/'result.json',dict(**load(prior),reused_source=str(prior),source_sha256=p.slim.sha(prior)))
    else:nc.solve(rec,counts,S,H,'NiBr2',out,(8,256))
   else:
    v=resp.solve(rec,counts,S,H,288,12,8,False);assert v['passed'];save(out/'tangent.json',v)
    nc.solve(rec,counts,S,H,'NiBr2',out,(8,256))
   print('PHYSICS_DONE',m['id'],sid,name,flush=True)
  save(root/'comparison.json',dict(done=True,structure=sid))
 infer_task(E,m,[sid],root,measure,audit=False)

def report():
 import csv
 from regression import regress
 ms=load(C/'models.json');setup(E)
 M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism';V=R/'experiments/j-error-decomposition-20261012-v2'
 with np.load(M/'reference.npz') as a:ids=list(map(str,a['structures']));X=a['X'].copy()
 ev=np.load(M/'DFT-training-occupied-eigenvalues.npy',mmap_mode='r');dft=ev[:,:,108:288].sum(2).mean(1)
 draws=np.load(V/'bootstrap-structure-indices.npy');maes=[];y=[dft];records=[]
 for m in ms:
  split=load(m['split']);allids=split['train']+split['validate'];data={}
  for j,sid in enumerate(allids):data[sid]=load(E/'metrics'/m.get('evaluate_as',m['id'])/'inference'/f'{j//50:03d}'/'structures'/f'{sid}.json')
  y.append(np.array([data[s]['energy_eV'] for s in ids]));maes.append(np.array([data[s]['supervised_MAE'] for s in split['validate']]))
 yy=np.array(y).T;j=-regress(X,yy,huber=True)[0][0,0,:]/27;ratios=j[1:]/j[0];boots=[]
 for start in range(0,len(draws),25):
  ix=draws[start:start+25];b=-regress(X[ix],yy[ix],huber=True)[0][:,0,:]/27;boots.append(b[:,1:]/b[:,:1])
 boots=np.concatenate(boots);np.savez_compressed(E/'band-bootstrap.npz',ratios=boots,draws=draws,point=ratios)
 refs=[s['id'] for s in load(T/'control/selection.json')['NiBr2']['selected']];torques=[];jrat=[]
 rng=np.random.default_rng(20261027);bd=rng.integers(0,4,(2000,4))
 for m in ms:
  te=[];jr=[]
  for sid in refs:
   root=E/'metrics'/m.get('evaluate_as',m['id'])/'response'/sid
   model=load(root/'model/tangent.json');d=load(root/'DFT/tangent.json');a=np.array(model['torque_meV']);b=np.array(d['torque_meV']);te.append(float(np.median(np.linalg.norm(a-b,axis=1))))
   frozen=load(root/'model/result.json');df=load(root/'DFT/result.json');jr.append(np.stack([np.array(frozen['J_meV']),np.array(df['J_meV'])]))
  torques.append(np.array(te));jrat.append(np.array(jr))
 rows=[]
 for i,m in enumerate(ms):
  bidx=next(k for k,b in enumerate(ms) if b['scheme']==m['scheme'] and b['states_policy']=='best_single');mae=bootstrap_mean(maes[i]);jr=np.array(jrat[i]);tb=np.median(torques[i][bd],axis=1);tm=float(np.median(torques[i]));tci=np.quantile(tb,[.025,.975]);jci=np.quantile(boots[:,i],[.025,.975])
  ji=np.abs(boots[:,bidx]-1)-np.abs(boots[:,i]-1);ti=np.median(torques[bidx][bd],axis=1)-tb
  halfj=float(np.ptp(np.quantile(ji,[.025,.975]))/2);halft=float(np.ptp(np.quantile(ti,[.025,.975]))/2)
  jimp=float(abs(ratios[bidx]-1)-abs(ratios[i]-1));timp=float(np.median(torques[bidx])-tm)
  good=mae[0]<=1.02*float(maes[bidx].mean()) and (jimp>halfj or timp>halft)
  row=dict(model=m['id'],scheme=m['scheme'],states_policy=m['states_policy'],evaluated_as=m.get('evaluate_as',m['id']),epochs=','.join(map(str,m['epochs'])),best_epoch=m['interval_best_epoch'],validation_MAE_eV=mae[0],validation_MAE_low=mae[1],validation_MAE_high=mae[2],MAE_vs_interval_best=float(maes[i].mean()/maes[bidx].mean()),band_J13_DFT=float(ratios[i]),band_J13_low=float(jci[0]),band_J13_high=float(jci[1]),torque_median_meV=tm,torque_low=float(tci[0]),torque_high=float(tci[1]),band_improvement=jimp,band_improvement_CI_halfwidth=halfj,torque_improvement_meV=timp,torque_improvement_CI_halfwidth=halft,verdict='单点对照' if m['states_policy']=='best_single' else '有效' if good else '无效对照')
  for k in range(3):
   vals=jr[:,:,k];bootvals=vals[bd].mean(axis=1);ci=np.quantile(bootvals[:,0]/bootvals[:,1],[.025,.975]);row.update({f'frozen_J{k+1}_DFT':float(vals[:,0].mean()/vals[:,1].mean()),f'frozen_J{k+1}_low':float(ci[0]),f'frozen_J{k+1}_high':float(ci[1])})
  rows.append(row)
 with (E/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 save(E/'verdicts.json',rows)
 inspection=load(C/'tree-inspection.json');state_note=f"states共{inspection['state_leaf_count']}个叶子，全部为Adam/Muon优化器动量、优化器/调度器计数；没有前向归一化运行统计量。因此states也平均这一条件分支不适用，保留末点states。详细路径与分类见树检查。"
 text='结论：'+'；'.join(r['model']+' '+r['verdict'] for r in rows if r['states_policy']!='best_single')+'。\n\n按各自区间最优单点配对比较；95%区间按结构bootstrap。转矩与冻结J只有原4个参考结构，区间不代表整个验证分布。'+state_note+' states树检查见control/tree-inspection.json。\n\n|方案|验证MAE μeV [95%CI]|相对单点MAE|带能量J13/DFT [95%CI]|转矩meV [95%CI]|冻结J1/DFT [95%CI]|J2/DFT [95%CI]|J3/DFT [95%CI]|判读|\n|---|---|---|---|---|---|---|---|---|\n'
 def c(r,k,lo,hi,scale=1):return f"{r[k]*scale:.6g} [{r[lo]*scale:.6g},{r[hi]*scale:.6g}]"
 for r in rows:
  cells=[r['model'],c(r,'validation_MAE_eV','validation_MAE_low','validation_MAE_high',1e6),f"{r['MAE_vs_interval_best']:.6g}",c(r,'band_J13_DFT','band_J13_low','band_J13_high'),c(r,'torque_median_meV','torque_low','torque_high')]+[c(r,f'frozen_J{k}_DFT',f'frozen_J{k}_low',f'frozen_J{k}_high') for k in [1,2,3]]+[r['verdict']]
  text+='|'+'|'.join(cells)+'|\n'
 text+='\n完整配对改善量、置信区间半宽及逐参考结构K/转矩/J见metrics.csv及metrics/。完全相同params/states树（哈希核实）的方案共用数值评估，evaluated_as列记录来源，states运行统计量平均分支不适用（实际只有优化器状态）。params/states均逐叶检查结构、dtype、有限性，平均后保存并恢复一致。所有旧checkpoint未改动。\n'
 (E/'report.md').write_text(text);update_handoff(E.name,'；'.join(r['model']+' '+r['verdict'] for r in rows if r['states_policy']!='best_single'))
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID')
 if sys.argv[1]=='report':
  import fcntl
  with (C/'report.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);report()
 elif sys.argv[1]=='infer':infer(int(sys.argv[2]),int(os.environ['SLURM_ARRAY_TASK_ID']))
 elif sys.argv[1]=='response':physics(int(sys.argv[2]),int(os.environ['SLURM_ARRAY_TASK_ID']))
