"""Frozen radius inference; only synthetic target labels and onsite trace collection added."""
from common_local import *
import sys,importlib.util,numpy as np
spec=importlib.util.spec_from_file_location('radius_synthetic_reuse',R/'experiments/weight-interpolation-radius-20261104-v1/control/evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
ev.E=E;ev.C=C
ev.frozen=lambda: (C/'predeclared.md').is_file() or (_ for _ in ()).throw(AssertionError('predeclared missing'))

def evaluate(ident):
 assert os.environ.get('SLURM_JOB_ID'); m=load(C/'model-records'/f'{ident}.json');split=load(m['split']);ids=list(map(str,split['validate']));assert len(ids)==100
 root=E/'metrics'/ident;out=root/'structures';out.mkdir(parents=True,exist_ok=True)
 if (root/'summary.json').exists():return load(root/'summary.json')
 defs=load(R/'experiments/j-error-decomposition-20261012-v2/layer-definitions.json')['spatial_index_labels']
 def measure(sid,rec,counts,pred,dft,t,graph,i):
  nd=[];bp=[];target=[a.copy() for a in dft]
  for e,k in enumerate(rec['edge_key']):
   if np.any(k[:3]) or k[3]!=k[4]:continue
   atom=int(k[3]);el=int(rec['x'][atom]);ix=np.flatnonzero(np.array(defs[str(el)])==('Ni_3d' if el==28 else 'Br_p'));n=int(counts[atom]);spin=np.r_[ix,ix+n];assert len(spin)==(10 if el==28 else 12)
   diag=np.diag(pred[e])[spin];val=float(diag.real.mean());(nd if el==28 else bp).append(val)
   shift=m.get('label_N',0.) if el==28 else m.get('label_P',0.)
   target[e][spin,spin]+=shift
  assert len(nd)==9 and len(bp)==18
  mask=(rec['mask']&rec['shape_mask']).reshape(-1,2,2,19,19);total=0.;number=0
  for e,k in enumerate(rec['edge_key']):
   n,q=map(int,counts[k[3:5]]);valid=mask[e,:,:,:n,:q].transpose(0,2,1,3).reshape(2*n,2*q);err=abs(pred[e]-target[e]);total+=float(err[valid].sum());number+=int(valid.sum())
  save(out/f'{sid}.json',dict(structure=sid,supervised_MAE=total/number,Ni_d_onsite_per_atom=nd,Br_p_onsite_per_atom=bp))
 for chunk in range(2):
  chunkids=ids[chunk*50:(chunk+1)*50]
  if all((out/f'{sid}.json').exists() for sid in chunkids):continue
  ev.infer_task(E,m,chunkids,root/f'{chunk:03d}',measure,audit=False)
 rows=[load(out/f'{sid}.json') for sid in ids];value=dict(id=ident,structures=100,validation_H_MAE_eV=float(np.mean([r['supervised_MAE'] for r in rows])),Ni_d_onsite_mean_eV=float(np.mean([r['Ni_d_onsite_per_atom'] for r in rows])),Br_p_onsite_mean_eV=float(np.mean([r['Br_p_onsite_per_atom'] for r in rows])),label_N=m.get('label_N',0.),label_P=m.get('label_P',0.))
 if ident!='baseline':
  baseline=load(E/'metrics/baseline/summary.json');n=[];p=[]
  for sid,row in zip(ids,rows):
   ref=load(E/'metrics/baseline/structures'/f'{sid}.json');n.extend(np.array(row['Ni_d_onsite_per_atom'])-ref['Ni_d_onsite_per_atom']);p.extend(np.array(row['Br_p_onsite_per_atom'])-ref['Br_p_onsite_per_atom'])
  value.update(Ni_d_shift_eV=float(np.mean(n)),Br_p_shift_eV=float(np.mean(p)))
 save(root/'summary.json',value);return value
if __name__=='__main__':evaluate(sys.argv[1])
