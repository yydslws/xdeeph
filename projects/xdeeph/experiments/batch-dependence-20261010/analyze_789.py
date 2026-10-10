from pathlib import Path
import json,csv,sys,numpy as np
ROOT=Path('/share/lws/projects/xdeeph');O=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import canonical_mask
from evaluation.smoothness.metrics import taylor_residual

def save(name,value):
 with (O/name).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False)
def csvwrite(name,rows):
 with (O/name).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def graph_values(g,h):
 z=np.load(g,allow_pickle=True);keys=z['0:edge_key'];sm=z['0:shape_mask'];mapping=z['__info__:elements_orbital_map'].item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in z['0:x']]);common=int(z['__info__:common_orbital_num']);labels=decode_graph_labels(z['0:label'],sm,keys,counts,common);valid=[v.real.astype(bool) for v in decode_graph_labels((sm&z['0:mask']).astype(np.complex128),sm,keys,counts,common)];pred=read_hdf5_blocks(h,keys,counts);return z,labels,valid,pred
def t8():
 g=O/'inputs/n1/graph/CrI3-batch-dependence-n1.infer-HwithM.memory.npz';h=next((O/'jobs/A-n1/outputs').rglob('hamiltonian_pred.h5'));z,l,m,p=graph_values(g,h);base=np.concatenate([v[a] for v,a in zip(p,m)]);lab=np.concatenate([v[a] for v,a in zip(l,m)]);rows=[{'cell':'1x1x1','atoms':len(z['0:x']),'edges':len(p),'relative_prediction_difference':0.,'DFT_MAE':float(np.mean(abs(base-lab))),'best_H_scalar':1.,'scalar_fit_relative_residual':0.,'expected_inverse_sqrt_size':1.}];edges=[]
 for tag in ['2x1x1','2x2x1']:
  d=O/'T8'/tag;g=next((d/'inputs/graph').glob('*.npz'));h=next((d/'outputs').rglob('hamiltonian_pred.h5'));sz,sl,sm,sp=graph_values(g,h);refs=np.load(d/'primitive-edge-map.npy');u=np.concatenate([p[i][m[i]] for i in refs]);v=np.concatenate([a[b] for a,b in zip(sp,sm)]);lab=np.concatenate([a[b] for a,b in zip(sl,sm)]);alpha=float(np.vdot(u,v).real/np.vdot(u,u).real);relative=float(np.linalg.norm(v-u)/np.linalg.norm(u));nc=len(sz['0:x'])/len(z['0:x'])
  for j,(i,a,mask) in enumerate(zip(refs,sp,sm)):
   ref=p[i][m[i]];val=a[mask];assert np.array_equal(mask,m[i]);edges.append({'cell':tag,'edge':j,'key':str(sz['0:edge_key'][j].tolist()),'primitive_edge':int(i),'relative_difference':float(np.linalg.norm(val-ref)/max(np.linalg.norm(ref),1e-300)),'reference_norm':float(np.linalg.norm(ref)),'delta_norm':float(np.linalg.norm(val-ref)),'best_scalar':float(np.vdot(ref,val).real/max(np.vdot(ref,ref).real,1e-300))})
  er=[x['relative_difference'] for x in edges if x['cell']==tag];rows.append({'cell':tag,'atoms':len(sz['0:x']),'edges':len(sp),'relative_prediction_difference':relative,'DFT_MAE':float(np.mean(abs(v-lab))),'best_H_scalar':alpha,'scalar_fit_relative_residual':float(np.linalg.norm(v-alpha*u)/np.linalg.norm(v)),'expected_inverse_sqrt_size':float(1/np.sqrt(nc)),'edge_relative_min':min(er),'edge_relative_median':float(np.median(er)),'edge_relative_max':max(er),'prediction_relative_error_to_expected_scaling':float(np.linalg.norm(v-u/np.sqrt(nc))/np.linalg.norm(v))})
 save('T8-complete.json',{'status':'complete','model':'A G160-long epoch338','fp64':True,'batch_size':1,'rows':rows});csvwrite('T8-edges.csv',edges)
 # Make rectangular summary CSV.
 fields=list(dict.fromkeys(k for r in rows for k in r));csvwrite('T8.csv',[{k:r.get(k) for k in fields} for r in rows]);print(json.dumps(rows,indent=2))
if __name__=='__main__':globals()[sys.argv[1]]()
