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
def sym_blocks(blocks,keys):
 lookup={tuple(k):i for i,k in enumerate(keys)}
 return [(v+blocks[lookup[(-k[0],-k[1],-k[2],k[4],k[3])]].conj().T)/2 for k,v in zip(keys,blocks)]
def retain_sym_prediction(h,blocks):
 import h5py
 dst=Path(h).with_name('hamiltonian_symmetrized.h5')
 if dst.exists():return
 with h5py.File(h,'r') as src,h5py.File(dst,'x') as out:
  for key in src:
   if key!='entries':src.copy(key,out)
  out.create_dataset('entries',data=np.concatenate([v.ravel() for v in blocks]))
  for key,val in src.attrs.items():out.attrs[key]=val
  out.attrs['postprocessing']='CPU (H_ij(R) + H_ji(-R)^dagger)/2; raw capture preserved'
def graph_values(g,h):
 z=np.load(g,allow_pickle=True);keys=z['0:edge_key'];sm=z['0:shape_mask'];mapping=z['__info__:elements_orbital_map'].item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in z['0:x']]);common=int(z['__info__:common_orbital_num']);labels=decode_graph_labels(z['0:label'],sm,keys,counts,common);valid=[v.real.astype(bool) for v in decode_graph_labels((sm&z['0:mask']).astype(np.complex128),sm,keys,counts,common)];pred=sym_blocks(read_hdf5_blocks(h,keys,counts),keys)
 if '/T8/' in str(h):retain_sym_prediction(h,pred)
 return z,labels,valid,pred
def t8():
 g=O/'inputs/n1/graph/CrI3-batch-dependence-n1.infer-HwithM.memory.npz';h=next((O/'jobs/A-n1/outputs').rglob('hamiltonian_pred.h5'));z,l,m,p=graph_values(g,h);base=np.concatenate([v[a] for v,a in zip(p,m)]);lab=np.concatenate([v[a] for v,a in zip(l,m)]);rows=[{'cell':'1x1x1','atoms':len(z['0:x']),'edges':len(p),'relative_prediction_difference':0.,'DFT_MAE':float(np.mean(abs(base-lab))),'best_H_scalar':1.,'scalar_fit_relative_residual':0.,'expected_inverse_sqrt_size':1.}];edges=[]
 for tag in ['2x1x1','2x2x1']:
  d=O/'T8'/tag;g=next((d/'inputs/graph').glob('*.npz'));h=next((d/'outputs').rglob('hamiltonian_pred.h5'));sz,sl,sm,sp=graph_values(g,h);refs=np.load(d/'primitive-edge-map.npy');u=np.concatenate([p[i][m[i]] for i in refs]);v=np.concatenate([a[b] for a,b in zip(sp,sm)]);lab=np.concatenate([a[b] for a,b in zip(sl,sm)]);alpha=float(np.vdot(u,v).real/np.vdot(u,u).real);relative=float(np.linalg.norm(v-u)/np.linalg.norm(u));nc=len(sz['0:x'])/len(z['0:x'])
  for j,(i,a,mask) in enumerate(zip(refs,sp,sm)):
   ref=p[i][m[i]];val=a[mask];assert np.array_equal(mask,m[i]);edges.append({'cell':tag,'edge':j,'key':str(sz['0:edge_key'][j].tolist()),'primitive_edge':int(i),'relative_difference':float(np.linalg.norm(val-ref)/max(np.linalg.norm(ref),1e-300)),'reference_norm':float(np.linalg.norm(ref)),'delta_norm':float(np.linalg.norm(val-ref)),'best_scalar':float(np.vdot(ref,val).real/max(np.vdot(ref,ref).real,1e-300))})
  er=[x['relative_difference'] for x in edges if x['cell']==tag];rows.append({'cell':tag,'atoms':len(sz['0:x']),'edges':len(sp),'relative_prediction_difference':relative,'DFT_MAE':float(np.mean(abs(v-lab))),'best_H_scalar':alpha,'scalar_fit_relative_residual':float(np.linalg.norm(v-alpha*u)/np.linalg.norm(v)),'expected_inverse_sqrt_size':float(1/np.sqrt(nc)),'edge_relative_min':min(er),'edge_relative_median':float(np.median(er)),'edge_relative_max':max(er),'prediction_relative_error_to_expected_scaling':float(np.linalg.norm(v-u/np.sqrt(nc))/np.linalg.norm(v))})
 save('T8-complete-sym.json',{'status':'complete','model':'A G160-long epoch338','fp64':True,'batch_size':1,'postprocessing':'Hermitian symmetrization, identical to formal protocol; raw capture retained','rows':rows});csvwrite('T8-edges-sym.csv',edges)
 # Make rectangular summary CSV.
 fields=list(dict.fromkeys(k for r in rows for k in r));csvwrite('T8-sym.csv',[{k:r.get(k) for k in fields} for r in rows]);print(json.dumps(rows,indent=2))

def sectors(spec):
 import re
 groups={p:[] for p in 'EO'};offset=0
 for mul,l,par in re.findall(r'(\d+)x(\d+)[eo]([EO])',spec):
  mul=int(mul);l=int(l);dim=mul*(2*l+1);groups[par].append((slice(offset,offset+dim),2*l+1));offset+=dim
 return groups

def q_per_edge(x,chunks):
 return sum(np.sum(x[:,sl]**2,axis=1)/dim for sl,dim in chunks)/len(chunks)

def candidate_output(x,spec,mode,groups,edge_budget=8192):
 if mode=='a':
  return x/np.maximum(np.sqrt(np.mean(x*x,axis=1,keepdims=True)),1e-300)
 y=np.empty_like(x)
 for chunks in sectors(spec).values():
  q=q_per_edge(x,chunks)
  if mode=='b':den=np.full(len(x),np.sqrt(q.sum()))
  elif mode=='c':den=np.full(len(x),np.sqrt(q.sum()/edge_budget))
  elif mode=='d':den=np.array([np.sqrt(q[groups==g].sum()) for g in groups])
  den=np.maximum(den,1e-300)
  for sl,dim in chunks:y[:,sl]=x[:,sl]/den[:,None]
 return y

def t7():
 rows=[];validation=[]
 for n in [1,2,4,8]:
  d=O/f'T7/n{n}';c=json.loads((d/'capture-00.json').read_text());b=np.load(d/'batch-00.npz');N=len(b['x']);groups=b['global_edges_batch'][b['edge_sort_index']][:-N];assert c['x64']
  for i,meta in enumerate(c['metadata']):
   x=np.load(d/f'norm-00-{i}-0.npy');y=np.load(d/f'norm-00-{i}-1.npy');assert len(x)==len(groups)
   for mode in 'abcd':
    pred=candidate_output(x,meta['attributes']['irreps'],mode,groups);delta=abs(pred-y);scale=max(float(np.max(abs(y))),1e-300);elementwise=delta/np.maximum(abs(y),1e-300)
    rows.append({'batch_size':n,'layer':i,'formula':mode,'max_pointwise_relative_error':float(elementwise.max()),'max_real_edge_pointwise_relative_error':float(elementwise[groups>=0].max()),'max_abs_over_output_max':float(delta.max()/scale),'relative_L2_error':float(np.linalg.norm(pred-y)/np.linalg.norm(y)),'captured_edge_rows':len(x),'real_edges_in_norm':int((groups>=0).sum()),'padding_edge_rows':int((groups<0).sum())})
  raw=np.load(d/'output-00.npy');standard=np.load(O/f'jobs/A-n{n}/raw-predict-00.npz')['value'];graph=next((O/f'inputs/n{n}/graph').glob('*.npz'));h=next((d/'outputs').rglob('pos00__84_4/hamiltonian_pred.h5'));sh=next((O/f'jobs/A-n{n}/outputs').rglob('pos00__84_4/hamiltonian_pred.h5'));_,_,m,a=graph_values(graph,h);_,_,_,v=graph_values(graph,sh);u=np.concatenate([x[y] for x,y in zip(a,m)]);v=np.concatenate([x[y] for x,y in zip(v,m)]);validation.append({'bs':n,'unsym_capture_vs_existing_raw_relative':float(np.linalg.norm(raw-standard)/np.linalg.norm(standard)),'sym_capture_vs_existing_final_relative':float(np.linalg.norm(u-v)/np.linalg.norm(v))});assert validation[-1]['sym_capture_vs_existing_final_relative']<1e-10
 maxima={mode:max(r['max_pointwise_relative_error'] for r in rows if r['formula']==mode) for mode in 'abcd'};assert maxima['b']<1e-10 and all(maxima[k]>1e-10 for k in 'acd')
 result={'status':'complete','winner':'b','max_relative_errors':maxima,'formula':'For time-reversal p=E,O: q_e,p = (1/K_p) sum_(mul,l in p) sum_channel sum_component x[e,channel,component]^2/(2*l+1); Y_p=X_p/sqrt(sum_e q_e,p). No division by number of edges; include the padded rows actually entering TRLayerNorm.','c_edge_budget':8192,'a':'standard per-edge RMS across all channels: X/sqrt(mean_channel(X^2))','d':'same factors, sum only rows assigned to each structure; padding is a separate group','epsilon':'No epsilon is needed to reproduce these captured nonzero-amplitude outputs to <1e-10; behavior at zero is not tested.','rows':rows,'capture_validation':validation,'source_decrypted_or_decompiled':False}
 csvwrite('T7.csv',rows);save('T7-complete.json',result);print(json.dumps(maxima,indent=2))

def t9():
 d=O/'T9/path';manifest=json.loads((O/'T9-path.json').read_text());records=manifest['records'];z=np.load(manifest['graph'],allow_pickle=True);stats=[];intercepts=[];bijection=[]
 for number in range(7):
  b=np.load(d/f'batch-{number:02d}.npz');dist=[np.max(abs(b['magmom'][:32]-z[f'{i}:magmom'])) for i in range(7)];idx=int(np.argmin(dist));assert dist[idx]<1e-12;bijection.append(idx);c=json.loads((d/f'capture-{number:02d}.json').read_text());intercepts.extend(c['linen_intercept_calls']);r=records[idx]
  for layer,meta in enumerate(c['metadata']):
   x=np.load(d/f'norm-{number:02d}-{layer}-0.npy');y=np.load(d/f'norm-{number:02d}-{layer}-1.npy');test=candidate_output(x,meta['attributes']['irreps'],'b',None);assert np.linalg.norm(test-y)/np.linalg.norm(y)<1e-10
   for p,chunks in sectors(meta['attributes']['irreps']).items():
    Q=float(q_per_edge(x,chunks).sum());stats.append({'state_id':r['state_id'],'record_index':idx,'signed_step':r['absolute_step']*r['sign'],'layer':layer,'sector':p,'global_squared_statistic':Q,'denominator':float(np.sqrt(Q)),'center_relative_change':None})
 assert sorted(bijection)==list(range(7));assert not intercepts
 for r in stats:
  center=next(c for c in stats if c['record_index']==0 and c['layer']==r['layer'] and c['sector']==r['sector']);r['center_relative_change']=r['denominator']/center['denominator']-1
 # Decode and symmetrize exactly as the formal Hamiltonian scoring protocol.
 values=[];valids=[];keys=z['0:edge_key'];mapping=z['__info__:elements_orbital_map'].item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in z['0:x']]);common=int(z['__info__:common_orbital_num']);sm=z['0:shape_mask'];valid=[v.real.astype(bool) for v in decode_graph_labels((sm&z['0:mask']).astype(np.complex128),sm,keys,counts,common)];canonical=canonical_mask(keys);remote=canonical&(keys[:,3]!=0)&(keys[:,4]!=0);allsel=canonical;hfiles={h.parent.name:h for h in (d/'outputs').rglob('hamiltonian_pred.h5')}
 for r in records:
  blocks=sym_blocks(read_hdf5_blocks(hfiles[r['state_id']],keys,counts),keys);retain_sym_prediction(hfiles[r['state_id']],blocks);values.append(blocks)
 def flat(blocks,sel):return np.concatenate([a[b] for a,b,use in zip(blocks,valid,sel) if use])
 steps=np.array([r['absolute_step']*r['sign'] for r in records[1:]]);full=[flat(v,allsel) for v in values];far=[flat(v,remote) for v in values];dtr,res,response=taylor_residual(full[0],np.stack(full[1:]),steps);far_response=float(np.linalg.norm(np.stack(far[1:])-far[0]));rms=far_response/np.sqrt(6);sample_rows=[{'state_id':r['state_id'],'remote_response_norm':float(np.linalg.norm(v-far[0]))} for r,v in zip(records[1:],far[1:])]
 result={'status':'baseline_complete_fixed_statistic_skipped','reason':'Model and TRLayerNorm are Flax NNX modules. Linen nn.intercept_methods registers successfully but receives zero calls over all seven actual model forwards. A Linen positive control receives a callback. No fixed-statistic predictions were made; requested before/after changes cannot be measured.','linen_actual_callback_count':len(intercepts),'linen_control':json.loads((O/'T9-linen-control.json').read_text()),'path':'20_7 tangent_1, existing six perturbations + center, formal G160-long A','batch_size':1,'fp64':True,'baseline':{'remote_canonical_edges':int(remote.sum()),'remote_response_rms':rms,'remote_six_sample_response_norm':far_response,'DTR':dtr,'taylor_residual_norm':res,'full_response_norm':response,'max_relative_denominator_change':max(abs(r['center_relative_change']) for r in stats),'per_sample_remote_response':sample_rows},'fixed':None,'source_decrypted_or_decompiled':False}
 save('T9-complete-sym.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':globals()[sys.argv[1]]()
