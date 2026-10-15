# Runs inside the original CPU allocation. No second submission.
layerrows=[];padding={}
def summarize_batch(d):
 b=dict(np.load(d/'capture/batch-0.npz'));N=len(b['x']);er=len(b['edge_attr']);nreal=int((b['global_batch']>=0).sum());ereal=int((b['global_edges_batch']>=0).sum())
 summary=dict(nodes=N,edges=er,real_nodes=nreal,real_edges=ereal,arrays={})
 for k,v in b.items():
  summary['arrays'][k]=dict(shape=list(v.shape),head=v.reshape(-1)[:20].tolist(),tail=v.reshape(-1)[-20:].tolist())
  if 'batch' in k:summary['arrays'][k]['value_counts']={str(int(x)):int(y) for x,y in zip(*np.unique(v,return_counts=True))}
 return b,summary
for mid in ['NiBr2-G160-long','NiBr2-G160-short']:
 dirs=[scratch/(mid+'-'+c) for c in ['3x3','6x3']];bs=[]
 for d in dirs:
  b,summary=summarize_batch(d);bs.append(b);padding[d.name]=summary
 metas=[w.load(d/'capture/modules.json')[0]['calls'] for d in dirs]
 assert len(metas[0])==len(metas[1])
 refs=np.load(dirs[1]/'edge-refs.npy');n0=27;n1=54;e0=1053;e1=2106
 # Sorted real-edge map is derived from each actual batch permutation.
 sorts=[b['edge_sort_index'] for b in bs]
 real0=sorts[0][sorts[0]<e0];real1=sorts[1][sorts[1]<e1]
 inv=np.empty(e0,int);inv[real0]=np.arange(e0);sortedrefs=inv[refs[real1]]
 maps={n1:np.arange(n1)%n0,e1:sortedrefs}
 # All-node arrays include dummy and alignment nodes; compare physical rows separately.
 maps[len(bs[1]['x'])]=np.arange(n1)%n0
 # All-edge arrays are in native input order unless clearly in sorted convention.
 pairs=list(zip(metas[0],metas[1])); pairs.sort(key=lambda ab: (dirs[0]/f'capture/0-{ab[0]["order"]}-0.npy').stat().st_mtime_ns if ab[0]['outputs'] else 0)
 for return_order,(a,b) in enumerate(pairs):
  assert (a['path'],a['class_name'],a['order'])==(b['path'],b['class_name'],b['order'])
  rr=dict(model=mid,return_order=return_order,order=a['order'],path=a['path'],class_name=a['class_name'],signature=a['signature'],attributes=json.dumps(a['attributes']),has_learnable_parameters=a['has_learnable_parameters'],input_shapes=json.dumps([a['inputs'],b['inputs']]),output_shapes=json.dumps([a['outputs'],b['outputs']]))
  diffs=[];details=[]
  for j,(oa,ob) in enumerate(zip(a['outputs'],b['outputs'])):
   u=np.load(dirs[0]/f'capture/0-{a["order"]}-{j}.npy',mmap_mode='r');v=np.load(dirs[1]/f'capture/0-{b["order"]}-{j}.npy',mmap_mode='r');mode='same_shape'
   if u.ndim and v.ndim and v.shape[0] in maps and u.shape[1:]==v.shape[1:]:
    ix=maps[v.shape[0]];uu=u[ix];vv=v[:len(ix)];mode='node' if len(ix)==n1 else 'sorted_real_edges'
   elif u.shape==v.shape:uu=u;vv=v
   else:details.append(dict(leaf=oa['leaf'],mapping='not_mapped'));continue
   if uu.dtype.kind not in 'fc':continue
   den=np.linalg.norm(uu.ravel());delta=np.linalg.norm((vv-uu).ravel());rel=float(delta/max(den,1e-300));diffs.append(rel);details.append(dict(leaf=oa['leaf'],mapping=mode,relative=rel,reference_norm=float(den)))
  rr['relative_difference']=max(diffs) if diffs else '';rr['leaf_details']=json.dumps(details);layerrows.append(rr)
 w.csvout(E/'layer-diff.csv',layerrows);save(E/'padding-rows.json',padding)
 first=next((r for r in layerrows if r['model']==mid and isinstance(r['relative_difference'],float) and r['relative_difference']>1e-12),None)
 save(C/(mid+'-first-diff.json'),first)
# Wait for data-driven formula/validation stage from the same session.
save(C/'analysis-ready.json',dict(status='ready'))
while not (C/'fixstage.py').exists():
 if time.time()-start>13000:raise TimeoutError('formula stage not supplied')
 time.sleep(5)
exec(compile((C/'fixstage.py').read_text(),str(C/'fixstage.py'),'exec'),globals())
