from pathlib import Path
import subprocess,json
E=Path(__file__).resolve().parents[3];F=E/'control/repair-v2/final';s=(F/'tensor_diagnostic_v2.py').read_text().replace("w.Task(m,'layer-diagnostic-v2')","w.Task(m,'layer-diagnostic-v3')")
s=s.replace("_,baseline=t.infer('tensor-baseline',records,meta,[[i] for i in range(4)],'observe');bd=captured['tensor-baseline'];inventory=json.loads((bd/'inventory.json').read_text());groups={}","previous=Path('/tmp/generality-27683-fcolys69');bd=next(previous.glob('*tensor-baseline'));baseline=json.loads((bd/'actual-batches.json').read_text());inventory=json.loads((bd/'inventory.json').read_text());groups={}")
old="refs=w.refs_for(records,reference['a' if name=='legacy' else name]);_,calls=t.infer('tensor-'+name,records,meta,[list(range(4))],mode,refs,[w.nononsite(a) for a in records],capacity=8);d=captured['tensor-'+name]"
new="""if name=='legacy':
   d=next(previous.glob('*tensor-legacy'));calls=json.loads((d/'actual-batches.json').read_text())
  else:
   refs=w.refs_for(records,reference[name]);_,calls=t.infer('tensor-'+name,records,meta,[list(range(4))],mode,refs,[w.nononsite(a) for a in records],capacity=8);d=captured['tensor-'+name]"""
assert old in s;s=s.replace(old,new)
start="base=np.load(bd/f'tensor-batch-{j}.npz');blabels=base['global_edges_batch'][base['edge_sort_index']][:-len(base['x'])];battrs=base['edge_attr'][base['edge_sort_index']][:-len(base['x'])];assert np.max(abs(edgeattrs[labels==j]-battrs[blabels>=0]))<1e-10,'physical edge ordering mismatch'"
replacement="""base=np.load(bd/f'tensor-batch-{j}.npz');blabels=base['global_edges_batch'][base['edge_sort_index']][:-len(base['x'])]
   raw=batch['global_edges_batch'];braw=base['global_edges_batch'];sort=batch['edge_sort_index'][:-len(batch['x'])];bsort=base['edge_sort_index'][:-len(base['x'])]
   rank=np.full(len(raw),-1);rank[raw==j]=np.arange(np.sum(raw==j));brank=np.full(len(braw),-1);brank[braw>=0]=np.arange(np.sum(braw>=0))
   sel=np.flatnonzero(labels==j);bsel=np.flatnonzero(blabels>=0);perm=sel[np.argsort(rank[sort[sel]])];bperm=bsel[np.argsort(brank[bsort[bsel]])]
   assert np.array_equal(rank[sort[perm]],brank[bsort[bperm]]),'original physical edge IDs differ'
   direct=float(np.max(abs(batch['edge_attr'][perm]-base['edge_attr'][bperm])));indirect=float(np.max(abs(batch['edge_attr'][batch['edge_sort_index'][perm]]-base['edge_attr'][base['edge_sort_index'][bperm]])))
   assert min(direct,indirect)<1e-10,('physical edge attributes differ',direct,indirect)
   w.save(t.dest/f'edge-map-{name}-{sid}.json',dict(mapping='sorted row -> original per-structure edge ordinal',real_edges=len(perm),edge_ordinals_equal=True,edge_attr_direct_max_abs=direct,edge_attr_permuted_max_abs=indirect))"""
assert start in s;s=s.replace(start,replacement)
s=s.replace("[labels==j];b=np.load(bd/f'tensor-{j}-{bslot}-{side}.npy')[blabels>=0]","[perm];b=np.load(bd/f'tensor-{j}-{bslot}-{side}.npy')[bperm]")
s=s.replace('  original_rmtree(d)\n original_rmtree(bd);shutil.rmtree=original_rmtree;t.close(True)',"  if d.is_relative_to(t.scratch):original_rmtree(d)\n shutil.rmtree=original_rmtree;t.close(True)")
(F/'tensor_diagnostic_v3.py').write_text(s)
s=(F/'merge_report_v2.py').read_text().replace('layer-diagnostic-v2/','layer-diagnostic-v3/');(F/'merge_report_v3.py').write_text(s)
