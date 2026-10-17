from pathlib import Path
C=Path(__file__).resolve().parent;R=C.parents[2]
s=(R/'experiments/cri3-nanotube-bands-paper-20261016-v1/control/infer_runner.py').read_text()
s=s.replace("real=b['global_edges_batch'][b['edge_sort_index']][:-N]>=0;assert len(real)==arr.shape[0]", "labels=b['global_edges_batch'][b['edge_sort_index']][:-N];real=labels>=0;assert len(real)==arr.shape[0]\n      present=jnp.bincount(jnp.where(b['global_batch']>=0,b['global_batch'],len(opt['ids'])),length=len(opt['ids'])+1)[:-1]>0\n      base_edges=jnp.sum(jnp.asarray(opt['base_edges'])*present)/jnp.sum(present)\n      c_real=jnp.sum(real)/base_edges")
s=s.replace("target=qr/(jnp.sum(real)/opt['reference_nononsite_edges'])+opt['reference'][path][sector]['Qpad_ref']", "target=qr/c_real+jnp.sum(jnp.asarray(opt['reference'][path][sector])*present)/jnp.sum(present)")
s=s.replace("stats.append(jnp.stack([qr,qp]));factor", "per=jnp.bincount(jnp.where(real,labels,len(opt['ids'])),weights=q,length=len(opt['ids'])+1)[:-1]\n       stats.append(jnp.concatenate([jnp.stack([qr,qp,jnp.sum(real),jnp.sum(~real),c_real]),per]));factor")
s=s.replace("dict(Qreal=float(v[0]),Qpad=float(v[1]))", "dict(Qreal=float(v[0]),Qpad=float(v[1]),real_rows=int(v[2]),padding_rows=int(v[3]),c_real=float(v[4]),per_structure_Qreal=v[5:].tolist())")
s=s.replace("key=tuple((k,tuple(v.shape),str(v.dtype)) for k,v in b.items() if hasattr(v,'shape'))", "key=tuple((k,tuple(v.shape),str(v.dtype)) for k,v in b.items() if hasattr(v,'shape'))")
(C/'infer_runner.py').write_text(s)
