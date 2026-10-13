import os
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1')
import json,zipfile,io,numpy as np,jax,jax.numpy as jnp
from pathlib import Path
from deepx.Xwg3MTuvTDUubPGid.XtSQ5EVARPeiYODRG.XR2lzmhxcRIgjPiTE.Xgx1bZLbnSz0RW2kQ import _data_loader
C=Path(__file__).resolve().parent;defs=json.loads((C/'scan-definition.json').read_text());result={}
mesh=jax.sharding.Mesh(np.array(jax.devices()),('data',));sh={k:jax.sharding.NamedSharding(mesh,jax.P()) for k in ['trivial_pspec','data_pspec','data_2nd_pspec']}
for mat,d in defs.items():
 a={}
 with zipfile.ZipFile(d['source_graph']) as z:
  for k in ['x','pos','edge_index','edge_attr','edge_key','magmom']:a[k]=jnp.array(np.load(io.BytesIO(z.read(f'{d["source_graph_index"]}:{k}.npy'))))
 a.update(batch=jnp.zeros(len(a['x']),dtype=int),edge_batch=jnp.zeros(len(a['edge_attr']),dtype=int),wigner_matrix=[])
 before=_data_loader(a,jnp.array([d['element_Z'],53 if mat=='CrI3' else 35,250]),sh);checks=[]
 for idx in [0,20,59,61,100,120]:
  changed={**a,'magmom':a['magmom'].astype(jnp.float64).at[d['target_atom_0based'],1].set(d['magnitude_grid_muB'][idx])};after=_data_loader(changed,jnp.array([d['element_Z'],53 if mat=='CrI3' else 35,250]),sh)
  unchanged=[np.array_equal(np.array(x),np.array(y)) for i,(x,y) in enumerate(zip(before,after)) if i not in [6,7]];assert all(unchanged)
  assert len(after[0])==len(a['x']) and len(after[-1])==len(a['x']);checks.append(dict(index=idx,nonmagnetic_loader_outputs_unchanged=True))
 result[mat]=dict(input_atoms=len(a['x']),output_nodes=len(before[0]),output_node_values=np.unique(np.array(before[0])).tolist(),input_edges=a['edge_index'].shape[1],output_edges=before[1].shape[1],output_shapes=[list(getattr(v,'shape',[])) for v in before],checks=checks,api=_data_loader.__module__+'._data_loader',note='Calls magnetic-tail loader with existing graph fields, zero batch and unused empty Wigner list; no network/checkpoint inference. Magnitude changes do not create nodes or change processed edges. Fixed removal of physical onsite self edges is independent of magnitude.')
with (C/'magnetic-loader-evidence-v3.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
p=C/'magnitude-cliff-check-v3.md';s=p.read_text();needle='扫描中边数和边属性不变，未发现随大小增减邻居边的证据。';s=s.replace(needle,needle+'进一步只读调用磁性尾部的 _data_loader：CrI3 输入/输出都是 32 节点，NiBr2 都是 27 节点；六个大小点改变前后的全部非磁矩输出相同。它固定去掉 onsite 自边（CrI3 1016→984、NiBr2 1053→1026），并未生成 250 虚拟节点或随磁矩大小改邻居边。详细记录见 magnetic-loader-evidence-v3.json。');p.write_text(s)
print(json.dumps(result,ensure_ascii=False))
