from pathlib import Path
import json,numpy as np
O=Path(__file__).resolve().parent

def measure(tag):
 b=np.load(O/'T7/n1/batch-00.npz');s=np.load(O/f'T8/{tag}/batch-00.npz');sz=np.load(next((O/f'T8/{tag}/inputs/graph').glob('*.npz')));lookup={tuple(k):i for i,k in enumerate(sz['0:edge_key'])};prim=np.load(O/f'T8/{tag}/primitive-edge-map.npy');pz=np.load(O/'inputs/n1/graph/CrI3-batch-dependence-n1.infer-HwithM.memory.npz');bg=b['global_edges_batch'][b['edge_sort_index']];sg=s['global_edges_batch'][s['edge_sort_index']];keys={tuple(k):i for i,k in enumerate(b['edge_key'][:-len(b['x'])]) if bg[i]==0};sp=[];pr=[]
 for i,k in enumerate(s['edge_key'][:-len(s['x'])]):
  if sg[i]!=0:continue
  pk=tuple(pz['0:edge_key'][prim[lookup[tuple(k)]]]);assert pk in keys;sp.append(i);pr.append(keys[pk])
 rows=[]
 for l in range(3):
  u=np.load(O/f'T7/n1/norm-00-{l}-0.npy')[pr];v=np.load(O/f'T8/{tag}/norm-00-{l}-0.npy')[sp];inputrel=float(np.linalg.norm(v-u)/np.linalg.norm(u));u=np.load(O/f'T7/n1/norm-00-{l}-1.npy')[pr];v=np.load(O/f'T8/{tag}/norm-00-{l}-1.npy')[sp];alpha=float(np.vdot(u,v).real/np.vdot(u,u).real);rows.append({'cell':tag,'layer':l,'real_hopping_edges':len(pr),'input_relative_difference':inputrel,'norm_output_best_scalar':alpha,'norm_output_scalar_fit_relative_residual':float(np.linalg.norm(v-alpha*u)/np.linalg.norm(v))})
 return rows
if __name__=='__main__':
 import sys
 print(json.dumps(measure(sys.argv[1]),indent=2))
