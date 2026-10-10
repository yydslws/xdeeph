from pathlib import Path
import json,numpy as np
OUT=Path(__file__).resolve().parent;r=json.loads((OUT/'T5-complete.json').read_text());first=r['first_difference'];caps=[json.loads((OUT/'T5'/f'n{n}'/'capture.json').read_text()) for n in [1,2]]
maps=[{tuple(x['path']):x for x in c['records']} for c in caps];selectors=[]
for n in [1,2]:
    b=np.load(OUT/'T5'/f'n{n}'/'batch.npz');N=len(b['x']);E=len(b['global_edges_batch']);g=b['global_edges_batch'][b['edge_sort_index']]
    selectors.append({N:np.flatnonzero(b['global_batch']==0),E:np.flatnonzero(g==0),E-N:np.flatnonzero(g[:-N]==0)})
values=[]
for path,a in maps[0].items():
    if '__call__' not in path:continue
    ci=path.index('__call__')
    if '/'.join(path[:ci])!=first['path'] or int(path[ci+2])!=first['occurrence']:continue
    u=np.load(a['file']);v=np.load(maps[1][path]['file'])
    if u.ndim and u.shape[0] in selectors[0] and v.shape[0] in selectors[1]:u=u[selectors[0][u.shape[0]]];v=v[selectors[1][v.shape[0]]]
    if u.shape==v.shape:values.append((u.ravel(),v.ravel()))
den=sum(float(np.vdot(u,u).real) for u,v in values);alpha=sum(np.vdot(u,v) for u,v in values)/den;error=np.sqrt(sum(float(np.vdot(v-alpha*u,v-alpha*u).real) for u,v in values)/den)
fit={'module':first['path'],'occurrence':first['occurrence'],'best_scalar_real':float(alpha.real),'best_scalar_imag':float(alpha.imag),'relative_residual_after_scaling':float(error),'reference_1_over_sqrt2':float(1/np.sqrt(2)),'reference_1_over_2':0.5}
(OUT/'T5-first-scale-fit.json').write_text(json.dumps(fit,indent=2)+'\n');print(json.dumps(fit,indent=2))
