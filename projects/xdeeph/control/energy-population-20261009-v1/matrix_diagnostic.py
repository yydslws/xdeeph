import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,csv,importlib.util,zipfile
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/energy-population-20261009-v1';OUT=ROOT/'results/NiBr2/energy-population-20261009-v1/diagnostic'
sys.path.insert(0,str(ROOT/'code'))
from evaluation import physical_consistency as pc
from evaluation.directional_benchmark_inputs import read_npy
from common.paths import file_sha256
s=importlib.util.spec_from_file_location('existing_energy',ROOT/'control/energy-validation-20261009-v1/analyze_energy.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
RUNS=['capacity-scan-gaussian-n160','retrain-20261002-basis-gaussian-default128-long']
def write(p,rows):
    with p.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def channels(z):
    mapping=np.load(__import__('io').BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();names={}
    for atom,ls in mapping.items():
        radial=defaultdict(int);aa=[]
        for l in ls:
            radial[int(l)]+=1
            for j in range(2*int(l)+1):aa.append(f'{"spdf"[l]}{radial[int(l)]}:component{j}')
        names[int(atom)]=aa
    return names
def one(task):
    run,sid=task;plan=old.plan();m=next(x for x in plan['models'] if x['run_id']==run);si=plan['structures'].index(sid);g=old.geometry(plan['validation_graph'],si)
    folder=Path(m['jobs']['validation']['directory']).parent
    with (folder/'prediction-provenance.csv').open() as f:r=next(r for r in csv.DictReader(f) if r['structure_id']==sid)
    path=r['path'];assert file_sha256(path)==r['sha256'];pred=pc.read_hdf5_blocks(path,g[0],g[1]);dft=g[4]
    with np.load(folder/'eigenvalues.npz') as z:pe=z['prediction'][si];de=z['dft'][si]
    total=float((pe[:,:288]-de[:,:288]).sum(axis=1).mean())
    with zipfile.ZipFile(plan['validation_graph']) as z:x=read_npy(z,f'{si}:x.npy');names=channels(z)
    error=[p-d for p,d in zip(pred,dft)];sizes=np.array([v.size for v in error]);offsets=np.r_[0,np.cumsum(sizes)];flat=np.concatenate([abs(v).ravel() for v in error]);n=int(np.ceil(.001*len(flat)))
    chosen=np.argpartition(flat,-n)[-n:];chosen=chosen[np.lexsort((chosen,-flat[chosen]))]
    selected=[np.zeros(v.shape,dtype=bool) for v in error]
    for index in chosen:
        e=int(np.searchsorted(offsets,index,side='right')-1);local=int(index-offsets[e]);selected[e].ravel()[local]=True
    initial_count=sum(int(v.sum()) for v in selected)
    lookup={tuple(k):i for i,k in enumerate(g[0])}
    for ei,key in enumerate(g[0]):
        rev=lookup[(-key[0],-key[1],-key[2],key[4],key[3])]
        union=selected[ei]|selected[rev].T;selected[ei]=union;selected[rev]=union.T.copy()
    closed_count=sum(int(v.sum()) for v in selected)
    stem=m['label']+'-'+sid
    elements=[];atoms=defaultdict(lambda:[0,0.,0.]);blocks=defaultdict(lambda:[0,0.,0.]);topstats=defaultdict(int)
    semi_masks=[];semidiag=[]
    for e,(key,diff,mask) in enumerate(zip(g[0],error,selected)):
        a,b=map(int,key[3:]);na,nb=map(int,(g[1][a],g[1][b]));onsite=bool(np.all(key[:3]==0) and a==b)
        rowlocal=np.arange(2*na)%na;collocal=np.arange(2*nb)%nb
        rowsemi=np.isin(rowlocal,[0,3,4,5])&(x[a]==28);colsemi=np.isin(collocal,[0,3,4,5])&(x[b]==28)
        semi=onsite&(rowsemi[:,None]|colsemi[None,:]);semi_masks.append(semi)
        if onsite and x[a]==28:
            semidiag.append(dict(atom_0based=a,DFT_Ni_s1_diag_up=float(dft[e][0,0].real),DFT_Ni_p1_diag_mean_up=float(np.diag(dft[e])[3:6].real.mean())))
        for rr,cc in np.argwhere(mask):
            ra,cb=int(rr%na),int(cc%nb);va=diff[rr,cc];orb_a=names[int(x[a])][ra];orb_b=names[int(x[b])][cb];is_semi=bool(semi[rr,cc]);both_semi=bool(onsite and rowsemi[rr] and colsemi[cc])
            row=dict(edge_index=e,R0=int(key[0]),R1=int(key[1]),R2=int(key[2]),atom_row=a,atom_col=b,Z_row=int(x[a]),Z_col=int(x[b]),onsite=onsite,spin_row=int(rr//na),spin_col=int(cc//nb),spatial_orbital_row=ra,spatial_orbital_col=cb,orbital_row=orb_a,orbital_col=orb_b,Ni_semicore_onsite_touched=is_semi,Ni_semicore_onsite_internal=both_semi,DFT_real=float(dft[e][rr,cc].real),DFT_imag=float(dft[e][rr,cc].imag),prediction_real=float(pred[e][rr,cc].real),prediction_imag=float(pred[e][rr,cc].imag),error_real=float(va.real),error_imag=float(va.imag),error_abs=float(abs(va)))
            elements.append(row)
            for aa in set([a,b]):atoms[aa][0]+=1;atoms[aa][1]+=float(abs(va));atoms[aa][2]+=float(abs(va)**2)
            bk=(onsite,int(x[a]),orb_a.split(':')[0],int(x[b]),orb_b.split(':')[0]);blocks[bk][0]+=1;blocks[bk][1]+=float(abs(va));blocks[bk][2]+=float(abs(va)**2)
            topstats['onsite']+=int(onsite);topstats['Ni_semicore_onsite_touched']+=int(is_semi);topstats['Ni_semicore_onsite_internal']+=int(both_semi)
    elements.sort(key=lambda r:r['error_abs'],reverse=True);write(OUT/(stem+'-top-elements.csv'),elements)
    write(OUT/(stem+'-atom-concentration.csv'),[dict(atom_0based=a,atomic_number=int(x[a]),selected_entries_touching_atom=v[0],sum_abs_matrix_error=v[1],sum_squared_matrix_error=v[2]) for a,v in sorted(atoms.items(),key=lambda kv:kv[1][1],reverse=True)])
    write(OUT/(stem+'-orbital-block-concentration.csv'),[dict(onsite=k[0],Z_row=k[1],channel_row=k[2],Z_col=k[3],channel_col=k[4],selected_count=v[0],sum_abs_error=v[1],sum_squared_error=v[2]) for k,v in sorted(blocks.items(),key=lambda kv:kv[1][1],reverse=True)])
    effects=[]
    for variant,masks in [('top_0p1pct_Hermitian_closed',selected),('all_Ni_semicore_touching_onsite',semi_masks)]:
        repaired=[np.where(mask,d,p) for mask,p,d in zip(masks,pred,dft)];ev,q=old.eigens(repaired,g)
        after=float((ev[:,:288]-de[:,:288]).sum(axis=1).mean());effect=total-after
        effects.append(dict(variant=variant,restored_entry_count=sum(int(mm.sum()) for mm in masks),original_delta_E=total,remaining_delta_E=after,removed_signed_energy_error=effect,signed_fraction_of_original_error=effect/total if abs(total)>1e-12 else None,absolute_effect_over_absolute_original_error=abs(effect)/abs(total) if abs(total)>1e-12 else None,absolute_error_reduction_fraction=(abs(total)-abs(after))/abs(total) if abs(total)>1e-12 else None))
    result=dict(label=m['label'],run_id=run,structure_id=sid,physical_directed_complex_entry_count=len(flat),initial_top_0p1pct_count=initial_count,Hermitian_closed_count=closed_count,initial_fraction=initial_count/len(flat),closed_fraction=closed_count/len(flat),maximum_matrix_error=float(flat.max()),top_minimum_matrix_error=float(min(el['error_abs'] for el in elements)),top_concentration=dict(topstats),energy_effects=effects,Ni_semicore_identification=dict(spatial_indices=[0,3,4,5],channels='s1,p1 (three components)',interpretation='inferred Ni3s/3p; graph metadata provides l and radial channel order, not principal quantum number; supported by DFT deep onsite energies',DFT_onsite_diagonals=semidiag),prediction_source=r,energy_unit=plan['energy_unit'])
    (OUT/(stem+'-summary.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(stem,json.dumps(effects),flush=True);return result
if __name__=='__main__':
    tasks=[(r,s) for r in RUNS for s in ['181','265']]
    with ProcessPoolExecutor(max_workers=4) as pool:results=list(pool.map(one,tasks))
    (OUT/'matrix-summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
