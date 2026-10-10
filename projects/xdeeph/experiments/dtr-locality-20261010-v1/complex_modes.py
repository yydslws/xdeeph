"""Supplement real scaling modes with literal 6 x N complex SVD diagnostics."""
import os
for k,v in {'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu'}.items():os.environ[k]=v
import json,csv,ast,zipfile,importlib.util
from pathlib import Path
from collections import deque
import numpy as np
R=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('old',R/'experiments/fp64-mechanism-20261009/analyze.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);npy=old.npy
node=next(x for x in ast.parse((OUT/'analyze.py').read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='geometry');exec(compile(ast.Module(body=[node],type_ignores=[]),str(OUT/'analyze.py'),'exec'))
def read(p):return json.loads(Path(p).read_text())
def index(directory,expected=None):
 idx={}
 for p in (Path(directory)/'outputs').rglob('hamiltonian_pred.h5'):
  assert p.parent.name not in idx;idx[p.parent.name]=p
 return idx
old.output_index=index
sources=[]
for item in read(R/'control/a3-fp64-20261009/a3-plan.json')['models']:
 m=read(Path(item['out'])/'manifest.json');m['job_dir']=str(Path(item['out'])/'jobs'/item['run_id']/'combined');sources.append(('audit',item,m))
for item in read(R/'experiments/fp64-mechanism-20261009/scaling-submission.json'):
 m=read(Path(item['folder'])/'manifest.json');m['combined_records']=[dict(r,source_id=r['source_id'] if r['lambda_value']==1 else 'excluded-'+r['source_id']) for r in m['combined_records']];sources.append(('scaling4',item,m))
for item in read(R/'experiments/fp64-noise-validation/manifest.json')['models']:
 j=next(j for j in item['jobs'] if j['name']=='fp64');base=read(item['formal_manifest']);rr=[dict(r,profile='zero' if r.get('kind')=='zero' else r.get('profile','excluded'),source_id=r.get('source_id',r.get('structure_id','excluded'))) for r in j['profile']['records']];m={**base,'combined_graph':j['profile']['graph_path'],'combined_records':rr,'job_dir':str(Path(j['config']).parent),'formal_row':{'run_id':item['run_id']}};sources.append(('noise4',item,m))
inv=list(csv.DictReader((OUT/'data-inventory.csv').open()));gm=list(csv.DictReader((OUT/'global-mode.csv').open()));lookup={tuple(r[k] for k in ('dataset','material','run_id','structure_id','direction','region')):r for r in gm};shell=read(OUT/'layer-definitions.json');geoms={};count=0
for ds,item,m in sources:
 mat=item['material'];run=item['run_id'];m['material']=mat
 sids=[r['structure_id'] for r in inv if r['dataset']==ds and r['material']==mat and r['run_id']==run and r['available_directions']=='tangent_1;tangent_2']
 for sid in sids:
  if (mat,sid) not in geoms:geoms[mat,sid]=geometry(m,sid)
  parts,hops,real,edgeid,valid=geoms[mat,sid];rb=np.searchsorted(shell[mat]['real_boundaries_A'],real,side='right');num_blocks=5 if mat=='CrI3' else 3
  masks={'near_hop0':parts['hopping']&(hops==0),'remote_hop_ge1':parts['hopping']&(hops>=1),'outside_receptive':parts['hopping']&(hops>num_blocks)}
  masks.update({'hop_'+str(h):parts['hopping']&(np.minimum(hops,4)==h) for h in shell[mat]['hop_nonempty_bins']});masks.update({'real_'+str(h):parts['hopping']&(rb==h) for h in range(len(shell[mat]['real_boundaries_A'])+1)})
  for dr,v,s,_,_,_ in old.load(m,sid):
   for label,mask in masks.items():
    r=lookup[ds,mat,run,sid,dr,label];w=np.flatnonzero(valid&mask[edgeid]);V=v[:,w];energy=0.;explain=0.;ar=0.;ad=0.;alpha=np.zeros(6,dtype=complex)
    if len(w) and np.linalg.norm(V)>0:
     gram=V@V.conj().T;lam,U=np.linalg.eigh(gram);alpha=U[:,-1]*np.sqrt(max(0,lam[-1]));energy=float(max(0,lam[-1])/np.trace(gram).real);res,_,_=old.fit(alpha[:,None],s);ar=float(np.linalg.norm(res));explain=ar**2/(float(r['R_squared'])+1e-300);ad=ar/(np.linalg.norm(alpha)+1e-12)
    assert energy<=1+1e-10 and explain<=1+1e-8
    r.update(complex_sv1_response_energy_fraction=energy,complex_sv1_explained_R_squared_fraction=explain,complex_alpha_R=ar,complex_alpha_DTR=float(ad),complex_alpha_real=json.dumps(alpha.real.tolist()),complex_alpha_imag=json.dumps(alpha.imag.tolist()));count+=1
 print('complex SVD',ds,mat,run,flush=True)
with (OUT/'global-mode.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=list(gm[0]));w.writeheader();w.writerows(gm)
(OUT/'complex-mode-check.json').write_text(json.dumps({'passed':True,'rows':count,'matrix':'6 x valid complex elements','primary_real_matrix':'6 x (real and imaginary elements); real alpha tests true common scalar scaling'},indent=2)+'\n')
print('COMPLETE',count,flush=True)
