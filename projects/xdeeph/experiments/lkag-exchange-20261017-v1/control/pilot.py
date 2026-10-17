"""Material pilot entry point. Run only after reference gate passes.
An existing model HDF5 for the selected, identical magnetic input is required.
This script never fabricates an FM DFT Hamiltonian by rotating a non-FM one.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,argparse,zipfile
from pathlib import Path
import numpy as np
from lkag import spin_project,pairs,Spectrum
from prepare import E,R,save,GRAPHS

def converged(a,b):
 a,b=np.array(a),np.array(b);return bool(np.all(abs(a-b)<.01*np.maximum(abs(b),.01)))
def calc(rec,counts,S,H,nelec,axis,out):
 up,dn,discard=spin_project(H,counts,rec['edge_key'],axis);delta={}
 for key,u,d in zip(rec['edge_key'],up,dn):
  if np.all(key[:3]==0) and key[3]==key[4] and rec['x'][key[3]] in [24,28]:delta[int(key[3])]=u-d
 bonds=pairs(rec,counts);history=[];selected=None
 for nk in [4,6,8,12,16,24,32]:
  sp=Spectrum(rec['edge_key'],counts,S,up,dn,nelec,nk);streak=0;previous=None;contour_ok=False
  for nz in [32,64,128,256,512]:
   values,meta=sp.integrate(delta,bonds,nz);means=[float(np.mean([v for v,b in zip(values,bonds) if b['shell']==sh])) for sh in [1,2,3]]
   streak=streak+1 if previous is not None and converged(previous,means) else 0
   history.append(dict(k=nk,contour=nz,J_meV=means,gap_eV=sp.gap));save(out/'convergence.json',history)
   previous=means
   if streak>=2:contour_ok=True;break
  if not contour_ok:raise RuntimeError('Contour did not converge: no material claim permitted')
  old=[x for x in history if x['k']!=nk]
  if old and converged(old[-1]['J_meV'],means):
   if selected is not None:
    save(out/'quadrature.json',meta);save(out/'bonds.json',[dict(**b,J_meV=float(v)) for b,v in zip(bonds,values)]);save(out/'result.json',dict(J_meV=means,J13_meV=means[0]+means[2],spin_offdiagonal_discarded_max_eV=discard,converged=True));return means
   selected=nk
  else:selected=None
 raise RuntimeError('k grid did not converge: no material claim permitted')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('material',choices=['NiBr2','CrI3']);parser.add_argument('--model-h');a=parser.parse_args();selection=json.loads((E/'control/selection.json').read_text())[a.material]
 if not selection['passed']:
  save(E/'pilot'/a.material/'gate.json',dict(status='blocked_missing_FM_reference',selection=selection,DFT_computed=False,model_computed=False,oracle_computed=False));print(a.material+': reference gate failed; no material Jij generated');sys.exit(2)
 assert os.environ.get('SLURM_JOB_ID'),'Use CPU Slurm'
 assert a.model_h,'Supply same-reference model H; DFT-only is not the requested paired pilot'
 V=R/'experiments/onsite-shift-correction-20261017-v1/control';sys.path[:0]=[str(V),str(V/'deps')];import pipeline as p
 p.E=E;p.C=E/'control';p.slim.BASE=E
 prot=p.Protection(E/'pilot'/a.material/'protection');prot.add(GRAPHS[a.material],Path(a.model_h));s=selection['selected'][0]
 with zipfile.ZipFile(GRAPHS[a.material]) as z:rec=p.record(z,s['index'])
 counts,S=p.sb_for(rec,a.material,prot);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);pred=p.pc.read_hdf5_blocks(Path(a.model_h),rec['edge_key'],counts);sites=p.onsite(rec,S);oracle=p.scalar_add(pred,sites,p.labels(pred,dft,sites))
 for name,H in [('DFT',dft),('model',pred),('oracle',oracle)]:calc(rec,counts,S,H,288 if a.material=='NiBr2' else 280,s['axis'],E/'pilot'/a.material/name)
 prot.finish()
