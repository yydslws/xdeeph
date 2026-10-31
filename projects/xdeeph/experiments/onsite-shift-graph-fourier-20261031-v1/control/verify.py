import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
from analyze import *
assert os.environ.get('SLURM_JOB_ID')
manifest=json.loads((C/'sources-sha256.json').read_text());changed=[]
for name,record in manifest.items():
 if 'sha256' in record and sha(name)!=record['sha256']:changed.append(name)
assert not changed,changed
errors={};counts={}
for material in ['NiBr2','CrI3']:
 g=arr(E/'data'/f'{material}-geometry.npz');L=g['L'];P=g['projectors'];pos=g['positions_ideal'];lat=g['lattice'];sub=g['sublattices'];frac=pos@np.linalg.inv(lat);nm=len(L);ns=1 if material=='NiBr2' else 2;ncell=9 if ns==1 else 4;m=3 if ns==1 else 2
 fproj=np.zeros_like(P,dtype=complex);vals=np.unique(np.round(g['eigenvalues'],8));basis=[]
 for h,k in itertools.product(range(m),repeat=2):
  W=np.zeros((nm,ns),complex)
  for s in range(ns):
   ix=np.flatnonzero(sub[:nm]==s);W[ix,s]=np.exp(2j*np.pi*(frac[ix]@np.array([h,k,0])))/np.sqrt(ncell)
  v,U=np.linalg.eigh(W.conj().T@L@W);F=W@U;basis.append(F)
  for j,value in enumerate(v):fproj[np.argmin(abs(vals-value))]+=np.outer(F[:,j],F[:,j].conj())
 err=float(np.max(abs(fproj-P)));assert err<1e-10;F=np.column_stack(basis);assert np.max(abs(F.conj().T@F-np.eye(nm)))<1e-10;errors[material+'_Fourier_vs_eigenshell_projector']=err
 # Verify all saved bootstrap arrays really have 2000 finite paired draws.
 for p in (E/'data').glob(material+'*-bootstrap-fits.npz'):
  with np.load(p) as a:
   for key in a.files:assert a[key].shape==(2000,3) and np.isfinite(a[key]).all()
 # Verify ideal topology against independently saved historical geometry.
 if material=='CrI3':
  gs=load(CJ/'control/groups.json');source=Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz');adj=g['A'];mismatch=0
  with zipfile.ZipFile(source) as z:
   shifts=np.array(list(itertools.product(range(-1,2),range(-1,2),[0])))@lat
   for records in gs.values():
    p=rd(z,f'{records[0]["index"]}:pos')[:nm];dist=np.linalg.norm(p[None,None,:,:]+shifts[:,None,None,:]-p[None,:,None,:],axis=-1);a=np.sum((dist>3)&(dist<5.5),axis=0);mismatch+=int(not np.array_equal(a,adj))
  assert mismatch==0;counts['CrI3_geometries_topology_checked']=len(gs)
# Independently compare direct graph Br DFT decoder against retained full small blocks.
ms=load(T/'control/models.json');geo=geometry('NiBr2');sid=load(ms[0]['split'])['train'][0];direct=ni_ligand_dft_val(geo,[sid])[0];b=arr(N/'retry2/models'/ms[0]['id']/'onsite'/f'{sid}.npz');err=float(np.max(abs(direct-shift(b['Br_DFT'],b['Br_Spp']))));assert err<1e-10;errors['NiBr2_Br_direct_decoder_vs_saved_block']=err
# Audit atom ordering for all historical blocks used in six models x 300 structures.
for model in ms:
 if model['material']!='NiBr2':continue
 ids=load(model['split'])['train']
 for sid in ids:
  with np.load(N/'retry2/models'/model['id']/'onsite'/f'{sid}.npz') as z:assert np.array_equal(z['Ni_atom'],np.arange(9)) and np.array_equal(z['Br_atom'],np.arange(9,27))
counts['NiBr2_historical_atom_order_files']=1800
prehash=sha(C/'predeclared.md');assert prehash==(C/'predeclared.sha256').read_text().split()[0]
save(C/'verification.json',dict(passed=True,source_files_unchanged=sum('sha256' in v for v in manifest.values()),changed_sources=changed,checks=errors,counts=counts,predeclared_sha256=prehash,job=os.environ['SLURM_JOB_ID']))
print('VERIFIED',errors,counts,flush=True)
