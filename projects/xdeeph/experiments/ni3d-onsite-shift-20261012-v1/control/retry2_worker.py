from onsite_lib import *
import tomllib,time,signal,h5py
from concurrent.futures import ProcessPoolExecutor
from scipy import linalg
import storage_slim as slim
slim.BASE=E;slim.CACHE=E/'control/unused-readonly-cache';slim.POLICY.update(mode='stats-only',models=[],structures=[])
s=module('onsite_mechanism',R/'control/storage-slim-20261011/v2/mechanism-slim.py')
# Do not persist failed raw inference to /share. Keep owned node-local scratch
# intact on failure; this also makes the 20-GiB persistent budget enforceable.
class LocalTask(slim.Task):
 def __exit__(self,typ,err,tb):
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err),source_hashes=self.hashes,node_local_scratch_preserved=str(self.scratch));slim.save(self.dest/'receipt.json',self.receipt)
  return False
G=None;DEST=None;PRED=None;SCALAR=None;CONST=None;SHIFT=None;SFLAT=None

def init():
 global G,SFLAT
 s.initialize();G=s.G
 sb=s.pc.decode_spatial_overlap(G['ov'],G['keys'],G['counts'],G['common'])
 SFLAT=np.concatenate([linalg.block_diag(b,b).ravel() for b in sb]).astype(np.complex128)
 G['sb']=sb;onsite=[]
 defs=load(V/'layer-definitions.json')['spatial_index_labels']
 for e,k in enumerate(G['keys']):
  if np.all(k[:3]==0) and k[3]==k[4]:
   atom=int(k[3]);element=int(G['atoms'][atom]);target='Ni_3d' if element==28 else 'Br_p';ix=np.flatnonzero(np.array(defs[str(element)])==target);n=G['counts'][atom];spin=np.r_[ix,ix+n]
   onsite.append(dict(edge=e,atom=atom,element=element,ix=ix,spin=spin,overlap=G['sb'][e][np.ix_(ix,ix)]))
 G['onsite']=onsite
 assert len([b for b in onsite if b['element']==28])==9
 # One d radial set in this basis; use S_dd if numerically nonidentity.
 G['Ni_Sdd_identity_max_abs']=max(float(abs(b['overlap']-np.eye(len(b['ix']))).max()) for b in onsite if b['element']==28)

def reopen_archive():
 # Forked processes must never share the parent's file descriptor offset.
 G['z'].close();G['z']=zipfile.ZipFile(G['inp']['source'])

def read_prediction(ti):
 sid=G['inp']['train'][ti]
 with h5py.File(PRED[sid]) as f:
  assert f['entries'].dtype==np.complex128 and np.array_equal(f['atom_pairs'][:],G['keys']) and np.array_equal(f['chunk_boundaries'][:],G['boundaries'])
  v=f['entries'][:]
 label=s.w.npy(G['z'],f'{G["ix"][sid]}:label.npy').ravel()[G['perm']].astype(np.complex128)
 assert np.isfinite(v).all();return sid,v,label

def geometry_features(si):
 z=G['z'];pos=s.w.npy(z,f'{si}:pos.npy');lat=s.w.npy(z,f'{si}:lattice.npy').reshape(3,3);mag=s.w.npy(z,f'{si}:magmom.npy').astype(np.float64)
 assert mag.dtype==np.float64
 from evaluation.directional_benchmark_inputs import to_cartesian
 assert mag.shape==(len(pos),4),mag.shape
 mag=to_cartesian(mag)
 near=[];bond=[];neighbors=[]
 translations=np.array(list(__import__('itertools').product(range(-2,3),repeat=3)))
 for b in G['onsite']:
  if b['element']!=28:continue
  a=b['atom'];shell=[];bl=[]
  for j,el in enumerate(G['atoms']):
   ds=pos[j]-pos[a]+translations@lat;dist=np.linalg.norm(ds,axis=1)
   for rr,t in zip(dist,translations):
    if rr<1e-8:continue
    if el==28:shell.append((float(rr),j,t))
    elif el==35:bl.append(float(rr))
  rmin=min(r[0] for r in shell);selected=[r for r in shell if r[0]<=rmin+.02]
  cos=[float(np.dot(mag[a],mag[j])/(np.linalg.norm(mag[a])*np.linalg.norm(mag[j]))) for _,j,_ in selected]
  bmin=min(bl);bsel=[r for r in bl if r<=bmin+.02]
  near.append(np.mean(cos));bond.append(np.mean(bsel));neighbors.append(len(selected))
 return np.array(near),np.array(bond),np.array(neighbors)

def extract(ti):
 sid,v,label=read_prediction(ti);delta=v-label;sens=np.load(V/'sensitivities'/f'{sid}.npy');assert abs((sens*SFLAT).sum()-180)<1e-8;num=float(np.vdot(SFLAT,delta).real);den=float(np.vdot(SFLAT,SFLAT).real)
 ni=[];nd=[];ns=[];br=[];bd=[];bs=[];natom=[];batom=[];ni_sens=[];br_sens=[]
 for b in G['onsite']:
  e=b['edge'];begin,end=G['boundaries'][e:e+2];n=G['counts'][b['atom']];ii=np.ix_(b['spin'],b['spin'])
  pb=v[begin:end].reshape(2*n,2*n)[ii];db=label[begin:end].reshape(2*n,2*n)[ii];se=sens[begin:end].reshape(2*n,2*n)[ii]
  if b['element']==28:ni.append(pb);nd.append(db);ns.append(b['overlap']);natom.append(b['atom']);ni_sens.append(se)
  else:br.append(pb);bd.append(db);bs.append(b['overlap']);batom.append(b['atom']);br_sens.append(se)
 cos,bond,neighbor=geometry_features(G['ix'][sid]);p=DEST/'onsite'/f'{sid}.npz';p.parent.mkdir(exist_ok=True)
 np.savez_compressed(p,structure=np.array(sid),Ni_atom=np.array(natom),Br_atom=np.array(batom),Ni_model=np.array(ni),Ni_DFT=np.array(nd),Ni_Sdd=np.array(ns),Br_model=np.array(br),Br_DFT=np.array(bd),Br_Spp=np.array(bs),Ni_sensitivity=np.array(ni_sens),Br_sensitivity=np.array(br_sens),magnetic_cosine=cos,Ni_Br_bond_A=bond,Ni_neighbor_count=neighbor,Ni_spatial_index=np.arange(9,14),Br_spatial_index=np.arange(3,9),Br_radial_model=np.array(br)[:,np.array([[0,1,2,6,7,8],[3,4,5,9,10,11]])[:,:,None],np.array([[0,1,2,6,7,8],[3,4,5,9,10,11]])[:,None,:]],Br_radial_DFT=np.array(bd)[:,np.array([[0,1,2,6,7,8],[3,4,5,9,10,11]])[:,:,None],np.array([[0,1,2,6,7,8],[3,4,5,9,10,11]])[:,None,:]])
 return dict(index=ti,numerator=num,denominator=den,delta_norm2=float(np.vdot(delta,delta).real),total=float((sens*delta).real.sum()),global_sensitivity=float((sens*SFLAT).real.sum()),all_mae=float(abs(delta).mean()),all_sensitivity=float(abs(sens).mean()))

# A single model-wide global c*S is a harmless gauge. Never subtract a
# structure-dependent fitted global c, which would change magnetic energy differences.
def split_ni(pb,db,ov):
 d=pb-db-SCALAR*linalg.block_diag(ov,ov);n=len(ov);h0=(d[:n,:n]+d[n:,n:])/2
 c=float(np.vdot(ov,h0).real/np.vdot(ov,ov).real)
 aa=c*ov;rest=h0-aa;bb=np.diag(np.diag(rest));cc=rest-bb
 assert np.max(abs(h0-aa-bb-cc))<1e-12
 return c,(aa,bb,cc)

def corrected_one(ti):
 sid,v,label=read_prediction(ti);g=G;sens=np.load(V/'sensitivities'/f'{sid}.npy');base=[];df=[]
 for e,(a,b) in enumerate(zip(g['boundaries'][:-1],g['boundaries'][1:])):
  base.append((v[a:b]-SCALAR*SFLAT[a:b]).reshape(*g['shapes'][e]));df.append(label[a:b].reshape(*g['shapes'][e]))
 with np.load(DEST/'onsite'/f'{sid}.npz') as a:
  coefficients=[];parts=np.zeros(3);atom=0;mae_diag=[];mae_ni=[];mae_br=[];sen_ni=[];sen_br=[]
  for b in g['onsite']:
   e=b['edge'];ii=np.ix_(b['spin'],b['spin']);begin,end=g['boundaries'][e:e+2];se=sens[begin:end].reshape(*g['shapes'][e])[ii]
   if b['element']==28:
    c,split=split_ni(a['Ni_model'][atom],a['Ni_DFT'][atom],b['overlap']);coefficients.append(c)
    for j,part in enumerate(split):parts[j]+=float((se*linalg.block_diag(part,part)).real.sum())
    dd=a['Ni_model'][atom]-a['Ni_DFT'][atom];mae_diag.extend(abs(np.diag(dd)));mae_ni.extend(abs(dd).ravel());sen_ni.extend(abs(se).ravel());atom+=1
   else:
    dd=v[begin:end].reshape(*g['shapes'][e])[ii]-df[e][ii];mae_br.extend(abs(dd).ravel());sen_br.extend(abs(se).ravel())
  def blocks(mode):
   hb=[b.copy() for b in base];atom=0
   for b in g['onsite']:
    e=b['edge'];ii=np.ix_(b['spin'],b['spin'])
    if b['element']==28:
     if mode in [1,2]:
      c=CONST[ti] if mode==1 else coefficients[atom];hb[e][ii]-=c*linalg.block_diag(b['overlap'],b['overlap'])
     elif mode in [3,5]:hb[e][ii]=df[e][ii]
     atom+=1
    elif mode in [4,5]:hb[e][ii]=df[e][ii]
   return hb
  # Use exactly v2's full generalized eigensolver and sorted valence 109--288.
  geom=(g['keys'],g['counts'],g['lat'],g['sk'],None,None,None,None,None,g['minS']);energies=[]
  for mode in range(6):
   ev,q=s.energy.eigens(base if mode==0 else blocks(mode),geom,verify=ti==0 and mode in [0,3,5]);energies.append(float(ev[:,108:288].sum(1).mean()))
  row=dict(structure=sid,a=np.array(coefficients),parts=parts,energies=np.array(energies),mae=np.array([np.mean(mae_diag),np.mean(mae_ni),np.mean(mae_br)]),sensitivity=np.array([np.mean(sen_ni),np.mean(sen_br)]))
  # Per-structure progress retained before raw cleanup.
  np.savez_compressed(DEST/'structures'/f'{sid}.npz',**row)
  print('exact',DEST.name,ti,'/300',flush=True)
  return row


def context(index):
 global DEST,PRED,SCALAR,CONST
 m=load(E/'models.json')[index];init();DEST=E/'retry2/models'/m['id']
 old=load(E/'models'/m['id']/'receipt.json');scratch=Path(old['scratch'])
 assert scratch.is_dir() and scratch.parent==Path('/tmp') and (scratch/'.owned-task').is_file()
 import platform
 assert platform.node()==old['hostname'],(platform.node(),old['hostname'])
 PRED={r['state_id']:Path(r['path']) for r in old['raw'] if r['name']=='hamiltonian_pred.h5'}
 assert set(PRED)==set(G['inp']['train'])
 return m,old

def prepare(index):
 global SCALAR,CONST
 m,old=context(index);DEST.mkdir(parents=True,exist_ok=False)
 # Reuse only byte-identical completed inference from this experiment.
 slim.verify(old['source_hashes'])
 for item in old['raw']:assert sha(item['path'])==item['sha256']
 save(DEST/'inference-receipt.json',old)
 with ProcessPoolExecutor(max_workers=4,initializer=reopen_archive) as pool:rows=list(pool.map(extract,range(300)))
 SCALAR=sum(r['numerator'] for r in rows)/sum(r['denominator'] for r in rows)
 cstruct=np.array([r['numerator']/r['denominator'] for r in rows]);norm=sum(r['delta_norm2'] for r in rows);explained=SCALAR**2*sum(r['denominator'] for r in rows)/norm
 shift=[]
 for sid in G['inp']['train']:
  with np.load(DEST/'onsite'/f'{sid}.npz') as a:shift.append([split_ni(pb,db,ov)[0] for pb,db,ov in zip(a['Ni_model'],a['Ni_DFT'],a['Ni_Sdd'])])
 shift=np.array(shift);fold=np.load(E/'crossfit-fold.npy');CONST=np.array([shift[fold!=f].mean() for f in fold]);(DEST/'structures').mkdir()
 np.savez_compressed(DEST/'extraction.npz',a=shift,total=np.array([r['total'] for r in rows]),global_sensitivity=np.array([r['global_sensitivity'] for r in rows]),all_mae=np.array([r['all_mae'] for r in rows]),all_sensitivity=np.array([r['all_sensitivity'] for r in rows]),global_c_per_structure=cstruct,crossfit_c=CONST)
 save(DEST/'global-gauge.json',dict(c=SCALAR,c_per_structure_mean=float(cstruct.mean()),c_per_structure_std=float(cstruct.std(ddof=1)),error_squared_norm_explained_fraction=explained,fit='one model-wide real scalar: sum Re <S,delta>/sum ||S||2',Ni_Sdd_identity_max_abs=G['Ni_Sdd_identity_max_abs'],Ni_translation_definition='trace(h0)/5; numerically equivalent Sdd fit',crossfit_constant_fold0=float(shift[fold==1].mean()),crossfit_constant_fold1=float(shift[fold==0].mean())))
 save(DEST/'extraction-completion.json',dict(done=True,structures=300,source_raw_SHA256_verified=True,independent_ZIP_per_process=True))
 print('EXTRACTION DONE',m['id'],flush=True)

def exact_chunk(index,chunk):
 global SCALAR,CONST
 m,old=context(index);SCALAR=load(DEST/'global-gauge.json')['c'];CONST=np.load(DEST/'extraction.npz')['crossfit_c']
 begin=chunk*10
 with ProcessPoolExecutor(max_workers=4,initializer=reopen_archive) as pool:rows=list(pool.map(corrected_one,range(begin,min(begin+10,300))))
 save(DEST/f'exact-chunk-{chunk:02d}.json',dict(done=True,indices=list(range(begin,min(begin+10,300))),CPU_only=True,cpus=4))

def finish(index):
 m,old=context(index);ids=G['inp']['train'];z=np.load(DEST/'extraction.npz');exact=[]
 for chunk in range(30):assert load(DEST/f'exact-chunk-{chunk:02d}.json')['done']
 for sid in ids:
  with np.load(DEST/'structures'/f'{sid}.npz') as a:exact.append({k:a[k] for k in a.files})
 np.savez_compressed(DEST/'statistics.npz',structures=np.array(ids),a=z['a'],total=z['total'],global_sensitivity=z['global_sensitivity'],a_b_c=np.array([r['parts'] for r in exact]),energies=np.array([r['energies'] for r in exact]),mae=np.column_stack([np.array([r['mae'] for r in exact]),z['all_mae']]),sensitivity=np.column_stack([np.array([r['sensitivity'] for r in exact]),z['all_sensitivity']]),global_c_per_structure=z['global_c_per_structure'],crossfit_c=z['crossfit_c'])
 # Adopt precisely this experiment's owned failed scratch into the standard
 # stats-only lifecycle. All 300 raw hashes and protected source hashes checked.
 t=LocalTask.__new__(LocalTask);t.dest=DEST;t.scratch=Path(old['scratch']);t.token=(t.scratch/'.owned-task').read_text();t.receipt=old.copy();t.receipt.update(task_id='Ni3d-retry2-'+m['id'],status='running',resumed_from=str(E/'models'/m['id']/'receipt.json'));t.hashes=old['source_hashes'];t.policy=dict(mode='stats-only',models=[],structures=[]);t.model_id=m['id']
 for item in t.receipt['raw']:assert sha(item['path'])==item['sha256']
 t.receipt['manifest']=dict(path=str(M/'first-order-inputs.json'),sha256=sha(M/'first-order-inputs.json'),records=[dict(state_id=sid,source_id=sid,kind='training') for sid in ids])
 t.receipt['small_blocks']=dict(Ni_shape=[9,10,10],Br_shape=[18,12,12],Br_radial_shape=[18,2,6,6],complex_dtype='complex128',models_and_DFT=True,estimated_bytes=load(E/'submission-estimate.json')['onsite_npz_uncompressed_upper_bound_GiB']*2**30/7,actual_npz_bytes=sum(p.stat().st_size for p in (DEST/'onsite').glob('*.npz')))
 save(DEST/'completion.json',dict(done=True,model=m['id'],structures=300,exact_corrections=5,precision='N3 fp64 bs1 float64 magmom complex128 diffusion_iterations2',k_points=16,valence_bands=[109,288]));t.finish();print('MODEL DONE',m['id'],flush=True)
if __name__=='__main__':
 stage=sys.argv[1];index=int(sys.argv[2])
 if stage=='prepare':prepare(index)
 elif stage=='exact':exact_chunk(index,int(sys.argv[3]))
 elif stage=='finish':finish(index)
