import os,sys,json,time,subprocess,tempfile,shutil,socket,math,traceback
from pathlib import Path
import numpy as np
from scipy import linalg
import gate
from gate import E,C,R,PY,save,Task,Monitor,Reservation
import geometry as geom
KPOINTS=60

def solve(packed,kindex,dest):
 start=time.time();scratch=Path(tempfile.mkdtemp(prefix='cri3-nanotube-k-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));monitor=Monitor(scratch)
 try:
  with np.load(packed,allow_pickle=False) as data:keys=data['keys'];counts=data['counts'];Hentries=data['Hentries'];Hb=data['Hbounds'];Sentries=data['Sentries'];Sb=data['Sbounds']
  off=np.r_[0,np.cumsum(2*counts)];N=int(off[-1]);assert N==9088;H=np.zeros((N,N),complex,order='F');S=np.zeros_like(H,order='F');q14=np.array([0,1,2,4,5,3,7,8,6,11,13,9,12,10]);q19=np.r_[q14,[16,18,14,17,15]]
  for e,key in enumerate(keys):
   i,j=map(int,key[3:]);ni,nj=int(counts[i]),int(counts[j]);h=Hentries[Hb[e]:Hb[e+1]].reshape(2*ni,2*nj);s=Sentries[Sb[e]:Sb[e+1]].reshape(ni,nj);phase=np.exp(2j*np.pi*(kindex/(KPOINTS-1)/2)*key[2]);a=slice(off[i],off[i+1]);b=slice(off[j],off[j+1]);H[a,b]+=phase*h;S[a,b]+=phase*linalg.block_diag(s,s)
  # Both source paths have checked Hermiticity; require the same before roundoff symmetrization.
  herror=float(np.max(abs(H-H.conj().T)));serror=float(np.max(abs(S-S.conj().T)));assert herror<1e-6 and serror<1e-7,(herror,serror);H[:]=.5*(H+H.conj().T);S[:]=.5*(S+S.conj().T)
  monitor.sample();eig=linalg.eigh(H,S,eigvals_only=True,overwrite_a=True,overwrite_b=True,driver='gvd',check_finite=False);assert np.isfinite(eig).all() and len(eig)==9088;dest.mkdir(parents=True,exist_ok=True);np.save(dest/f'k-{kindex:03}.npy',eig);monitor.close();receipt=dict(job_id=os.environ['SLURM_JOB_ID'],kindex=kindex,k_fractional=[0,0,kindex/(KPOINTS-1)/2],matrix_dimension=N,elapsed_seconds=time.time()-start,peak_RSS_bytes=monitor.rss,peak_scratch_bytes=monitor.peak,H_hermiticity_max_abs=herror,S_hermiticity_max_abs=serror,occupied_bands=2240,VBM_at_k_eV=float(eig[2239]),CBM_at_k_eV=float(eig[2240]),S_positive_definite=True,node=socket.gethostname());save(dest/f'k-{kindex:03}-receipt.json',receipt);return receipt
 finally:
  monitor.stop.set();shutil.rmtree(scratch)

def controller(index,mag,pilot=False):
 model=gate.models[index];dest=E/'inference'/model['id']/mag;t=Task(index,dest,'tube-resources.json');success=False
 try:
  assert all(json.loads((E/'gates'/m['id']/'checks.json').read_text())['passed'] for m in gate.models)
  g=json.loads((E/'structure.json').read_text());_,meta,base=geom.source();x=np.array(g['tube_elements']);pos=np.array(g['tube_pos_A']);lat=np.array(g['tube_lattice_A']);keys,blocks=geom.overlap(x,pos,lat,t.scratch/'overlap');assert np.all(keys[:,:2]==0)
  rec=geom.record(base,x,pos,lat,keys,g['Cr_median_train_moment_uB'],np.array(g['tube_angles_rad']) if mag=='radial' else None);cal=json.loads((E/'gates'/model['id']/'calibration.json').read_text());pred,calls=t.infer('tube-'+mag,meta,[rec],['tube'],'supercell',cal['reference'],cal['reference_nononsite_edges'],audit=pilot)
  if pilot:
   audit=E/'audit';audit.mkdir(exist_ok=True)
   for p in (t.scratch/'overlap/output').glob('overlaps_*.h5'):shutil.copy2(p,audit/p.name)
   shutil.copy2(t.scratch/'overlap/overlap.dat',audit/'overlap.dat');save(audit/'receipt.json',dict(model=model['id'],magnetic_structure=mag,structure='(16,16) nanotube',raw_structure_count=1,job_id=os.environ['SLURM_JOB_ID']))
  q14=np.array([0,1,2,4,5,3,7,8,6,11,13,9,12,10]);q19=np.r_[q14,[16,18,14,17,15]];counts=np.where(x==24,14,19);H=[];S=[]
  for key in keys:
   k=tuple(map(int,key));h=pred['tube'][k];ni,nj=counts[key[3]],counts[key[4]];qi=q14 if ni==14 else q19;qj=q14 if nj==14 else q19;s=blocks[k][np.ix_(qi,qj)];H.append(h.ravel());S.append(s.ravel())
  hb=np.r_[0,np.cumsum([len(a) for a in H])];sb=np.r_[0,np.cumsum([len(a) for a in S])];packed=t.scratch/'packed-HS.npz';np.savez(packed,keys=keys,counts=counts,Hentries=np.concatenate(H),Hbounds=hb,Sentries=np.concatenate(S),Sbounds=sb);del pred,H,S,blocks,rec
  t.monitor.sample();target=E/'kpoints'/model['id']/mag;first=solve(packed,0,target) if pilot else None
  t.results.update(tube_atoms=256,Cr_atoms=64,edges=len(keys),occupied_bands=2240,packed_HS_bytes=packed.stat().st_size,raw_node_local=str(packed),S_edges_source='overlap-only OpenMX',kpoint_pilot=first);success=True
  t.monitor.close();t.reservation.peak=max(t.reservation.peak,t.monitor.peak);t.reservation.close();receipt=dict(model=model['id'],magnetic_structure=mag,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),elapsed_seconds=time.time()-t.start,peak_RSS_bytes=t.monitor.rss,peak_scratch_bytes=t.monitor.peak,raw_node_local=str(packed),scratch=str(t.scratch),scratch_retained_for_kpoint_jobs=True,pilot=pilot,results=t.results);save(dest/'receipt.json',receipt)
 except Exception as ex:traceback.print_exc();t.close(False,repr(ex));raise
 # After this job exits CPUs are free. Raw HS remain only on this node until dependent cleanup.
 print('READY',json.dumps(receipt),flush=True)

def worker(receipt):
 r=json.loads(Path(receipt).read_text());assert socket.gethostname()==r['node'];dest=E/'kpoints'/r['model']/r['magnetic_structure'];res=json.loads((C/'k-resources.json').read_text());reg=dest/('reservation-'+os.environ.get('SLURM_ARRAY_TASK_ID','0'));reg.mkdir(parents=True,exist_ok=True);reservation=Reservation(res['scratch_reserve_bytes'],reg)
 try:solve(Path(r['raw_node_local']),int(os.environ['SLURM_ARRAY_TASK_ID']),dest)
 finally:reservation.close()

def cleanup(receipt):
 r=json.loads(Path(receipt).read_text());assert socket.gethostname()==r['node'];d=Path(r['scratch']);dest=E/'kpoints'/r['model']/r['magnetic_structure'];missing=[i for i in range(KPOINTS) if not (dest/f'k-{i:03}.npy').exists()];save(E/'inference'/r['model']/r['magnetic_structure']/'cleanup.json',dict(job_id=os.environ['SLURM_JOB_ID'],missing_kpoints=missing,scratch=str(d),removed=not missing));assert d.parent==Path('/tmp') and d.name.startswith('cri3-nanotube-gate-')
 if missing:raise RuntimeError(f'missing kpoints: {missing}; retaining only this task scratch for retry')
 shutil.rmtree(d)

if __name__=='__main__':
 if sys.argv[1]=='controller':controller(int(sys.argv[2]),sys.argv[3],len(sys.argv)>4 and sys.argv[4]=='pilot')
 elif sys.argv[1]=='worker':worker(sys.argv[2])
 elif sys.argv[1]=='cleanup':cleanup(sys.argv[2])
