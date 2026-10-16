import os,sys,json,time,subprocess,tempfile,threading,shutil,ast,hashlib,re,socket,traceback
from pathlib import Path
import numpy as np,h5py
from scipy import linalg
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];I=Path('/share/lws/environments/openmx-3.9-overlap');start=time.time();result={};peak=[0];done=threading.Event()
def save():
 (E/'validation/checks.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
def tree(p):
 return sum(x.stat().st_size for x in p.rglob('*') if x.is_file())
def monitor(p):
 while not done.wait(.25):peak[0]=max(peak[0],tree(p))
q14=np.array([0,1,2,4,5,3,7,8,6,11,13,9,12,10]);q19=np.r_[q14,[16,18,14,17,15]]
points=np.array([[0,0,0],[.137,.219,.071],[.311,.083,.193],[.417,.271,.127]])
scratch=Path(tempfile.mkdtemp(prefix='cri3-nanotube-overlap-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));threading.Thread(target=monitor,args=(scratch,),daemon=True).start()
try:
 val={}
 for el in ['Ni','Br','Cr','I']:
  vps='Ni_PBE19H' if el=='Ni' else el+'_PBE19';p=I/f'openmx3.9/DFT_DATA19/VPS/{vps}.vps';text=p.read_text();m=re.search(r'^\s*valence\.electron\s+(\S+)',text,re.M);assert m,(el,'missing valence.electron');val[el]=float(m.group(1))
 result['valence_electrons_from_VPS']=val;save()
 for mat in ['NiBr2','CrI3']:
  dest=E/'validation'/mat;p=scratch/mat;p.mkdir();shutil.copyfile(dest/'overlap.dat',p/'overlap.dat')
  with (dest/'openmx.log').open('w') as f:
   t=time.time();subprocess.run([str(I/'openmx3.9/source/openmx'),'overlap.dat','-nt','8'],cwd=p,stdout=f,stderr=subprocess.STDOUT,check=True)
  result[mat]={'overlap_wall_seconds':time.time()-t};save()
  with np.load(dest/'reference.npz',allow_pickle=True) as z:rec={k:z[k] for k in z.files}
  keys=rec['edge_key'];counts=np.where(np.isin(rec['x'],[24,28]),14,19);wanted={(*map(int,k[:3]),int(k[3]+1),int(k[4]+1)) for k in keys};found={}
  for file in (p/'output').glob('overlaps_*.h5'):
   with h5py.File(file) as h:
    for key in h:
     k=tuple(ast.literal_eval(key));assert k not in found;found[k]=h[key][()]
  extra=sorted(set(found)-wanted);missing=sorted(wanted-set(found));result[mat].update(graph_blocks=len(wanted),S_blocks=len(found),extra_keys=extra,missing_keys=missing,block_sets_equal=not extra and not missing);save();assert not extra and not missing,f'{mat} block sets mismatch'
  blocks=[]
  for k in keys:
   v=found[(*map(int,k[:3]),int(k[3]+1),int(k[4]+1))];n,m=counts[k[3]],counts[k[4]];q1=q14 if n==14 else q19;q2=q14 if m==14 else q19;blocks.append(v[np.ix_(q1,q2)])
  if mat=='NiBr2':
   diffs=[float(abs(b-rec['overlap'][e].reshape(19,19)[:b.shape[0],:b.shape[1]]).max()) for e,b in enumerate(blocks)]
   first=(-1,-1,0,1,14);values=found[first].ravel()[:3];expected=np.array([-9.186164657007066e-8,4.410228430421482e-6,-4.000965129164702e-6])
   result[mat].update(S_graph_max_abs=max(diffs),public_first_key=list(first),public_first_three=expected.tolist(),computed_first_three=values.tolist(),first_three_max_abs=float(abs(values-expected).max()));save()
   assert max(diffs)<=1e-6,f'NiBr2 S max diff {max(diffs)} > 1e-6'
   assert np.allclose(values,expected,rtol=1e-6,atol=1e-10),'NiBr2 public first three do not match'
  else:
   assert len(found)==1016
   Hblocks=[]
   for e,k in enumerate(keys):
    n,m=counts[k[3]],counts[k[4]];b=rec['label'][e].reshape(2,2,19,19)[:,:,:n,:m];Hblocks.append(b.transpose(0,2,1,3).reshape(2*n,2*m).astype(complex))
   offsets=np.r_[0,np.cumsum(2*counts)];N=offsets[-1];occ=int(np.sum(np.where(rec['x']==24,val['Cr'],val['I'])));fermi=-4.945187453164567;stats=[]
   for k in points:
    H=np.zeros((N,N),complex);S=np.zeros_like(H)
    for key,h,s in zip(keys,Hblocks,blocks):
     i,j=key[3:];a=slice(offsets[i],offsets[i+1]);b=slice(offsets[j],offsets[j+1]);phase=np.exp(2j*np.pi*k@key[:3]);H[a,b]+=phase*h;S[a,b]+=phase*linalg.block_diag(s,s)
    hs=float(abs(H-H.conj().T).max());ss=float(abs(S-S.conj().T).max());assert hs<1e-5 and ss<1e-8,(hs,ss)
    mine=float(linalg.eigvalsh(S,subset_by_index=[0,0],check_finite=False)[0]);assert mine>0
    eigen=linalg.eigvalsh((H+H.conj().T)/2,(S+S.conj().T)/2,check_finite=False);count=int(np.sum(eigen<fermi));vbm=float(eigen[occ-1]);cbm=float(eigen[occ]);stats.append(dict(k_fractional=k.tolist(),S_min_eigenvalue=mine,H_hermiticity_max_abs=hs,S_hermiticity_max_abs=ss,occupied_count=count,expected_valence_electrons=occ,fermi_eV=fermi,vbm_eV=vbm,cbm_eV=cbm,gap_eV=cbm-vbm,fermi_in_gap=vbm<fermi<cbm));result[mat]['k_checks']=stats;save();assert count==occ and vbm<fermi<cbm,'CrI3 occupation/fermi validation failed'
  result[mat]['passed']=True;save()
 result['passed']=True
except Exception as ex:
 result.update(passed=False,error=repr(ex),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 peak[0]=max(peak[0],tree(scratch));done.set();result.update(job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),elapsed_seconds=time.time()-start,node_local_scratch_peak_bytes=peak[0],scratch_path=str(scratch),scratch_removed=True);shutil.rmtree(scratch);save()
if not result['passed']:sys.exit(2)
