import os,sys,json,time,hashlib,zipfile,io,threading,tempfile,shutil,socket,traceback,subprocess
from pathlib import Path
import numpy as np,h5py,psutil
from scipy import linalg
R=Path('/share/lws/projects/xdeeph'); E=Path(__file__).resolve().parents[1]; C=E/'control'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(R/'code'))
from evaluation.physical_consistency import decode_graph_labels
OLD=R/'experiments/cri3-nanotube-bands-paper-20261016-v1'
sys.path.insert(0,str(OLD/'control'))
import geometry as geom
POINTS=np.array([[0,0,0],[.137,.219,.071],[.311,.083,.193],[.417,.271,.127]])
Q14=np.array([0,1,2,4,5,3,7,8,6,11,13,9,12,10]); Q19=np.r_[Q14,[16,18,14,17,15]]
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False));tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
def record(z,i):return {n.split(':',1)[1][:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith(str(i)+':')}
def tree(p):
 total=0
 for d,ds,fs in os.walk(p):
  for n in fs:
   try:total+=Path(d,n).stat().st_size
   except FileNotFoundError:pass
 return total
class Monitor:
 def __init__(self,p):
  self.p=p;self.rss=0;self.disk=0;self.stop=threading.Event();self.t=threading.Thread(target=self.run,daemon=True);self.t.start()
 def sample(self):
  self.disk=max(self.disk,tree(self.p));v=0
  for p in [psutil.Process()]+psutil.Process().children(recursive=True):
   try:v+=p.memory_info().rss
   except psutil.Error:pass
  self.rss=max(self.rss,v)
 def run(self):
  while not self.stop.wait(.2):self.sample()
 def close(self):self.sample();self.stop.set();self.t.join()
def prepare():
 models=json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text())[:4]
 files={geom.GRAPH,R/'code/evaluation/physical_consistency.py',R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json'}
 for m in models:
  files.update(p for p in Path(m['source']).rglob('*') if p.is_file());files.add(Path(m['source']).parent/'dataset_split.json')
 # Protect all files read for methodology, including files inspected before execution.
 for rel in ['install.md','control/validate_overlap.py','control/prepare.py','control/geometry.py','control/gate.py','control/gate_setup.py','control/bands_workflow.py','control/overlap-pilot.sbatch','control/reservation.py']:
  files.add(OLD/rel)
 files.add(R/'experiments/dft-soc-check-20261016-v1/report.md')
 print('SHA256 before:',len(files),'files',flush=True);save(C/'sha256-before.json',{str(p):sha(p) for p in sorted(files)})
 save(C/'models.json',models)
 with zipfile.ZipFile(geom.GRAPH) as z:
  ids=list(map(str,rd(z,'__info__:all_structure_id')));groups={};maxedges=0;features=[]
  for i,sid in enumerate(ids):groups.setdefault(sid.split('_')[0],[]).append(dict(index=i,id=sid))
  assert len(ids)==980 and len(groups)==100
  for g,items in groups.items():
   a=items[0]['index'];base={k:rd(z,f'{a}:{k}') for k in ['x','pos','lattice','edge_key']};maxedges=max(maxedges,len(base['edge_key']))
   for item in items[1:]:
    for k in ['x','pos','lattice']:assert np.array_equal(rd(z,f'{item["index"]}:{k}'),base[k]),(g,item,k,'geometry not identical')
  save(C/'groups.json',groups);save(C/'ids.json',ids)
  estimate=100*maxedges*19*19*8+200*2**20 # S upper bound plus metadata, 1 audit H, tables, figures/log budget
  save(C/'space-estimate.json',dict(maximum_blocks=maxedges,S_upper_bound_bytes=100*maxedges*19*19*8,total_retained_upper_bound_bytes=estimate,threshold_bytes=20*2**30,requires_confirm_over_20gib=estimate>20*2**30,raw_model_H_storage='node-local scratch only'))
  if estimate>20*2**30 and '--confirm-over-20gib' not in sys.argv:raise RuntimeError('requires --confirm-over-20gib')
 print('prepare passed',flush=True)
def assemble(keys,counts,blocks,k,spin=False):
 off=np.r_[0,np.cumsum(counts*(2 if spin else 1))];out=np.zeros((off[-1],off[-1]),complex)
 for key,b in zip(keys,blocks):
  i,j=key[3:];out[off[i]:off[i+1],off[j]:off[j+1]]+=np.exp(2j*np.pi*k@key[:3])*b
 err=float(abs(out-out.conj().T).max());assert err<(1e-5 if spin else 1e-8),('Hermiticity',err)
 return (out+out.conj().T)*.5,err
def run(group):
 start=time.time();dest=E/'tasks'/('overlap-'+group);dest.mkdir(exist_ok=True);scratch=Path(tempfile.mkdtemp(prefix='cri3-exchange-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));mon=Monitor(scratch);result=dict(group=group,passed=False,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname())
 try:
  # Verify node-local filesystem before using scratch.
  fs=json.loads(subprocess.check_output(['findmnt','-J','-T',str(scratch),'-o','SOURCE,FSTYPE']))['filesystems'][0];assert fs['fstype'] in ['ext4','ext3','ext2','xfs','btrfs'],fs
  items=json.loads((C/'groups.json').read_text())[group]
  with zipfile.ZipFile(geom.GRAPH) as z:r=record(z,items[0]['index'])
  keys,raw=geom.overlap(r['x'],r['pos'],r['lattice'].reshape(3,3),scratch/'openmx');mon.sample()
  wanted={tuple(map(int,k)) for k in r['edge_key']};actual=set(raw);result.update(S_blocks=len(raw),H_blocks=len(wanted),missing_blocks=[list(k) for k in sorted(wanted-actual)],extra_blocks=[list(k) for k in sorted(actual-wanted)])
  assert actual==wanted,('S/H block sets mismatch',result)
  counts=np.where(r['x']==24,14,19);keys=r['edge_key'];blocks=[]
  for k in keys:
   i,j=k[3:];q1=Q14 if counts[i]==14 else Q19;q2=Q14 if counts[j]==14 else Q19;blocks.append(raw[tuple(k)][np.ix_(q1,q2)])
  bounds=np.r_[0,np.cumsum([b.size for b in blocks])];np.savez(E/'overlap'/f'{group}.npz',keys=keys,counts=counts,bounds=bounds,entries=np.concatenate([b.ravel() for b in blocks]),pos=r['pos'],lattice=r['lattice'],elements=r['x'])
  shutil.copy2(scratch/'openmx/overlap.dat',dest/'overlap.dat');shutil.copy2(scratch/'openmx/openmx.log',dest/'openmx.log')
  sk=[];mins=[]
  for k in POINTS:
   s,err=assemble(keys,counts,blocks,k);mine=float(linalg.eigvalsh(s,subset_by_index=[0,0],check_finite=False)[0]);mins.append(mine);assert mine>0,('S not positive definite',mine)
   sk.append(linalg.block_diag(*[]) if False else s)
  # Atom-major spin lifting (not a global block_diag(S,S)).
  spinS=[];sblocks=[linalg.block_diag(s,s) for s in blocks]
  for k in POINTS:spinS.append(assemble(keys,counts,sblocks,k,True)[0])
  checks=[]
  with zipfile.ZipFile(geom.GRAPH) as z:
   for item in items:
    rec=record(z,item['index']);ks=rec['edge_key'];assert {tuple(k) for k in ks}==actual,('S/H key set',item)
    ss={tuple(k):b for k,b in zip(keys,blocks)}
    hs=decode_graph_labels(rec['label'],rec['shape_mask'],ks,counts)
    gaps=[]
    for k,s in zip(POINTS,spinS):
     h,err=assemble(ks,counts,hs,k,True);v=linalg.eigvalsh(h,s,subset_by_index=[279,280],check_finite=False,driver='gvx');gap=float(v[1]-v[0]);gaps.append(gap);assert gap>0,('no gap at occupied band',item,k,gap)
    checks.append(dict(structure_id=item['id'],gaps_eV=gaps,minimum_gap_eV=min(gaps)))
    print('CHECK',item['id'],min(gaps),flush=True)
  result.update(passed=True,S_min_eigenvalue=min(mins),S_min_eigenvalues=mins,kpoints=POINTS.tolist(),structures=checks,minimum_gap_eV=min(c['minimum_gap_eV'] for c in checks),S_file_bytes=(E/'overlap'/f'{group}.npz').stat().st_size)
 except Exception as ex:result.update(error=repr(ex),traceback=traceback.format_exc());traceback.print_exc()
 finally:
  mon.close();result.update(elapsed_seconds=time.time()-start,peak_RSS_bytes=mon.rss,peak_scratch_bytes=mon.disk,scratch_removed=True);shutil.rmtree(scratch);save(dest/'receipt.json',result)
 if not result['passed']:raise RuntimeError(result['error'])
if __name__=='__main__':
 if sys.argv[1]=='pilot':
  prepare();run(next(iter(json.loads((C/'groups.json').read_text()))))
 elif sys.argv[1]=='run':run(sys.argv[2])
if __name__=='__main__' and sys.argv[1]=='array':run(json.loads((C/'step1-groups.json').read_text())[int(os.environ['SLURM_ARRAY_TASK_ID'])])
