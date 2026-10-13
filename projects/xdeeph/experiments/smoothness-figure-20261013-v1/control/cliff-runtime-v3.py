import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
import sys,json,importlib.util,tempfile,fcntl,time,shutil,socket,threading,zipfile,tomllib
from pathlib import Path
import numpy as np
C=Path(__file__).resolve().parent;E=C.parent;R=E.parents[1]
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
 with Path(p).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2)
spec=importlib.util.spec_from_file_location('workflow',C/'workflow.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
mat=sys.argv[1];d=load(C/'scan-definition.json')[mat];mods=load(C/'models.json');mid=load(C/'matched-models.json')[mat]['short'][0];m=next(m for m in mods if m['id']==mid)
grid=np.array(d['magnitude_grid_muB']);indexes=[59,61,20,100,0,120];pts=[('magnitude',i,float(grid[i])) for i in indexes]+[('magnitude',121,d['base_magmom'][d['target_atom_0based']][1]),('direct',0,0)]
# Existing pilot actual disk peak; scale to 8 states, retain conservative 4GiB overhead, then +50%.
peak=int(np.ceil(max(4*2**30,load(C/'space-estimate.json')['pilot_measured_peak_bytes']*len(pts)/6)*1.5))
reg=Path('/tmp/xdeeph-smoothness-20261013-v1');reg.mkdir(exist_ok=True);reservation=reg/(os.environ['SLURM_JOB_ID']+'-v3.json')
while True:
 with (reg/'lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);reserved=0
  for p in reg.glob('*.json'):
   r=load(p)
   try:
    if r['pid']!=-1:os.kill(r['pid'],0)
    reserved+=r['bytes']
   except ProcessLookupError:pass
  fs=w.st.fs('/tmp');assert fs['source']!=w.st.fs('/share')['source'] and fs['fstype'] in ['ext4','xfs','btrfs','ext3','ext2']
  if fs['free_bytes']-reserved>=peak+2*2**30:
   save(reservation,dict(pid=os.getpid(),bytes=peak,job=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),measured_reference_bytes=load(C/'space-estimate.json')['pilot_measured_peak_bytes'],margin=1.5));break
 print('WAIT_LOCAL_SPACE',flush=True);time.sleep(90)
scratch=Path(tempfile.mkdtemp(prefix='magnitude-cliff-v3-',dir='/tmp'));t=w.st.Task.__new__(w.st.Task);t.scratch=scratch;t.hashes={};t.receipt={};t.dest=C
measure={'peak_bytes':0};stop=threading.Event()
def monitor():
 while not stop.is_set():
  size=0
  for p in scratch.rglob('*'):
   try:
    if p.is_file() and not p.is_symlink():size+=p.stat().st_size
   except FileNotFoundError:pass
  measure['peak_bytes']=max(measure['peak_bytes'],size);stop.wait(.5)
th=threading.Thread(target=monitor,daemon=True);th.start()
g,rr=w.graph_build(mat,pts,scratch);model=t.model(m['source'],m['epoch'],ensure_vr_focus=True)
cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=m['diffusion_iterations']);cfg['system']['random_seed']=m['seed'];cfg['data']['graph']['graph_type']='HwithM' if mat=='CrI3' else 'HSwithM'
pred=t.infer(cfg,g)
import h5py
blocks=[]
for r in rr:
 with h5py.File(pred[r['state_id']]) as h:
  pairs=h['atom_pairs'][:];sel=np.flatnonzero((pairs[:,:3]==0).all(1)&(pairs[:,3]==d['target_atom_0based'])&(pairs[:,4]==d['target_atom_0based']));assert len(sel)==1
  edge=int(sel[0]);a,b=h['chunk_boundaries'][edge:edge+2];blocks.append(h['entries'][int(a):int(b)].reshape(tuple(h['chunk_shapes'][edge])))
error=float(np.max(np.abs(blocks[-2]-blocks[-1])));assert error<=1e-10
checks=[]
with zipfile.ZipFile(g) as z,zipfile.ZipFile(d['source_graph']) as source:
 for j,r in enumerate(rr):
  fields={}
  for field in w.graph_fields(cfg['data']['graph']['graph_type']):
   if field=='structure_id':continue
   a=w.npy(z,f'{j}:{field}.npy');b=w.npy(source,f'{d["source_graph_index"]}:{field}.npy')
   if field=='magmom':
    expected=b.astype(np.float64);expected[d['target_atom_0based'],1]=r['value'] if r['kind']=='magnitude' else expected[d['target_atom_0based'],1];ok=np.array_equal(a,expected)
   else:ok=np.array_equal(a,b)
   assert ok;fields[field]=ok
  checks.append(dict(record=r,fields=fields))
np.savez_compressed(C/f'{mat}-cliff-reinfer-v3.npz',onsite=np.stack(blocks),records_json=np.array(json.dumps(rr)))
# Keep rebuilt inputs as evidence. All persistent filenames added by this task use v3.
shutil.copyfile(g,C/f'{mat}-cliff-input-v3.npz')
w.st.verify(t.hashes);stop.set();th.join();t.receipt.update(done=True,model=m['id'],input_checks=checks,original_magnitude_vs_direct_max_abs_eV=error,measured_local_peak_bytes=measure['peak_bytes'],reservation_bytes=peak,scratch_retained=str(scratch),source_hashes=t.hashes)
save(C/f'{mat}-cliff-reinfer-v3.json',t.receipt)
# Retained local evidence remains registered so no later task overcommits this disk.
reservation.write_text(json.dumps(dict(pid=-1,bytes=measure['peak_bytes'],node=socket.gethostname(),retained_scratch=str(scratch))))
print(mat,'DONE',error,measure,flush=True)
