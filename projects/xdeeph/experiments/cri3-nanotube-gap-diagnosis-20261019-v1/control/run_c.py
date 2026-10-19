from common import *
import os,sys,time,shutil,subprocess,concurrent.futures,socket,traceback
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(O/'control'))
import bands_workflow as bw,gate,geometry as geom

def usage():return sum(p.stat().st_size for p in E.rglob('*') if p.is_file() and not p.is_symlink() and 'gates' not in p.relative_to(E).parts)
def checkshare():
 n=usage();assert n<10*2**30,('share cap',n);return n
if len(sys.argv)>1 and sys.argv[1]=='solve':
 bw.solve(Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
 sys.exit(0)
plan=json.loads((C/'C-plan.json').read_text());assert (E/'intermediate-conclusion.md').exists();assert not json.loads((C/'stage0-status.json').read_text())['paper_coordinates_found']
start=time.time();frozen=sha(C/'predeclared.md');free=shutil.disk_usage('/tmp').free;assert free>4*2**30,('need node local scratch',free)
save(C/'C-runtime-start.json',dict(job=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),free_tmp_bytes=free,share_bytes=checkshare(),predeclared_sha256=frozen,cpus=32,solver_parallelism=4,threads_each_solver=8))
import importlib.util
clip_spec=importlib.util.spec_from_file_location('diagnosis_moment_clip',R/'code/common/moment_clip.py')
clip_module=importlib.util.module_from_spec(clip_spec);sys.modules[clip_spec.name]=clip_module;clip_spec.loader.exec_module(clip_module)
prepare_moments=clip_module.prepare_moments
original_record=geom.record;active=None
# Only input preparation is intercepted; all scientific workflow functions remain the old functions.
def clipped_record(*a,**kw):
 rec=original_record(*a,**kw);mom,changes=prepare_moments(rec['magmom'],rec['x'],'CrI3',active/'moment-clip',split=Path(gate.models[2]['source']).parent/'dataset_split.json');rec['magmom']=mom;assert not changes,changes;return rec
geom.record=clipped_record
original_write_graph=geom.write_graph
def persist_input_graph(path,meta,records,ids):
 original_write_graph(path,meta,records,ids)
 saved=active/'input-graphs'/Path(path).name
 original_write_graph(saved,meta,records,ids)
 save(active/'input-graphs/sha256.json',{saved.name:sha(saved)})
 checkshare()
geom.write_graph=persist_input_graph
# Old gate.C intentionally stays old: infer_runner, reservation, calibrations and resources are reused.
status=[]
def runsolve(packed,k,dest):
 env={**os.environ,'OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'}
 log=dest/f'k-{k:03}.log'
 with log.open('w') as f:subprocess.run([sys.executable,'-B',str(C/'run_c.py'),'solve',str(packed),str(k),str(dest)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 return json.loads((dest/f'k-{k:03}-receipt.json').read_text())
try:
 for vi,name in enumerate(plan['variants']):
  assert sha(C/'predeclared.md')==frozen;active=E/'variants'/name;bw.E=active;gate.E=active;geom.E=active
  # Old C remains untouched and old outputs are only read, never used as destinations.
  bw.controller(2,'radial',pilot=vi==0)
  receipt=active/'inference'/plan['model']/'radial/receipt.json';r=json.loads(receipt.read_text());packed=Path(r['raw_node_local']);scratch=Path(r['scratch']);dest=active/'kpoints'/plan['model']/'radial';dest.mkdir(parents=True,exist_ok=True)
  if vi==0:
   runsolve(packed,59,dest);pilot=[json.loads((dest/f'k-{k:03}-receipt.json').read_text()) for k in [0,59]]
   assert all(a['S_positive_definite'] and a['H_hermiticity_max_abs']<1e-6 and a['S_hermiticity_max_abs']<1e-7 for a in pilot)
   n=checkshare();save(C/'pilot.json',dict(passed=True,variant=name,k_indices=[0,59],receipts=pilot,inference_receipt=r,share_bytes=n,raw_sample_bytes=sum(p.stat().st_size for p in (active/'audit').glob('*')),elapsed_seconds=time.time()-start,expansion='after successful two-point pilot; 4 solvers x8 threads, 64GiB allocation; total max10 k'))
   print('PILOT PASSED',flush=True)
  todo=[k for k in plan['k_indices'] if not (dest/f'k-{k:03}.npy').exists()]
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   for solved in pool.map(lambda k:runsolve(packed,k,dest),todo):
    checkshare();print('SOLVED',name,solved['kindex'],flush=True)
  missing=[k for k in plan['k_indices'] if not (dest/f'k-{k:03}.npy').exists()];assert not missing
  # Only this task's completed temporary H/S and copied runtime/cache are removed.
  assert scratch.parent==Path('/tmp') and scratch.name.startswith('cri3-nanotube-gate-'+os.environ['SLURM_JOB_ID']+'-')
  deleted=[dict(path=str(p),bytes=p.stat().st_size) for p in scratch.rglob('*') if p.is_file()];save(active/'cleanup-manifest.json',dict(files=deleted,reason='all selected eigenvalue outputs saved; only current task generated files',retain_audit=vi==0))
  shutil.rmtree(scratch);save(active/'cleanup.json',dict(removed=True,bytes=sum(p['bytes'] for p in deleted),retained_audit=vi==0))
  status.append(dict(variant=name,complete=True,k_indices=plan['k_indices'],share_bytes=checkshare()));save(C/'C-status.json',dict(complete=False,variants=status,elapsed_seconds=time.time()-start))
 save(C/'C-status.json',dict(complete=True,variants=status,elapsed_seconds=time.time()-start,predeclared_unchanged=sha(C/'predeclared.md')==frozen))
except Exception as ex:
 save(C/'C-status.json',dict(complete=False,variants=status,error=repr(ex),traceback=traceback.format_exc(),elapsed_seconds=time.time()-start));raise
