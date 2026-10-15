import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',MPLBACKEND='Agg')
import sys,json,time,hashlib,shutil,tempfile,subprocess,traceback,zipfile,importlib.util,socket
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/supercell-residual-source-20261015-v1';C=E/'control';OLD=R/'experiments/supercell-size-test-20261015-v1';PY='/share/lws/environments/deeph-xlafix/bin/python'
os.environ['MPLCONFIGDIR']=str(C/'mpl');os.environ['XDG_CACHE_HOME']=str(C/'cache')
spec=importlib.util.spec_from_file_location('prior',OLD/'control/workflow.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
import numpy as np,tomli_w
w.E=E;w.C=C;os.environ['MPLCONFIGDIR']=str(C/'mpl')
save=w.save
start=time.time();scratch=None;peak=0

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for v in iter(lambda:f.read(8*2**20),b''):h.update(v)
 return h.hexdigest()
def protected():
 paths=set()
 for d in [OLD,R/'experiments/batch-dependence-20261010']:
  paths.update(p for p in d.rglob('*') if p.is_file())
 for m in w.MODELS:
  src=Path(m['source']);paths.update(p for p in src.rglob('*') if p.is_file());paths.add(Path(m['split']))
 paths.add(w.GRAPH)
 return {str(p):sha(p) for p in sorted(paths)}
def infer(model,records,meta,tag,capture=True):
 global peak
 d=scratch/tag;d.mkdir();graph=w.write_graph(d/'inputs/graph'/f'{tag}.infer-HSwithM.memory.npz',meta,records)
 cfg=w.config(model,1);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag
 (d/'inputs/.jax_jit_cache').mkdir();(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(capture=str(d/'capture'),capture_enabled=capture,corrected=True))
 env={**os.environ,'TMPDIR':str(scratch),'JAX_COMPILATION_CACHE_DIR':str(scratch/'jax-cache'),'XDG_CACHE_HOME':str(scratch/'cache'),'PYTHONPATH':str(R/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(R/'code')}
 with (C/(tag+'.log')).open('w') as f:
  subprocess.run([PY,'-B',str(C/'runner.py'),str(d/'config.toml'),str(d/'runtime.json'),str(d/'options.json')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 peak=max(peak,sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file()));save(C/(tag+'-receipt.json'),dict(tag=tag,runtime=w.load(d/'runtime.json'),config=cfg,local_bytes=peak))
 return d
try:
 save(E/'completion.json',dict(status='hashing_before',job_id=os.environ['SLURM_JOB_ID']))
 before=protected();save(C/'sha256-before.json',before)
 disk=json.loads(subprocess.check_output(['findmnt','-J','-T','/tmp','-o','SOURCE,FSTYPE']))['filesystems'][0]
 assert disk['fstype'] in ['ext4','xfs','btrfs'] and shutil.disk_usage('/tmp').free>24*2**30,disk
 scratch=Path(tempfile.mkdtemp(prefix='residual-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));save(C/'scratch.json',dict(path=str(scratch),node=socket.gethostname(),filesystem=disk))
 with zipfile.ZipFile(w.GRAPH) as z:
  ids=list(map(str,w.rd(z,'__info__:all_structure_id')));meta=w.metadata(z);base=w.payload(z,ids.index('103'))
 for modelid in ['NiBr2-G160-long','NiBr2-G160-short']:
  m=next(v for v in w.MODELS if v['id']==modelid);w.MODEL=m
  model=scratch/(modelid+'-model');shutil.copytree(m['source'],model)
  text=(model/'train.toml').read_text()
  if 'vr_focus_size' not in text:(model/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
  for dims,cell in [((1,1),'3x3'),((2,1),'6x3')]:
   a,refs,geo=w.tiled(base,dims);a['structure_id']=np.array('103__'+cell)
   d=infer(model,[a],meta,modelid+'-'+cell);np.save(d/'edge-refs.npy',refs);save(d/'geometry.json',geo)
  save(C/(modelid+'-ready.json'),dict(status='captures_ready'))
 save(E/'completion.json',dict(status='layer_captures_ready',job_id=os.environ['SLURM_JOB_ID'],scratch=str(scratch)))
 # Adaptive next stage is supplied by the same analysis session, inside this one allocation.
 while not (C/'nextstage.py').exists():
  if time.time()-start>13000:raise TimeoutError('next stage not supplied')
  time.sleep(5)
 exec(compile((C/'nextstage.py').read_text(),str(C/'nextstage.py'),'exec'),globals())
 status='complete'
except BaseException as ex:
 status='failed';save(C/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc()))
finally:
 save(C/'sha256-after.json',after:=protected());same=before==after if 'before' in globals() else False
 save(E/'completion.json',dict(status=status,job_id=os.environ['SLURM_JOB_ID'],elapsed_seconds=time.time()-start,peak_local_bytes=peak,peak_share_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file()),sha256_unchanged=same,protected_file_count=len(after),scratch=str(scratch),cpu_only=True))
 if scratch and scratch.exists() and status=='complete' and same:shutil.rmtree(scratch)
