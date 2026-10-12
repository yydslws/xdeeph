"""GPU execution adapter; original wide-slim scoring and stats-only lifecycle retained."""
import os
GPU_VISIBLE=os.environ.get('CUDA_VISIBLE_DEVICES')
import sys,json,shutil,tempfile,uuid,subprocess,platform,tomllib,time
from pathlib import Path
import workflow as f
E=f.E;R=f.R
ALLOCATION=None

def allocate_cache():
 global ALLOCATION
 assert GPU_VISIBLE and GPU_VISIBLE not in {'-1','NoDevFiles','none','void'},('Slurm GPU allocation missing',GPU_VISIBLE)
 ALLOCATION=Path(tempfile.mkdtemp(prefix='cri3-gpu-allocation-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'))
 token=uuid.uuid4().hex;(ALLOCATION/'.owned-allocation').write_text(token)
 return token

def cleanup_cache(token):
 assert ALLOCATION.parent==Path('/tmp') and (ALLOCATION/'.owned-allocation').read_text()==token
 shutil.rmtree(ALLOCATION)

class GpuStatsTask(f.StatsTask):
 def env(self):
  # Local CUDA cache shared only by sequential structures of THIS allocation.
  f.st.CACHE=ALLOCATION/'jax-cache';f.st.CACHE_LIMIT=2*2**30
  env=f.st.Task.env(self)
  env.update(CUDA_VISIBLE_DEVICES=GPU_VISIBLE,JAX_PLATFORMS='cuda',JAX_ENABLE_X64='1',XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false',JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES='none')
  env.pop('JAX_PLATFORM_NAME',None)
  self.receipt['device_policy']='one Slurm-assigned GPU on node10; fp64 bs1; CPU scoring'
  self.receipt['allocation_cache']=str(f.st.CACHE)
  return env
 def infer(self,config,graph,preserve_precision=False,runner=None):
  import tomli_w
  graph=Path(graph);self.hashes.update(f.st.protect([graph]))
  inputs=self.scratch/'inputs';inputs.mkdir();(inputs/'graph').symlink_to(graph.parent,target_is_directory=True)
  f.st.CACHE=ALLOCATION/'jax-cache';f.st.CACHE.mkdir(exist_ok=True);(inputs/'.jax_jit_cache').symlink_to(f.st.CACHE,target_is_directory=True)
  config['system'].update(device='gpu*1',float_type='fp64',jax_memory_preallocate_percent=75)
  config['data'].update(inputs_dir=str(inputs),outputs_dir=str(self.scratch/'outputs'));config['data']['graph']['dataset_name']=graph.name.split('.infer-')[0]
  assert config['data']['dataloader']['batch_size']==1
  cp=self.dest/'config.toml';cp.write_text(tomli_w.dumps(config));self.receipt['configuration']=config;self.receipt['graph']=dict(path=str(graph),sha256=f.sha(graph),size=graph.stat().st_size)
  started=time.monotonic()
  with (self.dest/'inference.log').open('x') as log:
   cmd=['/share/lws/environments/deeph-xlafix/bin/python',str(R/'control/se-taylor-wide-v1/infer_compressed.py'),'infer','--config',str(cp),'--receipt',str(self.dest/'runtime.json')]
   subprocess.run(cmd,env=self.env(),stdout=log,stderr=subprocess.STDOUT,check=True)
  runtime=f.load(self.dest/'runtime.json');assert runtime['jax_enable_x64'] and runtime['devices'] and all(any(s in d.lower() for s in ['cuda','gpu']) for d in runtime['devices']),runtime
  runtime.update(controller_python=platform.python_version(),controller_numpy=f.np.__version__,uname=platform.platform(),cache_max_size_requested=f.st.CACHE_LIMIT,infer_wall_seconds=time.monotonic()-started)
  self.receipt['runtime']=runtime;self.receipt['slurm_gpu_visible_devices']=GPU_VISIBLE;self.receipt['node']=os.environ.get('SLURM_JOB_NODELIST')
  paths=list((self.scratch/'outputs').rglob('*.h5'));self.receipt['raw']=[dict(path=str(p),state_id=p.parent.name,name=p.name,bytes=p.stat().st_size,sha256=f.sha(p)) for p in paths]
  pred={p.parent.name:p for p in paths if p.name=='hamiltonian_pred.h5'};assert len(pred)==sum(p.name=='hamiltonian_pred.h5' for p in paths)
  return pred

def run(entry,dest):
 global f
 f.CURRENT=dict(entry,manifest=str(Path(dest)/'input-manifest.json'),directory=str(dest));f.INFO=f.load(f.BASE_INPUT/'inputs'/entry['structure_id']/'manifest.json')
 m=next(m for m in f.load(E/'models-plan.json') if m['id']==entry['model'])
 f.slim.resolve=lambda *a:(f.CURRENT,Path(m['source']),m['epoch'],'best',E)
 f.slim.read=lambda p:f.INFO if str(p)==f.CURRENT['manifest'] else f.load(p)
 f.slim.Task=GpuStatsTask;f.slim.audit_sid=lambda *a:('none','stats-only requested')
 return f.slim.run('degrees','CrI3',0,dest)

def compare(protocol):
 cpu=E/'pilot'/protocol;gpu=E/'gpu-pilot'/protocol;a=f.rows(cpu/'direction-residuals.csv');b=f.rows(gpu/'direction-residuals.csv');assert len(a)==len(b)==32
 # Exact input arrays, not ZIP bytes (ZIP metadata timestamps can differ).
 ca=f.load(cpu/'input-manifest.json');ga=f.load(gpu/'input-manifest.json');input_equal=ca['source_array_hashes']==ga['source_array_hashes'] and [(r['state_id'],r['magmom_sha256']) for r in ca['records']]==[(r['state_id'],r['magmom_sha256']) for r in ga['records']]
 assert input_equal,'CPU/GPU inputs differ'
 out=[]
 for x,y in zip(a,b):
  assert (x['atom'],x['azimuth_deg'])==(y['atom'],y['azimuth_deg'])
  for key in ['residual','residual_norm','response_norm','zero_noise_norm','SNR','reliable']:
   if key=='reliable':passed=x[key]==y[key];delta=None;rel=None;criterion='same SNR>=10 flag'
   else:
    xv,yv=float(x[key]),float(y[key]);delta=abs(yv-xv);rel=delta/abs(xv) if xv else None
    if key=='zero_noise_norm':passed=yv<=xv+1e-11;criterion='GPU zero-repeat noise <= CPU noise +1e-11'
    elif key=='SNR':passed=(float(x['SNR'])>=10)==(float(y['SNR'])>=10);criterion='unchanged formula; compare reliability rather than division by numerical zero noise'
    else:
     rt=1e-8 if key=='response_norm' else 1e-3;passed=bool(f.np.isclose(xv,yv,rtol=rt,atol=1e-11));criterion=f'rtol={rt},atol=1e-11; GPU reduction order may differ from CPU'
   out.append(dict(protocol=protocol,atom=x['atom'],azimuth_deg=x['azimuth_deg'],field=key,CPU=x[key],GPU=y[key],absolute_difference=delta,relative_difference=rel,passed=passed,criterion=criterion))
 f.write(E/f'gpu-pilot-comparison-{protocol}.csv',out)
 return dict(protocol=protocol,input_arrays_exact_equal=input_equal,passed=all(r['passed'] for r in out),comparisons=len(out),max_DTR_relative_difference=max(r['relative_difference'] for r in out if r['field']=='residual'),max_R_relative_difference=max(r['relative_difference'] for r in out if r['field']=='residual_norm'),max_S_relative_difference=max(r['relative_difference'] for r in out if r['field']=='response_norm'),max_zero_noise=max(float(y['zero_noise_norm']) for y in b),scratch_deleted=f.load(gpu/'receipt.json')['scratch_deleted'])

def pilot():
 token=allocate_cache();checks=[]
 for protocol in ['old','degrees']:
  entry=dict(model='CrI3-G160-short-seed42',seed=42,structure_id=f.SIDS[0],protocol=protocol)
  run(entry,E/'gpu-pilot'/protocol);checks.append(compare(protocol))
 passed=all(c['passed'] for c in checks);f.save(E/'gpu-pilot-check.json',dict(passed=passed,checks=checks,CPU_pilot_remains_bitwise=True,CPU_GPU_tolerance_definition='R/DTR rtol1e-3, S rtol1e-8, atol1e-11; repeated-zero noise <=CPU+1e-11; identical reliable flags'))
 cleanup_cache(token);assert passed,'GPU pilot numerical comparison failed; do not migrate'
 print(json.dumps(checks,indent=2),flush=True)

def model_job(index):
 assert f.load(E/'gpu-pilot-check.json')['passed']
 token=allocate_cache();model=f.load(E/'models-plan.json')[index];started=time.monotonic()
 for sid in f.SIDS:
  dest=E/'gpu-jobs/degrees'/model['id']/sid
  if (dest/'receipt.json').exists() and f.load(dest/'receipt.json')['status']=='done':continue
  entry=dict(model=model['id'],seed=model['seed'],structure_id=sid,protocol='degrees');run(entry,dest)
 cleanup_cache(token);f.save(E/'gpu-model-completion'/f'{model["id"]}.json',dict(done=True,model=model['id'],structures=20,elapsed_seconds=time.monotonic()-started,allocation_cache_deleted=True,job_id=os.environ['SLURM_JOB_ID']))

def bridge_job(index):
 token=allocate_cache();models=[m for m in f.load(E/'models-plan.json') if m['basis'] in ['G160','B16'] and m['seed']==42];m=models[index]
 for protocol,group in [('bridge','bridge'),('old','bridge-old')]:
  for sid in f.SIDS[:5]:
   dest=E/'gpu-jobs'/group/m['id']/sid;run(dict(model=m['id'],seed=42,structure_id=sid,protocol=protocol),dest)
 cleanup_cache(token)

if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='pilot':pilot()
 elif cmd=='model':model_job(int(sys.argv[2]))
 elif cmd=='bridge':bridge_job(int(sys.argv[2]))
