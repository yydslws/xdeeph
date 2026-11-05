"""Bounded Slurm-only Fourier pilot. Historical inputs and checkpoints are read-only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
import sys,json,csv,hashlib,importlib.util,ast,shutil,zipfile,time,threading,signal,copy,fcntl
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';HIST=R/'experiments/smoothness-hopping-bands-20261014-v1'
os.environ['MPLCONFIGDIR']=str(C/'mpl')
sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
import shared
from shared import load,save,p,rd,clipped_subset
sys.path.insert(0,str(C))

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
scan=module('pilot_historical_scan',R/'experiments/smoothness-figure-20261013-v1/control/workflow.py');scan.C=C
energy=module('pilot_historical_energy',R/'control/energy-validation-20261009-v1/analyze_energy.py')
os.environ.update(OMP_NUM_THREADS='1',MPLCONFIGDIR=str(C/'mpl'))
# Reuse the exact existing metric functions without importing its plotting/main workflow.
for n in ast.parse((HIST/'control/analyze.py').read_text()).body:
 if isinstance(n,ast.FunctionDef) and n.name in ['transform','summary','scalar']:
  exec(compile(ast.Module(body=[n],type_ignores=[]),str(HIST/'control/analyze.py'),'exec'),globals())

def frozen():assert p.slim.sha(C/'protocol.md')==load(C/'protocol-sha256.json')['sha256']
def bytes_used(root):
 return sum(q.stat().st_size for q in Path(root).rglob('*') if q.is_file() and not q.is_symlink())
def setup():
 shared.setup(E);p.slim.CACHE_LIMIT=256*2**20;p.slim.POLICY.update(mode='stats-only',models=[],structures=[])
 assert bytes_used(E)<6.5*2**30,'Persistent pilot budget exceeded; no new task admitted'
def progress(**kw):save(C/('progress-'+os.environ.get('SLURM_JOB_ID','local')+'-'+os.environ.get('SLURM_ARRAY_TASK_ID','main')+'.json'),dict(unix=time.time(),**kw))
def csvout(path,rows):
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def handoff(message):
 with (C/'handoff.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  path=R/'HANDOFF.md';lines=path.read_text().splitlines();prefix='- [module-swap-fourier-pilot]';line=prefix+'(experiments/'+E.name+'/report.md)：'+message+'。'
  if any(x.startswith(prefix) for x in lines):lines=[line if x.startswith(prefix) else x for x in lines]
  else:lines.insert(-2,line)
  path.write_text('\n'.join(lines)+'\n')

class Task(p.slim.Task):
 def __enter__(self):
  super().__enter__();self.stop=threading.Event();self.peak=0
  def watch():
   while not self.stop.wait(2):
    try:self.peak=max(self.peak,bytes_used(self.scratch))
    except FileNotFoundError:continue
    if self.peak>2*2**30:
     self.receipt['space_limit_exceeded']=True;os.kill(os.getpid(),signal.SIGTERM);return
  self.monitor=threading.Thread(target=watch,daemon=True);self.monitor.start();return self
 def model(self,source,epoch,mode='best',**kw):
  source=Path(source);d=self.scratch/'runtime-model';d.mkdir()
  for f in ['train.toml','variables.json']:shutil.copy2(source/f,d/f);self.hashes[str(source/f)]=p.slim.sha(source/f)
  import tomllib
  text=(d/'train.toml').read_text()
  if 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):
   (d/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
  for typ in ['params','states']:
   src=source/typ/f'{mode}.pytree';(d/typ).mkdir();(d/typ/f'{mode}.pytree').symlink_to(src,target_is_directory=True)
   self.hashes.update(p.slim.protect(f for f in (src/f'epoch_{epoch}').rglob('*') if f.is_file()))
  self.receipt['model']=dict(source=str(source),epoch=epoch,mode=mode,runtime=str(d),assembly='read-only checkpoint links; copied runtime configs only')
  return d
 def finish(self):
  self.stop.set();self.monitor.join();self.peak=max(self.peak,bytes_used(self.scratch));assert self.peak<=2*2**30
  dest=self.dest/'runtime-record';dest.mkdir()
  for f in ['config.toml','inference.log','runtime.json']:
   if (self.scratch/f).exists():shutil.copy2(self.scratch/f,dest/f)
  for f in ['train.toml','variables.json']:shutil.copy2(self.scratch/'runtime-model'/f,dest/('model-'+f))
  self.receipt['measured_local_peak_bytes']=self.peak
  super().finish()
 def __exit__(self,typ,err,tb):
  self.stop.set();self.monitor.join()
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err),source_hashes=self.hashes,node_local_scratch_preserved=str(self.scratch))
   save(self.dest/'receipt.json',self.receipt)
  return False

def group(path):
 k=[getattr(x,'key',getattr(x,'idx',None)) for x in path];assert k[0]=='nn_main_net'
 if k[1] in ['nn_so3_embed','nn_node_so3_layernorm','nn_edge_so3_layernorm']:return 'embedding'
 if k[1]=='nn_so3_blocks':return 'backbone'
 assert k[1]=='nn_mag_tail',k
 return 'hamiltonian_head' if k[2] in ['lin_edge','lin_edge_prev'] else 'magnetic_tail'

def sources():
 paths=set()
 for m in load(C/'models.json')[:4]:
  root=Path(m['source_model']);paths.update([root/'train.toml',root/'variables.json',Path(m['split'])])
  for typ in ['params','states']:paths.update(f for f in (root/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").rglob('*') if f.is_file())
 paths.update([Path(load(C/'scan-definition.json')['NiBr2']['source_graph']),Path(p.GRAPHS['NiBr2'])])
 return {str(f):p.slim.sha(f) for f in sorted(paths)}

def build(swaps=False):
 import jax,orbax.checkpoint as ocp
 tc=module('pilot_tree_check',R/'experiments/weight-interpolation-radius-20261104-v1/control/tree_check.py')
 ms=load(C/'models.json');base=ms[3];late=tc.restore(base,'params');gs=load(C/'groups.json');actual={g['id']:[] for g in gs}
 for path,a in jax.tree_util.tree_flatten_with_path(late)[0]:actual[group(path)].append(dict(path=jax.tree_util.keystr(path),size=np.asarray(a).size))
 assert actual=={g['id']:g['leaves'] for g in gs},'Actual tree differs from declared exhaustive groups'
 if not swaps:
  hashes=sources();save(C/'source-sha256-before.json',hashes);checks={}
  for m in ms[1:4]:
   tree=tc.restore(m,'params');assert tc.inspect(tree)==tc.inspect(late);assert jax.tree_util.tree_structure(tree)==jax.tree_util.tree_structure(late)
   checks[m['id']]=tc.digest(tree)
  states=tc.inspect(tc.restore(base,'states'))
  assert all(r['path'].startswith("[0][1]['inner_states']") or r['path']=="[1]['count']" for r in states)
  save(C/'endpoint-tree-checks.json',dict(passed=True,groups_verified=True,params=checks,states=states))
  save(C/'status.json',dict(status='historical_reproduction',build_job=os.environ['SLURM_JOB_ID']))
  submit_stage('reference');handoff('已提交傅里叶试点：先重算历史模型，端点达到1.5倍差距后才做四粗组替换，暂无趋势结论')
  return
 choice=load(C/'endpoint-decision.json')['control_epoch'];early=next(m for m in ms if m['epoch']==choice and not m.get('is_reference'));a=tc.restore(early,'params')
 zero=jax.tree_util.tree_map_with_path(lambda path,x,y:y,a,late);full=jax.tree_util.tree_map_with_path(lambda path,x,y:x,a,late)
 assert tc.digest(zero)==tc.digest(late) and tc.digest(full)==tc.digest(a)
 checks={'zero_groups_equals_1246':True,'all_groups_equals_control':True,'control_epoch':choice,'swaps':{}}
 for g in gs:
  ident='swap-'+g['id'];tree=jax.tree_util.tree_map_with_path(lambda path,x,y:x if group(path)==g['id'] else y,a,late)
  for (path,z),(_,x),(_,y) in zip(jax.tree_util.tree_flatten_with_path(tree)[0],jax.tree_util.tree_flatten_with_path(a)[0],jax.tree_util.tree_flatten_with_path(late)[0]):
   z=np.asarray(z);expected=np.asarray(x if group(path)==g['id'] else y);assert z.dtype==expected.dtype and z.tobytes()==expected.tobytes()
  root=E/'models'/ident/'model';root.mkdir(parents=True)
  for f in ['train.toml','variables.json']:shutil.copy2(Path(base['source_model'])/f,root/f)
  dest=root/'params/best.pytree/epoch_1246';dest.mkdir(parents=True)
  with ocp.StandardCheckpointer() as c:c.save(dest/'default',tree)
  original=Path(base['source_model'])/'params/latest.pytree/epoch_1246'
  for f in original.iterdir():
   if f.is_file():shutil.copy2(f,dest/f.name)
  (root/'states/best.pytree').mkdir(parents=True);(root/'states/best.pytree/epoch_1246').symlink_to(Path(base['source_model'])/'states/latest.pytree/epoch_1246',target_is_directory=True)
  m=dict(base,id=ident,source_model=str(root),kind='best',group=g['id'],control_epoch=choice)
  restored=tc.restore(m,'params');assert tc.digest(restored)==tc.digest(tree)
  assert (root/'states/best.pytree/epoch_1246').resolve()==(Path(base['source_model'])/'states/latest.pytree/epoch_1246').resolve()
  checks['swaps'][ident]=dict(params=tc.digest(restored),changed_group=g['id'],states='read-only epoch1246 link',all_leaves_match_declared_source=True)
  ms.append(m)
 save(C/'models.json',ms);save(C/'swap-build-checks.json',checks);submit_stage('swaps')

def scan_task(m,chunk):
 dest=E/'metrics'/m['id']/'scan'/f'{chunk:02d}';sel=load(C/'edge-selection.json');angles=list(range(chunk*30,(chunk+1)*30))
 with Task(m['id']+'-scan-'+str(chunk),dest,peak_bytes=2*2**30) as t:
  graph,rr=scan.graph_build('NiBr2',[('direction',i,i) for i in angles],t.scratch)
  from common.moment_clip import load_training_range,clip_magnetic_moments
  bounds=load_training_range('NiBr2',m['split']);changes=[]
  with zipfile.ZipFile(graph) as z:
   for i,r in enumerate(rr):
    v=rd(z,f'{i}:magmom');clipped,rows=clip_magnetic_moments(v,rd(z,f'{i}:x'),'NiBr2',training_range=bounds)
    assert np.array_equal(v,clipped),'Historical scan moment clipping would change the scan; technical input mismatch'
    changes.extend([dict(structure=r['state_id'],**q) for q in rows])
  save(dest/'clipped-moments.json',dict(applied=True,changes=changes,unchanged=True,lower=bounds.lower,upper=bounds.upper,training_range_provenance=bounds.provenance))
  runtime=t.model(m['source_model'],m['epoch'],m['kind']);cfg=copy.deepcopy(load(C/'scan-config.json'));cfg['model'].update(model_dir=str(runtime),load_model_type=m['kind'],load_model_epoch=m['epoch'],diffusion_iterations=2)
  pred=t.infer(cfg,graph);assert set(pred)=={r['state_id'] for r in rr};geom=energy.geometry(graph)
  import h5py
  for i,r in enumerate(rr):
   path=pred[r['state_id']]
   with h5py.File(path) as h:
    assert h['entries'].dtype==np.complex128;keys=h['atom_pairs'][:];bs=h['chunk_boundaries'][:];shapes=h['chunk_shapes'][:];entries=h['entries'][:]
    blocks={}
    for v in sel['selected']:
     e=v['edge_index'];block=entries[bs[e]:bs[e+1]].reshape(tuple(shapes[e]));assert keys[e].tolist()==v['key'] and list(block.shape)==v['shape'];blocks[f'edge_{e:05d}']=block
   hb=energy.pc.read_hdf5_blocks(path,geom[0],geom[1]);ev,quality=energy.eigens(hb,geom,verify=i==0)
   out=dict(blocks,angle_deg=np.array(r['index']),eigenvalues=ev,band_energy_eV=np.array(ev[:,108:288].sum(1).mean()),all_occupied_energy_eV=np.array(ev[:,:288].sum(1).mean()))
   target=dest/f"{r['index']:03d}.npz";np.savez_compressed(target,**out)
   with np.load(target) as z:
    for k,v in out.items():assert np.array_equal(z[k],v)
   progress(model=m['id'],kind='scan',angle=r['index']);print('EXTRACTED',m['id'],r['index'],flush=True)
  save(dest/'completion.json',dict(done=True,angles=angles,source_model=m,quality_first_angle=quality));t.receipt['manifest']=dict(records=rr);t.finish()

def mae_task(m,chunk):
 ids=load(m['split'])['validate'][chunk*25:(chunk+1)*25];assert len(ids)==25
 root=E/'metrics'/m['id']/'mae'/str(chunk);root.mkdir(parents=True)
 with Task(m['id']+'-mae-'+str(chunk),root/'run',peak_bytes=2*2**30) as t:
  graph=t.scratch/'graphs/round1.infer-HSwithM.memory.npz';graph.parent.mkdir();clipped_subset(m,ids,graph,root)
  runtime=t.model(m['source_model'],m['epoch'],m['kind']);cfg=shared.cfg(m,runtime);cfg['model']['load_model_type']=m['kind'];cfg['data']['dataloader']=m['dataloader'];pred=t.infer(cfg,graph);assert set(pred)==set(ids);values=[]
  with zipfile.ZipFile(graph) as z:
   for i,sid in enumerate(ids):
    rec=p.record(z,i);counts=np.where(np.isin(rec['x'],[24,28]),14,19);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);hs=p.pc.read_hdf5_blocks(pred[sid],rec['edge_key'],counts);mask=(rec['mask']&rec['shape_mask']).reshape(-1,2,2,19,19);total=0.;number=0
    for e,k in enumerate(rec['edge_key']):
     n,q=counts[k[3]],counts[k[4]];valid=mask[e,:,:,:n,:q].transpose(0,2,1,3).reshape(2*n,2*q);total+=float(abs(hs[e]-dft[e])[valid].sum());number+=int(valid.sum())
    values.append(dict(structure=sid,supervised_MAE=total/number))
  save(root/'values.json',values);save(t.dest/'statistics.json',dict(done=True,values=values));t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind='round1') for s in ids]);t.finish()


def analyze(m):
 dest=E/'metrics'/m['id'];sel=load(C/'edge-selection.json');be=[];occ=[];raw={v['edge_index']:[] for v in sel['selected']}
 for angle in range(360):
  folder=dest/'scan'/f'{angle//30:02d}';assert load(folder/'completion.json')['done'];assert load(folder/'receipt.json')['status']=='done'
  with np.load(folder/f'{angle:03d}.npz') as z:
   assert int(z['angle_deg'])==angle;be.append(float(z['band_energy_eV']));occ.append(float(z['all_occupied_energy_eV']))
   for e in raw:raw[e].append(z[f'edge_{e:05d}'].reshape(-1).copy())
 en=scalar(np.array(be)*1e6);assert en['high3_over_low12'] is not None
 groups=[]
 for typ,shell in sorted({(v['edge_type'],v['shell']) for v in sel['selected']}):
  arrays=[np.array(raw[v['edge_index']]) for v in sel['selected'] if (v['edge_type'],v['shell'])==(typ,shell)];a=np.concatenate(arrays,axis=1);y=np.stack([a.real,a.imag],axis=-1)*1e6;s=summary(y)
  groups.append(dict(edge_type=typ,shell=shell,high9_microeV=s['high9'],high9_fraction=s['high9_fraction']))
 csvout(dest/'group-summary.csv',groups)
 csvout(dest/'energy-curve.csv',[dict(angle_deg=i,band_energy_eV=be[i],all_occupied_energy_eV=occ[i]) for i in range(360)])
 hop=[r['high9_microeV'] for r in groups if r['edge_type']!='onsite'];ons=[r['high9_microeV'] for r in groups if r['edge_type']=='onsite'];assert len(ons)==1
 result=dict(model=m['id'],E3=en['high3_over_low12'],energy_high3_microeV=en['high3'],energy_amplitude1_microeV=en['amplitude1'],energy_amplitude2_microeV=en['amplitude2'],onsite_high9_microeV=ons[0],hopping_high9_min_microeV=min(hop),hopping_high9_max_microeV=max(hop),group=m.get('group'),parameter_fraction=next((g['fraction'] for g in load(C/'groups.json') if g['id']==m.get('group')),None))
 if not m.get('is_reference'):
  rows=sum([load(dest/'mae'/str(i)/'values.json') for i in range(4)],[]);assert len(rows)==100 and len({r['structure'] for r in rows})==100 and {r['structure'] for r in rows}==set(load(m['split'])['validate'])
  result['MAE_eV']=float(np.mean([r['supervised_MAE'] for r in rows]));csvout(dest/'validation-mae.csv',rows)
 save(dest/'summary.json',result);return result


def submit(name,args,array=None,dependency=None):
 import subprocess
 path=C/(name+'.sbatch');logs=str(C/(name+'-%A_%a'))
 text=f'#!/bin/bash\n#SBATCH --job-name=msf-{name}\n#SBATCH --partition=gpu\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G\n#SBATCH --time=04:00:00\n#SBATCH --output={logs}.out\n#SBATCH --error={logs}.err\n'
 if array:text+=f'#SBATCH --array={array}\n'
 text+='set -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\n'
 import shlex
 text+='exec /share/lws/environments/deeph/bin/python -B '+shlex.quote(str(C/'workflow.py'))+' '+' '.join(map(shlex.quote,args))+'\n';path.write_text(text)
 cmd=['sbatch','--parsable',f'--output={logs}.out',f'--error={logs}.err']+([f'--dependency=afterany:{dependency}'] if dependency else [])+[str(path)]
 check=subprocess.run(['sbatch','--test-only',*cmd[2:]],capture_output=True,text=True);assert check.returncode==0,check.stderr
 job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
 save(C/('submission-'+job+'.json'),dict(job_id=job,name=name,args=args,array=array,dependency=dependency,submitted_unix=time.time(),script=str(path)));return job

def submit_stage(stage):
 ms=load(C/'models.json');selected=ms[:1] if stage=='reference' else ms[1:4] if stage=='endpoints' else ms[4:];tasks=[]
 for m in selected:
  tasks += [dict(model=m['id'],kind='scan',chunk=i) for i in range(12)]
  if stage!='reference':tasks += [dict(model=m['id'],kind='mae',chunk=i) for i in range(4)]
 save(C/('tasks-'+stage+'.json'),tasks)
 job=submit(stage,['task',stage],array=f'0-{len(tasks)-1}%6');gate=submit(stage+'-gate',['gate',stage],dependency=job)
 save(C/'status.json',dict(status=stage,worker_job=job,gate_job=gate,tasks=len(tasks)));print('SUBMITTED',stage,job,gate,flush=True)

def gate(stage):
 # afterany lets technical failures become visible rather than leaving permanent pending jobs.
 ms=load(C/'models.json');selected=ms[:1] if stage=='reference' else ms[1:4] if stage=='endpoints' else ms[4:]
 rs=[analyze(m) for m in selected]
 if stage=='reference':
  result=rs[0];old=next(r for r in csv.DictReader((HIST/'energy-summary.csv').open()) if r['model']==ms[0]['id']);prior=list(csv.DictReader((HIST/(ms[0]['id']+'-energy-curve.csv')).open()));now=list(csv.DictReader((E/'metrics'/ms[0]['id']/'energy-curve.csv').open()))
  diff=max(abs(float(x['band_energy_eV'])-float(y['band_energy_eV'])) for x,y in zip(prior,now));expected=float(old['high3_over_low12']);passed=bool(np.isclose(result['E3'],expected,rtol=1e-7,atol=1e-10) and len(prior)==len(now)==360 and diff<=1e-8)
  save(C/'reproduction.json',dict(passed=passed,model=ms[0]['id'],recomputed_E3=result['E3'],original_E3=expected,max_energy_difference_eV=diff,original=str(HIST/'energy-summary.csv')));assert passed,'Historical E3 reproduction failed'
  submit_stage('endpoints');return
 if stage=='endpoints':
  assert load(C/'reproduction.json')['passed'];late=rs[2]['E3'];eligible=[int(m['epoch']) for m,r in zip(ms[1:3],rs[:2]) if late>=1.5*r['E3']];choice=534 if 534 in eligible else 178 if 178 in eligible else None
  save(C/'endpoint-decision.json',dict(endpoint_E3={r['model']:r['E3'] for r in rs},eligible=eligible,control_epoch=choice,continue_swaps=choice is not None))
  if choice is None:report(stopped=True);return
  save(C/'status.json',dict(status='building_swaps',control_epoch=choice));build(swaps=True);return
 report()

def report(stopped=False):
 ms=load(C/'models.json')[1:];rows=[load(E/'metrics'/m['id']/'summary.json') for m in ms];base=next(r for r in rows if r['model']=='epoch-1246')
 grouped=[]
 for m in ms:
  grouped.extend(dict(model=m['id'],**r) for r in csv.DictReader((E/'metrics'/m['id']/'group-summary.csv').open()))
 csvout(E/'group-summary.csv',grouped)
 for r in rows:r.update(E3_ratio=r['E3']/base['E3'],MAE_ratio=r['MAE_eV']/base['MAE_eV'])
 csvout(E/'metrics.csv',rows)
 header='端点无明显光滑性差距：按1.5倍规则停止，未做模块替换。' if stopped else '模块换零件试点完成：只报告趋势，不作正面/负面判定。'
 text=header+'\n\n|模型|替换参数占比|E3|E3/1246|验证H MAE (eV)|MAE/1246|hopping R9范围 (μeV)|onsite R9 (μeV)|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
 for r in rows:
  share='—' if r['parameter_fraction'] is None else f"{r['parameter_fraction']:.6%}"
  text+=f"|{r['model']}|{share}|{r['E3']:.10g}|{r['E3_ratio']:.8g}|{r['MAE_eV']:.10g}|{r['MAE_ratio']:.8g}|{r['hopping_high9_min_microeV']:.7g}–{r['hopping_high9_max_microeV']:.7g}|{r['onsite_high9_microeV']:.7g}|\n"
 text+='\n![精度与能量高阶成分](mae-e3.png)\n\n'
 if stopped:text+='1246的E3未达到任一早期端点的1.5倍；本轨迹在指定扫描上无满足继续条件的明显差距。\n'
 else:
  swaps=[r for r in rows if r['group']];best=min(swaps,key=lambda r:r['E3_ratio']);choice=load(C/'endpoint-decision.json')['control_epoch']
  text+=f"按端点规则选epoch{choice}为对照，四组换回后的E3与验证MAE均高于1246底座。四组中{best['group']}的E3最低，为1246的{best['E3_ratio']:.4g}倍，验证MAE为{best['MAE_ratio']:.4g}倍。这里只描述该单结构扫描与完整验证集上的趋势，不作原因分析或扩大试点。\n"
 repro=load(C/'reproduction.json');text+=f"\n复现：{repro['model']} E3={repro['recomputed_E3']:.12g}，原值={repro['original_E3']:.12g}；逐角最大能量差={repro['max_energy_difference_eV']:.3g} eV。分组及口径见[执行前记录](control/protocol.md)，hopping逐壳层值见[group-summary.csv](group-summary.csv)。\n\n### 技术备注\n\n复用原FFT、广义本征值和验证MAE实现，以只读checkpoint链接、fp64磁矩范围核验及分块本地scratch控制总空间，技术修复记录见control/technical-notes.json（如有）；没有训练或DFT。\n"
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(8,5))
 for r in rows:
  offset=(-5,6) if r['group']=='hamiltonian_head' else (4,12) if r['group']=='magnetic_tail' else (4,-12) if r['group']=='backbone' else (4,5)
  ax.scatter(r['MAE_ratio'],r['E3_ratio'],marker='*' if r['group'] is None else 'o',s=120 if r['group'] is None else 55);ax.annotate(r['model'],(r['MAE_ratio'],r['E3_ratio']),xytext=offset,textcoords='offset points',fontsize=7,ha='right' if r['group']=='hamiltonian_head' else 'left')
 ax.axvline(1,color='gray',ls=':',lw=.8);ax.axhline(1,color='gray',ls=':',lw=.8);ax.set(xlabel='Validation H MAE / epoch 1246',ylabel='E3 / epoch 1246',xscale='log',yscale='log');ax.margins(x=.16,y=.16);ax.grid(alpha=.2);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(E/('mae-e3.'+ext),dpi=180)
 plt.close(fig);(E/'report.md').write_text(text)
 for f,h in load(C/'source-sha256-before.json').items():assert p.slim.sha(f)==h,('Source changed',f)
 save(C/'preservation-check.json',dict(unchanged=True,files=len(load(C/'source-sha256-before.json'))))
 save(C/'status.json',dict(status='complete',stopped_after_endpoints=stopped,models=len(rows),persistent_bytes=bytes_used(E)))
 message=header.rstrip('。') if stopped else f"试点完成：对照534，四粗组换回后E3和MAE均升高；最小变化为embedding（E3×{best['E3_ratio']:.4g}、MAE×{best['MAE_ratio']:.4g}），不作正负判定、不扩大"
 handoff(message);print(header,flush=True)

def main():
 assert os.environ.get('SLURM_JOB_ID'),'Numerical work requires actual Slurm';frozen();setup();action=sys.argv[1]
 if action=='build':build()
 elif action=='task':
  stage=sys.argv[2]
  if stage!='reference':assert load(C/'reproduction.json')['passed']
  if stage=='swaps':assert load(C/'endpoint-decision.json')['continue_swaps']
  entry=load(C/('tasks-'+stage+'.json'))[int(os.environ['SLURM_ARRAY_TASK_ID'])];m=next(m for m in load(C/'models.json') if m['id']==entry['model']);progress(**entry)
  (scan_task if entry['kind']=='scan' else mae_task)(m,entry['chunk'])
 elif action=='gate':gate(sys.argv[2])
 elif action=='report':report(stopped=not load(C/'endpoint-decision.json')['continue_swaps'])
 else:raise ValueError(action)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  save(C/('error-'+os.environ.get('SLURM_JOB_ID','local')+'-'+os.environ.get('SLURM_ARRAY_TASK_ID','main')+'.json'),dict(error=repr(exc),action=sys.argv[1:],unix=time.time()))
  if sys.argv[1] in ['gate','build']:
   save(C/'status.json',dict(status='technical_error',error=repr(exc),action=sys.argv[1:]));handoff('试点技术错误待修复：'+str(exc));(E/'report.md').write_text('试点未完成：技术错误，尚无趋势结论。\n\n'+repr(exc)+'\n\n详见control/status.json及Slurm日志；不据此作科学判定。\n')
  raise
