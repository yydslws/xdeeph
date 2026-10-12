import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
import sys,json,csv,hashlib,importlib.util,zipfile,tomllib,shutil,tempfile,uuid,platform,signal,difflib,fcntl
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph'); E=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'control/storage-slim-20261011'),str(R/'code')]
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
slim=module('wide_slim',R/'control/storage-slim-20261011/wide-slim.py')
w=slim.w
import storage_slim as st
read=st.json.loads

def load(p):return json.loads(Path(p).read_text())
def save(p,v):st.save(p,v)
def rows(p):return list(csv.DictReader(Path(p).open()))
def write(p,v):st.write(p,v)
def sha(p):return st.sha(p)
OLD=R/'results/summaries/basis-seeds-followup-20261010-v1/CrI3/comparison'
SIDS=load(R/'results/summaries/se-taylor-wide-v1/protocol.json')['structures']
BASE_INPUT=R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot'
SOURCE=R/'control/dtr-seed-variance-20261010-v1/wide.py'

def protection(end=False):
 if end:
  v=load(E/'preservation-check.json');v['end']={p:sha(p) for p in v['start']};v['unchanged']=v['start']==v['end'];save(E/'preservation-check.json',v);assert v['unchanged'];return
 files={R/'HANDOFF.md',SOURCE,R/'control/storage-slim-20261011/wide-slim.py',R/'control/storage-slim-20261011/storage_slim.py',R/'control/basis-seeds-followup-20261010-v1/report.py',R/'results/summaries/se-taylor-wide-v1/models-plan.json',R/'results/summaries/basis-seeds-followup-20261010-v1/models-plan.json',R/'control/basis-seeds-followup-20261010-v1/seed-fresh-20261011/models-plan.json'}
 files.update(p for p in OLD.rglob('*') if p.is_file())
 for m in load(E/'models-plan.json'):
  src=Path(m['source']);files.update([src/'train.toml',src/'variables.json']);files.update(p for p in (src/f'params/best.pytree/epoch_{m["epoch"]}').rglob('*') if p.is_file())
 for sid in SIDS:
  p=BASE_INPUT/'inputs'/sid/'manifest.json';files.add(p);info=load(p);files.add(Path(info['source_graph']))
  g=Path(info['graph'])
  if g.exists():files.add(g)
 for m in load(E/'models-plan.json'):
  for sid in SIDS:
   for root in [R/'results/summaries/se-taylor-wide-v1/jobs',R/'results/summaries/basis-seeds-followup-20261010-v1/CrI3/jobs',BASE_INPUT/'jobs']:
    d=root/m['id']/sid
    if root==BASE_INPUT/'jobs':d=root/f'seed{m["seed"]}'/sid if m['basis']=='G160' and m['stage']=='short' else d
    for name in ['direction-residuals.csv','completion.json']:
     if (d/name).exists():files.add(d/name)
 for name in ['directions.csv','models.csv','protocol.json']:files.add(R/'results/summaries/se-taylor-wide-v1'/name)
 save(E/'preservation-check.json',dict(start={str(p):sha(p) for p in sorted(files)},end=None,unchanged=None,scope='HANDOFF; all 36 selected best params; source and retained wide graphs; old direction statistics and completion; comparison files; source scripts/plans'))

def prepare():
 assert not (E/'models-plan.json').exists()
 a={m['id']:m for m in load(R/'results/summaries/se-taylor-wide-v1/models-plan.json')};b={m['id']:m for m in load(R/'control/basis-seeds-followup-20261010-v1/seed-fresh-20261011/models-plan.json')};models=[]
 for r in rows(OLD/'all-models.csv'):
  mid=r['model'];p=b.get(mid,a.get(mid));assert p
  src=Path(p['model']) if 'model' in p else Path(p['source_model']) if 'source_model' in p else Path(load(Path(p['training_directory'])/'completion.json')['output'])/'model'
  epochs=list((src/'params/best.pytree').glob('epoch_*'));assert len(epochs)==1;epoch=int(epochs[0].name[6:]);assert not r['epoch'] or epoch==int(r['epoch'])
  if p['epoch'] is not None:assert epoch==p['epoch']
  assert tomllib.loads((src/'train.toml').read_text())['data']['dataloader']['batch_size']==1
  prov=R/'results/summaries/basis-seeds-followup-20261010-v1/CrI3/models'/mid/'provenance.json'
  if prov.exists():
   v=load(prov);assert v['epoch']==epoch and Path(v['source'])==src
   for f,h in v['source_hashes'].items():assert sha(f)==h
  models.append(dict(id=mid,basis=r['basis'],stage=r['stage'],seed=int(r['seed']),source=str(src),epoch=epoch,kind='best',old_DTR=float(r['DTR'])))
 assert len(models)==36;models.sort(key=lambda m:m['id']);save(E/'models-plan.json',models)
 source=SOURCE.read_text();degree=source.replace('STEPS = [.1,.25,.5]','STEPS = [5.,10.,20.]').replace('chord = multiplier*sigma','chord = 2*np.linalg.norm(vectors[atom])*np.sin(np.deg2rad(multiplier)/2)')
 (E/'angle-inputs-source.py').write_text(degree)
 (E/'angle-inputs.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),degree.splitlines(True),fromfile=str(SOURCE),tofile='angle-inputs-source.py')))
 tasks=[dict(model=m['id'],seed=m['seed'],structure_id=sid,protocol='degrees') for m in models for sid in SIDS]
 bridge=[dict(model=m['id'],seed=m['seed'],structure_id=sid,protocol='bridge') for m in models if m['basis'] in ['G160','B16'] and m['seed']==42 for sid in SIDS[:5]]
 save(E/'tasks.json',tasks);save(E/'bridge-tasks.json',bridge)
 # Conservative uncompressed upper bounds, counted on each local task; no graph/raw persists on /share.
 peaks=[]
 for sid in SIDS:
  i=load(BASE_INPUT/'inputs'/sid/'manifest.json')
  with zipfile.ZipFile(i['source_graph']) as z:
   fields=w.graph_fields('HwithM');arraybytes=sum(z.getinfo(f'{i["source_graph_index"]}:{f}.npy').file_size for f in fields)
   shape=w.npy(z,f'{i["source_graph_index"]}:shape_mask.npy');raw=shape.size*32+8*2**20
  modelbytes=max(sum(p.stat().st_size for p in Path(m['source']).glob(f'*/best.pytree/epoch_{m["epoch"]}/**/*') if p.is_file()) for m in models)
  peaks.append(dict(structure_id=sid,graph_upper_bytes=arraybytes*195,raw_upper_bytes=raw*195,model_upper_bytes=modelbytes,cache_reserve_bytes=2*2**30,other_reserve_bytes=2*2**30,peak_bytes=arraybytes*195+raw*195+modelbytes+4*2**30))
 estimate=dict(limit_bytes=20*2**30,local_peak_bytes=max(p['peak_bytes'] for p in peaks),share_total_upper_bytes=1*2**30,concurrency=3,per_node_concurrency=1,per_structure=peaks,policy='STOP if per-task local peak or total share persistence exceeds 20 GiB; 1 task/node; local cache <=2 GiB; no GPU resources; never fallback to /share')
 save(E/'space-estimate.json',estimate);print(json.dumps(estimate,indent=2),flush=True)
 protection()
 (E/'results.md').write_text('5–20 度下 long 比 short 毛多少倍：尚未测出。之前几百倍是否主要来自小角度、Gaussian 更光滑的结论是否还成立：都待新推理结果。\n\n当前仅完成模型核对和提交前准备，没有把旧结果当作新结果。\n')
 if max(estimate['local_peak_bytes'],estimate['share_total_upper_bytes'])>estimate['limit_bytes']:raise RuntimeError('空间估算超过20 GiB，停止，未提交')

def generator(protocol):
 src=(E/'angle-inputs-source.py').read_text() if protocol!='old' else SOURCE.read_text()
 src=src[:src.index('\ndef prepare():')]
 if protocol=='bridge':src=src.replace('STEPS = [5.,10.,20.]','STEPS = [1.,2.,5.]')
 g=type(sys)('generator');exec(compile(src,str(E/'angle-inputs-source.py'),'exec'),g.__dict__);return g

class StatsTask(st.Task):
 def __init__(self,task_id,destination,peak_bytes=12*2**30):
  self.id=task_id;self.dest=Path(destination).resolve();assert self.dest.is_relative_to(E);self.dest.mkdir(parents=True,exist_ok=False)
  peak_bytes=load(E/'space-estimate.json')['local_peak_bytes'];local=st.fs('/tmp');share=st.fs('/share');assert local['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and local['source']!=share['source'];assert local['free_bytes']>peak_bytes+2*2**30,('local full',local)
  self.scratch=Path(tempfile.mkdtemp(prefix='cri3-degrees-'+os.environ.get('SLURM_JOB_ID','local')+'-',dir='/tmp'));self.token=uuid.uuid4().hex;(self.scratch/'.owned-task').write_text(self.token);self.hashes={}
  self.receipt=dict(task_id=task_id,status='running',scratch=str(self.scratch),filesystem=local,hostname=platform.node(),peak_reserve_bytes=peak_bytes,storage_policy='stats-only; node-local; no fallback',raw=[],compact=[])
  save(self.dest/'receipt.json',self.receipt)
  st.CACHE=self.scratch/'jax-cache';st.CACHE_LIMIT=2*2**30
  info=load(BASE_INPUT/'inputs'/CURRENT['structure_id']/'manifest.json')
  if CURRENT['protocol']=='old':
   graph=self.scratch/'generated/graph'/Path(info['graph']).name;graph.parent.mkdir(parents=True);shutil.copy2(info['graph'],graph);assert sha(graph)==info['graph_sha256'];built=dict(info,graph=str(graph));self.hashes.update(st.protect([info['graph']]))
  else:
   g=generator(CURRENT['protocol']);g.OUT=self.scratch/'generated'
   built=g.build_graph((info['structure_id'],info['source_graph_index'],load(BASE_INPUT/'protocol.json')['sigma_m'],Path(info['source_graph']),SIDS))
  assert built['source_array_hashes']==info['source_array_hashes']
  errors=[]
  with zipfile.ZipFile(built['graph']) as z:
   base=w.npy(z,'0:magmom.npy');v=w.to_cartesian(base)
   for i,r in enumerate(built['records']):
    m=w.npy(z,f'{i}:magmom.npy');assert m.dtype==np.float64;assert np.array_equal(m[:,1],base[:,1])
    if r['kind']=='tangent':
     a=r['atom'];q=w.to_cartesian(m)[a];angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(v[a],q)),np.dot(v[a],q)))
     expected=r['multiplier'] if CURRENT['protocol']!='old' else np.rad2deg(2*np.arcsin(r['absolute_step']/(2*np.linalg.norm(v[a]))))
     errors.append(abs(angle-expected));r['measured_angle_deg']=float(angle)
  assert max(errors)<=1e-12;built['angle_error_max_deg']=max(errors)
  INFO.clear();INFO.update(built);save(CURRENT['manifest'],built);self.hashes.update(st.protect([info['source_graph'],SOURCE,E/'angle-inputs-source.py']))
 def env(self):
  if not st.CACHE.exists():
   source=R/'results/summaries/se-taylor-wide-v1/new-jax-cache'
   files=[p for p in source.rglob('*') if p.is_file()];assert sum(p.stat().st_size for p in files)<st.CACHE_LIMIT
   shutil.copytree(source,st.CACHE);self.receipt['cache_seed']=dict(source=str(source),policy='read-only copy to this task local scratch; shared source never used as writable cache')
  return super().env()
 def model(self,*a,**kw):
  kw['ensure_vr_focus']=(R/'results/summaries/basis-seeds-followup-20261010-v1/CrI3/models'/CURRENT['model']/'provenance.json').exists()
  p=super().model(*a,**kw);assert tomllib.loads((p/'train.toml').read_text())['data']['dataloader']['batch_size']==1;return p
 def compact(self,graph,records,sid,pred,**kwargs):
  with zipfile.ZipFile(graph) as z:ei,ea,ek,shape,mask=[w.npy(z,f'0:{f}.npy') for f in ['edge_index','edge_attr','edge_key','shape_mask','mask']]
  can=w.partitions(ei,ea,ek)['full_canonical'];valid=shape&mask
  def mat(r):
   a=w.unpack(pred[r['state_id']],shape,ek);assert a.dtype==np.complex128 and np.isfinite(a).all();return w.masked(a,valid,can)
  center=mat(records[0]);noise=max(w.frobenius(mat(r)-center) for r in records if r['kind']=='zero');rr=[]
  for atom,az in __import__('itertools').product(load(CURRENT['manifest'])['magnetic_atoms'],w.AZIMUTHS):
   rs=[r for r in records if r['kind']=='tangent' and r['atom']==atom and r['azimuth_deg']==az];steps=np.array([r['sign']*r['absolute_step'] for r in rs]);values=np.stack([mat(r)-center for r in rs]);design=np.column_stack([steps,steps**2,steps**3]);coef=np.linalg.lstsq(design,values,rcond=None)[0];res=values-design@coef
   for k in range(0,6,2):
    rnorm=w.frobenius(res[k:k+2]);snorm=w.frobenius(values[k:k+2]);snr=w.signal_to_noise(snorm,noise,2)
    rr.append(dict(model=CURRENT['model'],structure_id=sid,atom=atom,azimuth_deg=az,protocol=CURRENT['protocol'],step=rs[k]['multiplier'],angle_deg=(rs[k]['measured_angle_deg']+rs[k+1]['measured_angle_deg'])/2,DTR=rnorm/(snorm+1e-12),R=rnorm,S=snorm,SNR=snr,reliable=bool(snr>=10),definition='signed-pair contribution of joint six-point cubic fit; not independent fit at each angle'))
  write(self.dest/'angle-direction-stats.csv',rr)
  self.receipt['complex_dtype']='complex128';self.receipt['statistics_only']=True
 def audit(self,*a):self.receipt['audit_selection']='user explicitly requested stats-only; raw hashes retained, no matrices retained'
 def finish(self):
  st.verify(self.hashes);self.receipt['source_hashes']=self.hashes
  stats=[p for p in self.dest.glob('*.csv')]+[self.dest/'completion.json'];assert all(p.stat().st_size for p in stats);assert len(rows(self.dest/'direction-residuals.csv'))==32
  self.receipt['statistics']=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in stats]
  assert (self.scratch/'.owned-task').read_text()==self.token and self.scratch.parent==Path('/tmp');assert shutil.rmtree.avoids_symlink_attacks
  self.receipt.update(status='statistics_verified',source_unchanged=True);save(self.dest/'receipt.json',self.receipt);shutil.rmtree(self.scratch);self.receipt.update(status='done',scratch_deleted=not self.scratch.exists());save(self.dest/'receipt.json',self.receipt)
 def __exit__(self,typ,err,tb):
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ:self.receipt.update(status='failed',reason=repr(err),local_scratch_preserved=True);save(self.dest/'receipt.json',self.receipt)
  return False

def run(entry,dest):
 global CURRENT, INFO
 INFO=load(BASE_INPUT/'inputs'/entry['structure_id']/'manifest.json')
 CURRENT=dict(entry);CURRENT['manifest']=str(Path(dest)/'input-manifest.json');CURRENT['directory']=str(Path(dest));m=next(m for m in load(E/'models-plan.json') if m['id']==entry['model'])
 def resolve(*a):return CURRENT,Path(m['source']),m['epoch'],'best',E
 slim.read=lambda p: INFO if str(p)==CURRENT['manifest'] else load(p)
 slim.Task=StatsTask;slim.resolve=resolve;slim.audit_sid=lambda *a:('none','stats-only requested');return slim.run('degrees','CrI3',0,dest)

def pilot():
 entry=dict(model='CrI3-G160-short-seed42',seed=42,structure_id=SIDS[0],protocol='old')
 run(entry,E/'pilot/old');entry['protocol']='degrees';run(entry,E/'pilot/degrees')
 old=rows(BASE_INPUT/'jobs/seed42'/SIDS[0]/'direction-residuals.csv');new=rows(E/'pilot/old/direction-residuals.csv');comp=[]
 for a,b in zip(old,new):
  assert (a['atom'],a['azimuth_deg'])==(b['atom'],b['azimuth_deg'])
  for k in ['residual','residual_norm','response_norm','zero_noise_norm','SNR','reliable']:
   same=a[k]==b[k] if k=='reliable' else float(a[k])==float(b[k]);comp.append(dict(atom=a['atom'],azimuth_deg=a['azimuth_deg'],field=k,old=a[k],new=b[k],exact_equal=same))
 write(E/'pilot-comparison.csv',comp);equal=all(r['exact_equal'] for r in comp);save(E/'pilot-check.json',dict(exact_equal=equal,fields=comp,scratch_deleted=all(load(E/f'pilot/{p}/receipt.json')['scratch_deleted'] for p in ['old','degrees'])));assert equal,'Pilot mismatch; no full submission'
 print('PILOT EXACT MATCH',flush=True)

if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='prepare':prepare()
 elif cmd=='pilot':pilot()
 elif cmd=='task':
  group=sys.argv[2];i=int(sys.argv[3]);entry=load(E/('tasks.json' if group=='degrees' else 'bridge-tasks.json'))[i];run(entry,E/'jobs'/('bridge-old' if group=='bridge' and entry['protocol']=='old' else group)/entry['model']/entry['structure_id'])
 elif cmd=='end':protection(True)
