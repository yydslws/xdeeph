import os,sys,json,csv,hashlib,importlib.util,shutil,zipfile,io,time
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
import shared
from shared import load,save,np,p,rd,clipped_subset
sys.path.insert(0,str(C))
from submission import submit

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def frozen():assert p.slim.sha(C/'predeclared.md')==load(C/'predeclared-sha256.json')['sha256']

class Task(p.slim.Task):
 def __init__(self,task_id,destination,**kwargs):
  destination=Path(destination)
  if destination.exists():
   destination.rename(destination.with_name(destination.name+'-failed-'+str(time.time_ns())))
  super().__init__(task_id,destination,**kwargs)
 def model(self,source,epoch,mode='best',target_mode=None,ensure_vr_focus=False,**kwargs):
  # No scratch checkpoint copies: source checkpoint trees are read-only symlinks.
  source=Path(source);target_mode=target_mode or mode;d=self.scratch/'runtime-model';d.mkdir()
  for f in ['train.toml','variables.json']:shutil.copy2(source/f,d/f);self.hashes[str(source/f)]=p.slim.sha(source/f)
  if ensure_vr_focus:
   import tomllib
   text=(d/'train.toml').read_text()
   if 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):(d/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
  for typ in ['params','states']:
   src=source/typ/f'{mode}.pytree';(d/typ).mkdir();(d/typ/f'{target_mode}.pytree').symlink_to(src,target_is_directory=True)
   self.hashes.update(p.slim.protect([f for f in (src/f'epoch_{epoch}').rglob('*') if f.is_file()]))
  self.receipt['model']=dict(source=str(source),epoch=epoch,mode=mode,runtime=str(d),assembly='read-only checkpoint symlinks; copied configs only')
  return d
 def infer(self,config,graph,**kwargs):
  if self.dest.parent.name=='wide':
   from common.moment_clip import load_training_range,clip_magnetic_moments
   bounds=load_training_range('NiBr2',load(C/'endpoints.json')[0]['split']);changes=[]
   with zipfile.ZipFile(graph) as z:
    ids=rd(z,'__info__:all_structure_id')
    for i,sid in enumerate(ids):
     _,rows=clip_magnetic_moments(rd(z,f'{i}:magmom'),rd(z,f'{i}:x'),'NiBr2',training_range=bounds)
     changes.extend([dict(structure=str(sid),**r) for r in rows])
   save(self.dest/'clipped-moments.json',dict(changes=changes,applied=False,reason='Exact historical wide DTR reproduction requires original fp64 fixed-magnitude perturbations; no magnitudes changed',lower=bounds.lower,upper=bounds.upper))
  return super().infer(config,graph,**kwargs)
 def finish(self):
  dest=self.dest/'runtime-record';dest.mkdir()
  for f in ['config.toml','inference.log','runtime.json']:
   if (self.scratch/f).exists():shutil.copy2(self.scratch/f,dest/f)
  shutil.copytree(self.scratch/'runtime-model',dest/'model-config',symlinks=True)
  super().finish()

def setup():
 shared.setup(E);p.slim.CACHE_LIMIT=2**30;p.slim.POLICY.update(mode='stats-only',models=[],structures=[])

W=module('swap_wide',R/'control/storage-slim-20261011/v2/wide-slim.py');W.Task=Task
O=R/'results/summaries/basis-seeds-followup-20261010-v1';T=[x for x in load(O/'NiBr2/tasks.json') if x['model']=='NiBr2-G96-long'];assert len(T)==20

def wide(m,ix):
 setup();dest=E/'metrics'/m['id']/'wide'/T[ix]['structure_id']
 if (dest/'completion.json').exists() and load(dest/'receipt.json').get('status')=='done' and (dest/'clipped-moments.json').exists():return
 save(C/'progress.json',dict(job=os.environ.get('SLURM_JOB_ID'),model=m['id'],metric='DTR',structure_index=ix,structures=20,unix=time.time()));print('WIDE',m['id'],ix,flush=True)
 entry=dict(T[ix],model=m['id']);W.resolve=lambda *args:(entry,Path(m['source_model']),m['epoch'],m['kind'],O)
 old=W.read;W.read=lambda path:[dict(t,model=m['id']) for t in T] if Path(path)==O/'NiBr2/tasks.json' else old(path)
 try:W.run('basis','NiBr2',ix,dest)
 finally:W.read=old

def mae(m,chunk):
 setup();ids=load(m['split'])['validate'][chunk*50:(chunk+1)*50];root=E/'metrics'/m['id']/'mae'/str(chunk);dest=root/'run'
 if (dest/'receipt.json').exists() and load(dest/'receipt.json').get('status')=='done':return
 save(C/'progress.json',dict(job=os.environ.get('SLURM_JOB_ID'),model=m['id'],metric='MAE',chunk=chunk,unix=time.time()));print('MAE',m['id'],chunk,flush=True)
 root.mkdir(parents=True,exist_ok=True)
 with Task('mae-'+m['id'],dest,peak_bytes=4*2**30,model_id=m['id']) as t:
  graph=t.scratch/'graphs'/'round1.infer-HSwithM.memory.npz';graph.parent.mkdir();clipped_subset(m,ids,graph,root)
  runtime=t.model(m['source_model'],m['epoch'],m['kind'],ensure_vr_focus=True);cfg=shared.cfg(m,runtime);cfg['model']['load_model_type']=m['kind'];cfg['data']['dataloader']=m['dataloader'];pred=t.infer(cfg,graph);assert set(pred)==set(ids);values=[]
  with zipfile.ZipFile(graph) as z:
   for i,sid in enumerate(ids):
    rec=p.record(z,i);counts=np.where(np.isin(rec['x'],[24,28]),14,19);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);hs=p.pc.read_hdf5_blocks(pred[sid],rec['edge_key'],counts);mask=(rec['mask']&rec['shape_mask']).reshape(-1,2,2,19,19);total=0.;number=0
    for e,k in enumerate(rec['edge_key']):
     n,q=counts[k[3]],counts[k[4]];valid=mask[e,:,:,:n,:q].transpose(0,2,1,3).reshape(2*n,2*q);total+=float(abs(hs[e]-dft[e])[valid].sum());number+=int(valid.sum())
    values.append(dict(structure=sid,supervised_MAE=total/number))
  save(root/'values.json',values);save(dest/'statistics.json',dict(done=True,structures=ids));t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind='round1') for s in ids]);t.finish()

def residuals(m):
 rows=[]
 for t in T:
  d=E/'metrics'/m['id']/'wide'/t['structure_id'];assert load(d/'completion.json')['done'] and load(d/'receipt.json')['status']=='done';r=list(csv.DictReader((d/'direction-residuals.csv').open()));assert len(r)==36;rows+=r
 assert len(rows)==720;return rows

def gate():
 ms=load(C/'models.json');original=load(C/'endpoints.json');reference={int(r['epoch']):float(r['DTR']) for r in csv.DictReader((R/'experiments/nibr2-double-long-20261011-v1/checkpoint-metrics.csv').open())};checks=[]
 for i,ep in enumerate([1246,89]):
  built=residuals(ms[i]);direct=residuals(dict(original[i],id='original-'+str(ep)));a=float(np.mean([float(r['residual']) for r in built]));b=float(np.mean([float(r['residual']) for r in direct]));deltas=[]
  for t in T:
   prior=R/'experiments/nibr2-double-long-20261011-v1/metrics/wide'/f'NiBr2-G96-double-long-seed42-latest-epoch{ep}'/t['structure_id']/'direction-residuals.csv';old=list(csv.DictReader(prior.open()));new=[r for r in built if r['structure_id']==t['structure_id']];assert len(old)==len(new)==36
   for x,y in zip(old,new):
    assert all(x[k]==y[k] for k in ['structure_id','atom','azimuth_deg']);deltas.append(abs(float(x['residual'])-float(y['residual'])))
  passed=abs(a-reference[ep])<=1e-12 and abs(a-b)<=1e-12 and max(deltas)<=1e-12;checks.append(dict(epoch=ep,recomputed=a,original_recomputed=b,CSV=reference[ep],max_direction_difference=max(deltas),passed=passed));assert passed,checks[-1]
 save(C/'endpoint-gate.json',dict(passed=True,checks=checks))

def handoff(message):
 path=R/'HANDOFF.md';text=path.read_text();prefix='- `'+E.name+'`：';line=prefix+message+'。来源：`experiments/'+E.name+'/report.md`。'
 if prefix in text:text='\n'.join(line if x.startswith(prefix) else x for x in text.splitlines())+'\n'
 else:text=text.replace('### 2026-10-27 训练策略第一轮实验索引\n','### 2026-10-27 训练策略第一轮实验索引\n\n'+line+'\n',1)
 path.write_text(text)

def report():
 frozen();assert load(C/'endpoint-gate.json')['passed'];ms=load(C/'models.json');gs={g['id']:g for g in load(C/'groups.json')};rows=[]
 for m in ms:
  v=sum([load(E/'metrics'/m['id']/'mae'/str(i)/'values.json') for i in range(2)],[]);assert len(v)==100 and {r['structure'] for r in v}==set(load(m['split'])['validate']);rows.append(dict(model=m['id'],group=m['group'],parameters=gs[m['group']]['parameters'] if m['group'] in gs else 0 if m['group'] is None else sum(g['parameters'] for g in gs.values()),fraction=gs[m['group']]['fraction'] if m['group'] in gs else 0 if m['group'] is None else 1,MAE=float(np.mean([r['supervised_MAE'] for r in v])),DTR=float(np.mean([float(r['residual']) for r in residuals(m)]))))
 base=rows[0]
 for r in rows:r.update(MAE_ratio=r['MAE']/base['MAE'],DTR_ratio=r['DTR']/base['DTR'],positive=r['group'] in gs and r['MAE']<=1.2*base['MAE'] and r['DTR']<=.8*base['DTR'])
 positive=[r['group'] for r in rows if r['positive']];verdict='正面：'+ '、'.join(positive) if positive else '负面';text=verdict+'\n\n|组名|参数量|参数占比|MAE (eV)|MAE/1246|DTR|DTR/1246|是否正面|\n|---|---:|---:|---:|---:|---:|---:|---|\n'
 for r in rows:text+=f"|{r['model']}|{r['parameters']}|{r['fraction']:.6%}|{r['MAE']:.10g}|{r['MAE_ratio']:.8g}|{r['DTR']:.10g}|{r['DTR_ratio']:.8g}|{'正面' if r['positive'] else '端点' if r['group'] in [None,'all'] else '否'}|\n"
 text+='\n![MAE与DTR倍数](mae-dtr.png)\n\n验证MAE与DTR分别沿用radius完整验证协议与double-long wide协议；端点重算及逐方向核验见control/endpoint-gate.json，逐叶校验见control/build-checks.json，分组及判据见control/predeclared.md。\n\n### 技术备注\n\n采用只读checkpoint链接、串行节点本地scratch和统计量留存控制空间，原wide磁矩保持不变以精确复现历史DTR（范围检查见各任务clipped-moments.json）；没有训练、DFT或修改旧checkpoint/输入/实验。\n'
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(9,6))
 for r in rows:
  endpoint=r['group'] in [None,'all'];ax.scatter(r['MAE_ratio'],r['DTR_ratio'],marker='*' if endpoint else 'o',s=130 if endpoint else 50);ax.annotate(r['model'],(r['MAE_ratio'],r['DTR_ratio']),xytext=(4,5),textcoords='offset points',fontsize=7)
 ax.axvline(1.2,color='red',linestyle='--',label='MAE ratio = 1.20');ax.axhline(.8,color='green',linestyle='--',label='DTR ratio = 0.80');ax.set(xlabel='Validation H MAE / epoch1246',ylabel='DTR / epoch1246',xscale='log');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(E/'mae-dtr.png',dpi=180);plt.close(fig)
 with (E/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (E/'report.md').write_text(text);handoff(verdict);save(C/'status.json',dict(status='complete',verdict=verdict));print(verdict,flush=True)

def run(phase):
 assert os.environ.get('SLURM_JOB_ID');frozen();setup();ms=load(C/'models.json')
 if phase=='pilot':
  wide(ms[0],0)
 elif phase=='endpoints':
  handoff('7组与0.80/1.20判据已冻结，9模型逐叶检查通过；已提交实际Slurm作业，正在重算端点，尚无正负结论')
  for m in ms[:2]:
   for i in range(20):wide(m,i)
   for i in range(2):mae(m,i)
  for m in load(C/'endpoints.json'):
   m=dict(m,id='original-'+str(m['epoch']))
   for i in range(20):wide(m,i)
  gate()
 elif phase=='swaps':
  assert load(C/'endpoint-gate.json')['passed']
  for m in ms[2:]:
   for i in range(20):wide(m,i)
   for i in range(2):mae(m,i)
  for path,h in load(C/'source-sha256.json').items():assert p.slim.sha(path)==h
  report()
 else:raise ValueError(phase)
if __name__=='__main__':
 try:run(sys.argv[1])
 except Exception as exc:
  save(C/'status.json',dict(status='technical_error',error=repr(exc),job_id=os.environ.get('SLURM_JOB_ID'),phase=sys.argv[1]));raise
