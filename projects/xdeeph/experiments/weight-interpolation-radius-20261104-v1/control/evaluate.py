"""Bind SWA H-MAE/energy evaluator and frozen-J solver to this experiment."""
import sys,os,importlib.util,shutil,hashlib,csv,json
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
import shared
from shared import *
sys.path.insert(0,str(C))
from submission import submit

def frozen():assert hashlib.sha256((C/'predeclared.md').read_bytes()).hexdigest()==load(C/'predeclared-sha256.json')['sha256']
def config(m,model):
 c=shared.cfg(m,model);c['model']['load_model_type']=m['kind'];c['data']['dataloader']=dict(m['dataloader']);return c

def infer_task(E,m,ids,root,callback,audit=False):
 assert os.environ.get('SLURM_JOB_ID');frozen();setup(E)
 p.slim.POLICY.update(mode='audit' if audit else 'stats-only',models=[m['id']] if audit else [],structures=[ids[0]] if audit else [])
 root.mkdir(parents=True,exist_ok=True)
 with KeepTask(m['id']+'-'+root.name,root/'run',peak_bytes=(512*2**20 if len(ids)==1 else 4*2**30),model_id=m['id']) as t:
  graph=t.scratch/'graphs'/'round1.infer-HSwithM.memory.npz';graph.parent.mkdir();clipped_subset(m,ids,graph,root)
  if m.get('direct_checkpoint'):
   runtime=Path(m['source_model']);files=[runtime/'train.toml',runtime/'variables.json']
   for typ in ['params','states']:files.extend(f for f in (runtime/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").rglob('*') if f.is_file())
   t.hashes.update({str(f):p.slim.sha(f) for f in files});t.receipt['model']=dict(source=str(runtime),epoch=m['epoch'],mode=m['kind'],runtime=str(runtime),assembly='direct read of original checkpoint, no parameter copy or reconstruction')
  else:runtime=t.model(m['source_model'],m['epoch'],m['kind'])
  native=m.get('capture_native',False) or (m['alpha'] in [0.,1.] and root.parent.name=='inference' and not (C/'endpoint-gate.json').exists())
  if native:
   save(t.scratch/'native-options.json',dict(ids=ids));runner=lambda cp:['/share/lws/environments/deeph-xlafix/bin/python','-B',str(C/'native_infer.py'),'infer','--config',str(cp),'--receipt',str(t.scratch/'runtime.json')]
  else:runner=None
  pred=t.infer(config(m,runtime),graph,runner=runner);assert set(pred)==set(ids)
  if native:shutil.copy2(t.scratch/'native-metrics.json',root/'native-metrics.json')
  with zipfile.ZipFile(graph) as z:
   for i,sid in enumerate(ids):
    rec=p.record(z,i);counts=np.where(np.isin(rec['x'],[24,28]),14,19);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);hs=p.pc.read_hdf5_blocks(pred[sid],rec['edge_key'],counts);callback(sid,rec,counts,hs,dft,t,graph,i)
  save(t.dest/'statistics.json',dict(done=True,structures=ids,root=str(root)));t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind='round1') for s in ids])
  if audit:t.audit(ids[0])
  t.finish()

spec=importlib.util.spec_from_file_location('swa_reused_evaluate',R/'experiments/swa-checkpoint-average-20261027-v1/control/evaluate.py');swa=importlib.util.module_from_spec(spec);spec.loader.exec_module(swa);swa.E=E;swa.C=C;swa.infer_task=infer_task

def rows_for(m):
 split=load(m['split']);allids=split['train']+split['validate'];return {s:load(E/'metrics'/m['id']/'inference'/f'{j//50:03d}'/'structures'/f'{s}.json') for j,s in enumerate(allids) if (E/'metrics'/m['id']/'inference'/f'{j//50:03d}'/'structures'/f'{s}.json').exists()}

def physics(mi,si):
 frozen();assert load(C/'endpoint-gate.json')['passed'];m=load(C/'models.json')[mi];assert m['alpha']==0.5;T=R/'experiments/tangential-response-matrix-20261018-v1';OLD=R/'experiments/lkag-exchange-20261017-v1';sid=load(T/'control/selection.json')['NiBr2']['selected'][si]['id'];root=E/'metrics'/m['id']/'response'/sid
 sys.path.insert(0,str(OLD/'control'));import nc_workflow as nc
 nc.E=E;nc.C=C;setup(E)
 def measure(sid,rec,counts,pred,dft,t,graph,i):
  class Receipt:
   def add(self,*a):pass
  _,S=p.sb_for(rec,'NiBr2',Receipt());out=root/'DFT';out.mkdir(parents=True,exist_ok=True)
  prior=OLD/'noncollinear/full/NiBr2-G96-long'/sid/'DFT/result.json'
  if not prior.exists():prior=OLD/'noncollinear/pilot/NiBr2-G96-long'/sid/'DFT/result.json'
  d=load(prior);assert d['converged'];save(out/'result.json',dict(**d,reused_source=str(prior),source_sha256=p.slim.sha(prior)))
  out=root/'model';out.mkdir(parents=True,exist_ok=True)
  from threadpoolctl import threadpool_limits
  try:
   with threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))):nc.solve(rec,counts,S,pred,'NiBr2',out,(8,256))
  except ValueError as exc:
   if not str(exc).startswith('No global insulating gap:'):raise
   save(root/'inapplicable.json',dict(status='frozen_J_protocol_inapplicable',reason=str(exc),structure=sid));return
  save(root/'comparison.json',dict(done=True,structure=sid))
 infer_task(E,m,[sid],root,measure,audit=False)

def endpoint(mi,mode):
 ms=load(C/'models.json');built=ms[mi];assert built['is_endpoint'];m=dict(built,capture_native=True)
 if mode=='original':
  ep=built['endpoint_epochs'][0];source=next(x for x in load(C/'endpoints.json') if x['epoch']==ep)
  m.update({k:source[k] for k in ['source_model','kind','epoch','split']});m.update(id='original-'+built['id'],direct_checkpoint=True)
 else:assert mode=='built'
 oldload=swa.load;swa.load=lambda path:[m] if Path(path)==C/'models.json' else oldload(path)
 swa.infer(0,int(os.environ['SLURM_ARRAY_TASK_ID']))

def gate():
 frozen();ms=load(C/'models.json');checks=[]
 for m in ms:
  if not m['is_endpoint']:continue
  val=load(m['split'])['validate'];details=[]
  try:
   for chunk in [6,7]:
    built=E/'metrics'/m['id']/'inference'/f'{chunk:03d}';orig=E/'metrics'/('original-'+m['id'])/'inference'/f'{chunk:03d}'
    x={r['structure']:r for r in load(built/'native-metrics.json')};y={r['structure']:r for r in load(orig/'native-metrics.json')}
    assert set(x)==set(y) and len(x)==50
    for sid in x:
     a=load(built/'structures'/f'{sid}.json');b=load(orig/'structures'/f'{sid}.json')
     details.append(dict(structure=sid,exact=a==b and x[sid]==y[sid],built=a,original=b,built_native=x[sid],original_native=y[sid]))
   assert len(details)==100 and {d['structure'] for d in details}==set(val)
   checks.append(dict(model=m['id'],passed=all(d['exact'] for d in details),details=details))
  except Exception as exc:checks.append(dict(model=m['id'],passed=False,error=repr(exc),details=details))
 passed=all(x['passed'] for x in checks);save(C/'endpoint-gate.json',dict(passed=passed,reference='direct original checkpoint, exact per-structure scalar equality',checks=checks,job_id=os.environ['SLURM_JOB_ID']))
 if not passed:
  save(C/'status.json',dict(status='stopped_endpoint_reproduction_failed',job_id=os.environ['SLURM_JOB_ID']));report();return
 jobs=[];mae_jobs=[];responses=[]
 for i,m in enumerate(ms):
  j=submit(E,f'wir-mae-energy-{i}','evaluate.py',['infer',i],array='0-5' if m['is_endpoint'] else '0-7',hours=12,mem='16G',cpus=4);jobs.append(j);mae_jobs.append(j)
  if m['alpha']==.5:
   j=submit(E,f'wir-midpoint-J-{i}','evaluate.py',['response',i],array='0-3',hours=72,mem='24G',cpus=8);jobs.append(j);responses.append(dict(model=m['id'],job_id=j))
 static=submit(E,'wir-mae-report','evaluate.py',['report'],dep=mae_jobs,dep_type='afterany',hours=2,mem='8G',cpus=1)
 final=submit(E,'wir-final-report','evaluate.py',['report'],dep=jobs,dep_type='afterany',hours=2,mem='8G',cpus=1)
 save(C/'evaluation-submission.json',dict(jobs=jobs,mae_jobs=mae_jobs,responses=responses,mae_report_job=static,report_job=final));save(C/'status.json',dict(status='evaluating',jobs=jobs,report_job=final));report()

def handoff(message):
 import fcntl
 with (C/'handoff.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  path=R/'HANDOFF.md';lines=path.read_text().splitlines();prefix='- `'+E.name+'`：';found=False
  for i,line in enumerate(lines):
   if line.startswith(prefix):lines[i]=prefix+message+'。来源：`experiments/'+E.name+'/report.md`。';found=True;break
  assert found;path.write_text('\n'.join(lines)+'\n')

def report():
 import reporting,fcntl
 with (C/'report.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);reporting.write(E,handoff)

if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');frozen()
 try:
  if sys.argv[1]=='endpoint':endpoint(int(sys.argv[2]),sys.argv[3])
  elif sys.argv[1]=='infer':
   assert load(C/'endpoint-gate.json')['passed'];swa.infer(int(sys.argv[2]),int(os.environ['SLURM_ARRAY_TASK_ID']))
  elif sys.argv[1]=='response':physics(int(sys.argv[2]),int(os.environ['SLURM_ARRAY_TASK_ID']))
  elif sys.argv[1]=='gate':gate()
  elif sys.argv[1]=='report':report()
  else:raise ValueError('Unknown action')
 except Exception as exc:
  if sys.argv[1]=='gate':save(C/'status.json',dict(status='stopped_gate_execution_error',error=repr(exc),job_id=os.environ['SLURM_JOB_ID']))
  raise
