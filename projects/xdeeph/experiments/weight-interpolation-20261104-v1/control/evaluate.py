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

def handoff(message):
 path=R/'HANDOFF.md';text=path.read_text();lines=text.splitlines();prefix='- `'+E.name+'`：';line=prefix+message+'。来源：`experiments/'+E.name+'/report.md`。';found=False
 for i,x in enumerate(lines):
  if x.startswith(prefix):lines[i]=line;found=True;break
 assert found;path.write_text('\n'.join(lines)+'\n')

def gate():
 frozen();ms=load(C/'models.json');sources=load(C/'endpoints.json');checks=[]
 for m,src in zip([x for x in ms if x['alpha'] in [0.,1.]],sources):
  values=sum([load(E/'metrics'/m['id']/'inference'/f'{i:03d}'/'native-metrics.json') for i in [6,7]],[]);val=load(m['split'])['validate'];assert len(values)==100 and {x['structure'] for x in values}==set(val)
  observed=float(np.mean([r['native_MAE'] for r in values]));expected=src['logged_validation_mae'];passed=bool(np.isclose(observed,expected,rtol=.001,atol=1e-9));data=rows_for(m);sym=float(np.mean([data[s]['supervised_MAE'] for s in val]));check=dict(model=m['id'],native_MAE=observed,recorded_native_MAE=expected,relative_difference=observed/expected-1,passed=passed,postprocessed_H_MAE=sym,source=src['training_log'])
  if m['id']=='A-alpha-10':check.update(recorded_postprocessed_H_MAE=2.8064154358110557e-5);check['passed']=passed and bool(np.isclose(sym,check['recorded_postprocessed_H_MAE'],rtol=.001,atol=1e-9))
  checks.append(check)
 passed=all(x['passed'] for x in checks);save(C/'endpoint-gate.json',dict(passed=passed,checks=checks,rtol=.001,atol=1e-9));print('ENDPOINT_GATE',passed,checks,flush=True)
 if not passed:
  save(C/'status.json',dict(status='stopped_endpoint_reproduction_failed',checks=checks));report();return
 continue_evaluation()

def continue_evaluation():
 frozen();assert load(C/'endpoint-gate.json')['passed'];ms=load(C/'models.json')
 jobs=[];infer_jobs=[]
 for i,m in enumerate(ms):
  array='0-5' if m['alpha'] in [0.,1.] else '0-7'
  job=submit(E,f'wi-mae-energy-{i}','evaluate.py',['infer',i],array=array,hours=12,mem='16G',cpus=4);jobs.append(job);infer_jobs.append(job)
  jobs.append(submit(E,f'wi-response-{i}','evaluate.py',['response',i],array='0-3',hours=72,mem='24G',cpus=8))
 static=submit(E,'wi-mae-report','evaluate.py',['report'],dep=infer_jobs,hours=2,mem='8G',cpus=1)
 final=submit(E,'wi-report','evaluate.py',['report'],dep=jobs,hours=3,mem='8G',cpus=1,dep_type='afterany');save(C/'evaluation-submission.json',dict(jobs=jobs,mae_report_job=static,report_job=final));save(C/'status.json',dict(status='evaluating',jobs=jobs,report_job=final));report()

def physics(mi,si):
 frozen();assert load(C/'endpoint-gate.json')['passed'];m=load(C/'models.json')[mi];T=R/'experiments/tangential-response-matrix-20261018-v1';OLD=R/'experiments/lkag-exchange-20261017-v1';sid=load(T/'control/selection.json')['NiBr2']['selected'][si]['id'];root=E/'metrics'/m['id']/'response'/sid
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
  with threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))):nc.solve(rec,counts,S,pred,'NiBr2',out,(8,256))
  save(root/'comparison.json',dict(done=True,structure=sid))
 infer_task(E,m,[sid],root,measure,audit=False)

def report():
 import reporting
 reporting.write(E,handoff)

if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');frozen()
 if sys.argv[1]=='infer':swa.infer(int(sys.argv[2]),int(os.environ['SLURM_ARRAY_TASK_ID']))
 elif sys.argv[1]=='response':physics(int(sys.argv[2]),int(os.environ['SLURM_ARRAY_TASK_ID']))
 elif sys.argv[1]=='gate':gate()
 elif sys.argv[1]=='report':report()
