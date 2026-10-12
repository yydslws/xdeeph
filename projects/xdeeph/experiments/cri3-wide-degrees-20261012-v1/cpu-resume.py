"""Resume this experiment through the already piloted workflow.run CPU entry."""
import csv,hashlib,json,os,sys,datetime,subprocess
from pathlib import Path
E=Path(__file__).resolve().parent
C=E/'control'
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(Path(p).open()))
def group(e):return 'bridge-old' if e['protocol']=='old' else e['protocol']
def key(e):return '|'.join([group(e),e['model'],e['structure_id']])
def validate(d,e):
 r=load(d/'receipt.json');done=load(d/'completion.json');manifest=load(d/'input-manifest.json');rt=load(d/'runtime.json')
 assert r['status']=='done' and r['scratch_deleted'] and r['source_unchanged'] and r['statistics_only'] and r['complex_dtype']=='complex128'
 assert done['done'] and done['directions']==32 and done['model']==e['model'] and done['structure']==e['structure_id']
 assert rt['jax_enable_x64'] and rt['devices'] and r['runtime']['devices']==rt['devices']
 assert len(manifest['records'])==195 and len(r['raw'])==195
 assert all(x['bytes']>0 and len(x['sha256'])==64 for x in r['raw'])
 assert len(rows(d/'direction-residuals.csv'))==32 and len(rows(d/'angle-direction-stats.csv'))==96
 assert all(x['model']==e['model'] and x['structure_id']==e['structure_id'] and x['protocol']==e['protocol'] for x in rows(d/'angle-direction-stats.csv'))
 assert manifest['angle_error_max_deg']<=1e-12 and manifest['magnitude_error_max']<=1e-12
 checks={Path(x['path']).name:x for x in r['statistics']}
 for name in ['direction-residuals.csv','angle-direction-stats.csv','completion.json']:
  x=checks[name];assert (d/name).stat().st_size==x['bytes'] and sha(d/name)==x['sha256']
 assert sha(d/'config.toml')==rt['config_sha256']
 return 'GPU' if any('cuda' in v.lower() or 'gpu' in v.lower() for v in rt['devices']) else 'CPU'
def prepare():
 C.mkdir(exist_ok=True);assert load(E/'pilot-check.json')['exact_equal'] and load(E/'gpu-pilot-check.json')['passed']
 records=[];audit=[];pending={'degrees':[],'bridge':[]}
 for category,file in [('degrees','tasks.json'),('bridge','bridge-tasks.json')]:
  for e in load(E/file):
   candidates=[E/root/group(e)/e['model']/e['structure_id'] for root in ['gpu-jobs','jobs']]
   if e['model']=='CrI3-G160-short-seed42' and e['structure_id']=='10_9' and e['protocol'] in ['degrees','old']:
    candidates += [E/root/('old' if e['protocol']=='old' else 'degrees') for root in ['gpu-pilot','pilot']]
   good=[]
   for d in candidates:
    if not d.exists():continue
    try:device=validate(d,e);good.append((d,device));audit.append(dict(task=key(e),path=str(d),complete=True,device=device))
    except Exception as exc:audit.append(dict(task=key(e),path=str(d),complete=False,reason=repr(exc)))
   if good:
    d,device=good[0];records.append(dict(**e,key=key(e),path=str(d),device=device,retained=True))
   else:
    d=E/'jobs'/group(e)/e['model']/e['structure_id']
    if d.exists():
     archive=C/'incomplete-attempts'/group(e)/e['model']/e['structure_id'];archive.parent.mkdir(parents=True,exist_ok=True);assert not archive.exists();d.rename(archive)
    record=dict(**e,key=key(e),path=str(d),device='CPU',retained=False);records.append(record);pending[category].append(record)
 save(C/'receipt-audit.json',audit);save(C/'task-result-map.json',records)
 for category,entries in pending.items():save(C/('cpu-pending-'+category+'.json'),entries)
 save(E/'execution-mode.json',dict(mode='GPU+CPU',main_root='jobs',result_map=str(C/'task-result-map.json'),CPU_entry='workflow.run',array_throttle=None))
 print(json.dumps(dict(retained=sum(r['retained'] for r in records),retained_main=sum(r['retained'] for r in records if r['protocol']=='degrees'),retained_bridge=sum(r['retained'] for r in records if r['protocol']!='degrees'),pending={k:len(v) for k,v in pending.items()},invalid=sum(not a['complete'] for a in audit)),indent=2))
def task(category,index):
 import workflow as f
 e=load(C/('cpu-pending-'+category+'.json'))[index];d=Path(e['path'])
 if (d/'receipt.json').exists():validate(d,e);return
 f.run({k:e[k] for k in ['model','seed','structure_id','protocol']},d);validate(d,e)
def submit():
 space=load(E/'space-estimate.json');print('PRE-SUBMISSION /share upper: %.2f GiB; node-local task peak: %.2f GiB'%(space['share_total_upper_bytes']/2**30,space['local_peak_bytes']/2**30),flush=True)
 assert max(space['share_total_upper_bytes'],space['local_peak_bytes'])<=20*2**30
 assert not (C/'cpu-submission.json').exists()
 preflight=load(C/'cpu-slurm-node-preflight.json');nodes=[]
 for n,r in preflight.items():
  if r['returncode']==0:
   free=int(r['stdout'].splitlines()[1].split()[-1]);assert free>2*space['local_peak_bytes']+4*2**30;nodes.append(n)
 # TmpDisk=0: reserve 64/128 CPUs per task, at most two local scratch tasks/node.
 # This is node resource packing, with no global/array throttle; inference OMP remains 4.
 resource=['--partition=gpu','--nodes=1','--ntasks=1','--cpus-per-task=64','--mem=32G','--time=04:00:00','--nodelist='+','.join(nodes)]
 record=dict(jobs=[],nodes=nodes,CPU_only=True,GPU_requested=0,array_throttle=None,cpus_reserved_per_task=64,inference_threads=4,packing_reason='TmpDisk=0; 128 CPUs/node => at most two 16.90 GiB scratch tasks, min observed free 44.75 GiB',space_share_upper_bytes=space['share_total_upper_bytes'])
 def sb(name,args):
  return subprocess.check_output(['sbatch','--parsable','--export=ALL,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp','--job-name=cri3-degrees-cpu-'+name,'--output='+str(E/('cpu-'+name+'-%A_%a.out')),'--error='+str(E/('cpu-'+name+'-%A_%a.err')),*args],text=True).strip().split(';')[0]
 for category in ['degrees','bridge']:
  count=len(load(C/('cpu-pending-'+category+'.json')))
  if not count:continue
  jid=sb(category,[*resource,'--array=0-'+str(count-1),str(E/'cpu-resume-job.sh'),category]);record['jobs'].append(dict(group=category,job_id=jid,tasks=count));save(C/'cpu-submission.json',record)
 dep='afterany:'+':'.join(j['job_id'] for j in record['jobs'])
 record['report_job']=sb('report',['--partition=gpu','--nodes=1','--ntasks=1','--cpus-per-task=1','--mem=4G','--time=02:00:00','--nodelist='+','.join(nodes),'--dependency='+dep,'--wrap=PYTHONDONTWRITEBYTECODE=1 /share/lws/environments/deeph/bin/python -B '+str(E/'summarize.py')]);save(C/'cpu-submission.json',record);print(json.dumps(record,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='submit':submit()
 elif sys.argv[1]=='task':task(sys.argv[2],int(sys.argv[3]))
