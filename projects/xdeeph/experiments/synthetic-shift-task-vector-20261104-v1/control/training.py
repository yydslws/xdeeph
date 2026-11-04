from common_local import *
import sys,shutil,tomllib

def configure(task,idx):
 import re
 label=load(C/('label-check-'+task+'.json'));assert label['passed']; graph=Path(label['graph'])
 root=E/'training'/task/f'lr{idx}';root.mkdir(parents=True,exist_ok=True)
 inputs=E/'labels'/task
 initial=E/'initialization'/task
 if not initial.exists():
  shutil.copytree(R/'experiments/finetune-drift-calibration-20261104-v1/initialization/epoch1246',initial)
  p=initial/'model/train.toml';s=p.read_text();old='/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control/training/inputs';s=s.replace(old,str(inputs));p.write_text(s)
  # Exact checkpoint copies; only the private metadata paths may change.
  checks={}
  for typ in ['params','states']:
   src=SRC/'model'/typ/'latest.pytree/epoch_1246'
   for p in src.rglob('*'):
    if p.is_file():
     q=initial/'model'/typ/'latest.pytree/epoch_1246'/p.relative_to(src);checks[str(p)]=dict(source=sha(p),copy=sha(q));assert checks[str(p)]['source']==checks[str(p)]['copy']
  save(initial/'copy-check.json',checks)
 template=(R/'experiments/finetune-drift-calibration-20261104-v1/training/lr1/config-cached.toml').read_text()
 template=template.replace('/share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/training/lr1/inputs',str(inputs)).replace('/share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/training/lr1/outputs-cached',str(root/'outputs')).replace('/share/lws/projects/xdeeph/experiments/finetune-drift-calibration-20261104-v1/initialization/epoch1246',str(initial))
 peak=tomllib.loads((SRC/'model/train.toml').read_text())['process']['train']['optimizer']['init_learning_rate'];lr=peak*[.01,.03,.10][idx]
 template=re.sub(r'init_learning_rate = [^\n]+','init_learning_rate = '+repr(lr),template).replace('max_epoch = 20','max_epoch = 50').replace('latest_interval = 5','latest_interval = 10')
 (root/'config.toml').write_text(template);save(root/'plan.json',dict(task=task,idx=idx,lr=lr,initial=str(initial),graph=str(graph),max_epoch=50))
 return root

def launch(task,idx):
 root=configure(task,idx);j=submit(f'syn-train-{task}-{idx}','training.py',['run',task,idx],gpu=True,hours=12,cpus=16)
 save(root/'job.json',dict(job_id=j))
 a=submit(f'syn-live-assess-{task}-{idx}','workflow.py',['assess_live',task,idx],hours=24,mem='24G',cpus=4)
 save(root/'live-assessment-job.json',dict(job_id=a))
 save(C/'status.json',dict(status='training',task=task,lr_index=idx,job_id=j));return j

def run(task,idx):
 root=E/'training'/task/f'lr{idx}';assert (C/'predeclared.md').exists()
 cmd=['/share/lws/environments/deeph-xlafix/bin/deeph','train',str(root/'config.toml')]
 rc=subprocess.call(cmd);save(root/'exit.json',dict(returncode=rc,job_id=os.environ['SLURM_JOB_ID']))
 if rc:raise RuntimeError('Technical training failure; inspect generated logs and repair engineering only')
 # The live assessor waits for each saved checkpoint and handles first-fit stopping.
 print('Native training completed; live assessor owns selection',flush=True)
if __name__=='__main__':
 if sys.argv[1]=='run':run(sys.argv[2],int(sys.argv[3]))
 elif sys.argv[1]=='launch':launch(sys.argv[2],int(sys.argv[3]))
 else:raise ValueError(sys.argv)
