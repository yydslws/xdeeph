"""Validate actual native runs and dispatch only requested validation measurements."""
from pathlib import Path
import os,sys,json,re,tomllib,hashlib,subprocess
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
sys.path.insert(0,str(R/'experiments/weight-interpolation-radius-20261104-v1/control'))
from submission import submit

def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def main():
 manifest=json.loads((C/'manifest.json').read_text());models=[];gates=[];base=tomllib.loads(Path(manifest['source_record']).joinpath('model/train.toml').read_text());split=Path(manifest['source_record'])/'dataset_split.json'
 for r in manifest['runs']:
  d=Path(r['directory']);outs=[p for p in (d/'outputs-cached').glob('*') if (p/'model/train.toml').exists()];assert len(outs)==1,(r,'unexpected completed/partial model outputs')
  out=outs[0];s=(out/'deepx.log').read_text();matches=re.findall(r'\[train\] Epoch (\d+) .*?Val-Loss ([\deE.+-]+).*?Scale ([\deE.+-]+)',s)
  assert len(matches)==20,(r,len(matches),'expected exactly20 new epochs')
  eps=[int(e) for e,_,_ in matches];assert eps==list(range(eps[0],eps[0]+20));v=float(matches[0][1]);passed=2.916450e-6<=v<=2.916450e-4 and 'applying new optimizer' in s and 'loading the `latest` model' in s
  gate=dict(multiplier=r['multiplier'],passed=passed,first_logged_epoch=eps[0],first_val_loss=v,reference_val_loss=2.916450e-5,random_epoch1_val_loss=.2047593,output=str(out));gates.append(gate);save(C/'loading-gates.json',gates);assert passed,('loading gate failed',gate)
  assert all(float(scale)==1. for _,_,scale in matches),'LR must remain constant'
  effective=tomllib.loads((out/'model/train.toml').read_text());assert effective['data']['dataloader']==base['data']['dataloader'];assert json.loads((out/'dataset_split.json').read_text())==json.loads(split.read_text())
  assert effective['process']['train']['continued']['new_optimizer'];assert effective['process']['train']['optimizer']['init_learning_rate']==r['lr']
  for t in [5,10,15,20]:
   epoch=eps[0]-1+t;path=out/'model/params/latest.pytree'/f'epoch_{epoch}'/'default';assert path.exists(),(r,t,epoch,'required checkpoint missing')
   models.append(dict(id=f"lr{r['multiplier']}-epoch{t:02d}",multiplier=r['multiplier'],lr=r['lr'],new_epoch=t,source_model=str(out/'model'),kind='latest',epoch=epoch,split=str(out/'dataset_split.json'),material='NiBr2',dataloader=base['data']['dataloader'],alpha=.5,direct_checkpoint=True))
 save(C/'models.json',models)
 # State counters must show a fresh optimization history. No package hooks.
 jobs=[submit(E,'ft-distance','verify_states_distance.py',mem='16G',cpus=4,hours=2)]
 for i,m in enumerate(models):jobs.append(submit(E,f'ft-mae-{i}','evaluate.py',[i],array='6-7',dep=[jobs[0]],mem='16G',cpus=4,hours=12))
 final=submit(E,'ft-final','reporting.py',dep=jobs,dep_type='afterany',mem='8G',cpus=1,hours=2)
 save(C/'evaluation-submission.json',dict(jobs=jobs,report_job=final));save(C/'status.json',dict(status='evaluating',report_job=final,jobs=jobs))
if __name__=='__main__':
 try:main()
 except Exception as exc:
  save(C/'status.json',dict(status='stopped_training_validation_error',error=repr(exc)));(E/'report.md').write_text('原生配置支持已有权重初始化与新优化器；本次实测/漂移标定未完成，不能列出 <4.04% 的组合。\n\n训练完整性检查停止：'+repr(exc)+'\n\n详见 control/loading-gates.json（若已生成）、control/status.json 与 logs/。没有填补未测量结果。\n');raise
