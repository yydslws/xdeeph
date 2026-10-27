"""Durable afterany closeout; never interpret queue disappearance as completion."""
import sys,json,subprocess,shlex,hashlib
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');C=Path(__file__).resolve().parent
NAMES=['onsite-shift-train-vs-val-20261027-v1','swa-checkpoint-average-20261027-v1','onsite-spin-vector-weighted-20261027-v1']
def load(p):return json.loads(p.read_text())
def summarize():
 lines=['本轮状态按实际结果文件判定，不按作业退出队列推断成功。','']
 for name in NAMES:
  E=R/'experiments'/name;report=E/'report.md'
  summary=report.read_text().split('\n')[0] if report.exists() else '报告尚未生成。'
  lines+=['- '+name+'：'+summary+' 来源：'+str(report)]
 (C/'summary.md').write_text('\n'.join(lines)+'\n')
def inspect_failed(E,success):
 if success:return
 errs=[]
 for file in sorted((E/'logs').glob('*.err')):
  text=file.read_text(errors='replace')
  if 'Traceback' in text or 'error:' in text.lower() or 'CANCELLED' in text:errs.append(dict(path=str(file),tail=text[-4000:]))
 p=E/'control/closeout-incomplete.json';p.write_text(json.dumps(dict(complete=False,errors=errs),indent=2,ensure_ascii=False)+'\n')
 if errs:
  (E/'report.md').write_text('结论：本轮计算未完成，不能给出预设物理判读。\n\n失败记录见 control/closeout-incomplete.json；未用缺失数据拟合或补造区间。\n\n'+ '\n'.join('- '+r['path']+'\n\n```\n'+r['tail']+'\n```' for r in errs)+'\n')

def after_build():
 E=R/'experiments'/NAMES[1];f=E/'control/evaluation-submission.json'
 if f.exists():
  jobs=load(f)['jobs'];script=C/'final.sbatch';script.write_text('#!/bin/bash\nset -euo pipefail\nexec '+shlex.join(['/share/lws/environments/deeph/bin/python','-B',str(C/'finalize.py'),'final'])+'\n')
  cmd=['sbatch','--parsable','--job-name=strategy-round1-closeout','--cpus-per-task=1','--mem=4G','--time=240','--exclude=qdd10nb24a01g1','--dependency=afterany:'+':'.join(map(str,jobs)),'--output='+str(C/'final-%j.out'),'--error='+str(C/'final-%j.err'),str(script)]
  import fcntl
  with (C/'dispatch.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if not (C/'final-submission.json').exists():
    jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];(C/'final-submission.json').write_text(json.dumps(dict(job_id=jid,dependencies=jobs),indent=2)+'\n')
 else:inspect_failed(E,False)
 inspect_failed(R/'experiments'/NAMES[0],(R/'experiments'/NAMES[0]/'verdicts.json').exists())
 inspect_failed(R/'experiments'/NAMES[2],(R/'experiments'/NAMES[2]/'control/pilot-gate.json').exists())
 summarize()
def final():
 E=R/'experiments'/NAMES[1]
 if not (E/'verdicts.json').exists():
  # all numerical dependencies terminated; run deterministic aggregation here as
  # well, so the simultaneous afterok report cannot race this status snapshot.
  cmd=['/share/lws/environments/deeph/bin/python','-B',str(E/'control/evaluate.py'),'report']
  done=subprocess.run(cmd,text=True,capture_output=True);(C/'swa-final-aggregation.log').write_text(done.stdout+done.stderr)
  inspect_failed(E,done.returncode==0)
 for name in NAMES:
  E=R/'experiments'/name;p=E/'control/predeclared.md';sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==load(E/'control/predeclared-sha256.json')['sha256']
 summarize()
if __name__=='__main__':
 if sys.argv[1]=='after-build':after_build()
 else:final()
