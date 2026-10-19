import time,subprocess,os,traceback
from scope_b_common import *
TARGET='30159'
SUPPS={'30143':('CrI3-B16-long-seed42','16_9'),'30142':('CrI3-B16-long-seed42','44_3'),'30140':('CrI3-B16-long-seed42','57_3')}
def cancel(j):
 # An already completed job needs no cancellation.
 out=subprocess.check_output(['squeue','-h','-j',j,'-o','%T'],text=True).strip()
 if out: subprocess.run(['scancel',j],check=True)
 return bool(out)
try:
 while True:
  try: cert=validate('CrI3-G160-long-seed42','57_3'); break
  except (FileNotFoundError,json.JSONDecodeError): pass
  active=subprocess.check_output(['squeue','-h','-j',TARGET,'-o','%T'],text=True).strip()
  if not active: raise RuntimeError('正式B作业已退出但完整性门禁未通过；禁止生成最终结论')
  time.sleep(10)
 # Persist the successful B gate BEFORE cancelling its enclosing job.
 save(C/'scope-b-primary-block-certificate.json',cert)
 cancelled=cancel(TARGET)
 supplemental=[]
 for job,(m,s) in SUPPS.items():
  try: supplemental.append(validate(m,s))
  except (FileNotFoundError,json.JSONDecodeError):
   did=cancel(job); supplemental.append(dict(model=m,structure=s,validated=False,cancelled=did,reason='补充组未完成；到正式B完成时停止等待'))
 save(C/'scope-b-guard-completion.json',dict(done=True,job_id=os.environ['SLURM_JOB_ID'],target=TARGET,target_cancelled_after_B=cancelled,primary=cert,supplemental=supplemental,extra_k_required=False))
 print('B完整性检查通过；已停止原作业，允许afterok汇总',flush=True)
except BaseException:
 save(C/'scope-b-guard-error.json',dict(traceback=traceback.format_exc()));raise
