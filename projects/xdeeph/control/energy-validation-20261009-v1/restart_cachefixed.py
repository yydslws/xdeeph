import json,shutil,subprocess
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');old=C/'second-batch';new=C/'second-batch-cachefixed';new.mkdir(exist_ok=True)
receipt=json.loads((C/'second-batch-submission.json').read_text());shutil.copy2(old/'train_guard.py',new/'train_guard.py')
subprocess.run(['scancel',*[j['job_id'] for j in receipt['jobs']]],check=True)
result={'cache_node_test':'passed on 03 node with standard pathlib; 8-process lock test passed','superseded_jobs_retained':[j['job_id'] for j in receipt['jobs']],'jobs':[]}
for j in receipt['jobs']:
    src=old/j['name'];dst=new/j['name'];dst.mkdir(exist_ok=True)
    for f in ('preparation.json','dataset_split.json'):shutil.copy2(src/f,dst/f)
    (dst/'config.toml').write_text((src/'config.toml').read_text().replace(str(src),str(dst)))
    script=(src/'submit.sh').read_text().replace(str(src),str(dst)).replace(str(old/'train_guard.py'),str(new/'train_guard.py'))
    script=script.replace('--job-name=prepared-','--job-name=shared-cache-')
    (dst/'submit.sh').write_text(script)
    active=subprocess.check_output(['squeue','-h','-u','lws','-o','%i|%j'],text=True)
    jid=next((line.split('|')[0] for line in active.splitlines() if line.split('|')[1]=='shared-cache-'+j['name']),None)
    if jid is None:jid=subprocess.check_output(['sbatch','--parsable',str(dst/'submit.sh')],text=True).strip()
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    offset=datetime.fromisoformat(j['submitted_at'])
    updated=dict(j,job_id=jid,supersedes=j['job_id'],script=str(dst/'submit.sh'),submitted_at=now.isoformat())
    for k in ('estimated_finish_no_new_compile','estimated_finish_with_compile_allowance'):updated[k]=(datetime.fromisoformat(j[k])+(now-offset)).isoformat()
    result['jobs'].append(updated);(C/'second-batch-cachefixed-submission.json').write_text(json.dumps(result,indent=2)+'\n');print(j['name'],jid,flush=True)
