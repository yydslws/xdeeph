import sys,os,socket,json,shutil,subprocess
from pathlib import Path
C=Path(__file__).resolve().parent
p=Path('/share/lws/environments/deeph-xlafix/bin/python');assert p.is_file()
assert (C/'models.json').is_file()
result=dict(node=socket.gethostname(),job=os.environ['SLURM_JOB_ID'],tmp_free_bytes=shutil.disk_usage('/tmp').free,tmp_fs=json.loads(subprocess.check_output(['findmnt','-J','-T','/tmp','-o','TARGET,SOURCE,FSTYPE'])),ok=True)
(C/('node-probe-'+result['node']+'.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
