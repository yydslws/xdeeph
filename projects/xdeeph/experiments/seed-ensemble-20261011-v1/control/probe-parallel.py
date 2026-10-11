import json,shutil,subprocess,socket,os
from pathlib import Path
D=Path('/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control')
def fs(p):return json.loads(subprocess.check_output(['findmnt','-J','-T',p,'-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
a=dict(node=socket.gethostname(),tmp=fs('/tmp'),share=fs('/share'),free_bytes=shutil.disk_usage('/tmp').free,cpu_model=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),''),job=os.environ.get('SLURM_JOB_ID'))
a['local_ok']=a['tmp']['fstype'] in ['ext4','xfs','btrfs','ext3','ext2'] and a['tmp']['source']!=a['share']['source'];a['slots']=min(4,max(0,int((a['free_bytes']-4*2**30)//(22*2**30)))) if a['local_ok'] else 0
(D/('parallel-probe-'+a['node']+'.json')).write_text(json.dumps(a,indent=2)+'\n');print(json.dumps(a))
