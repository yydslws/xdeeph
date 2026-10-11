from pathlib import Path
import sys,json,subprocess,shutil,tempfile,time,os
sys.argv.append('--resume-missing')
import run as r
fs=json.loads(subprocess.check_output(['findmnt','-J','-T','/tmp','-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
share=json.loads(subprocess.check_output(['findmnt','-J','-T','/share','-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
assert fs['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and fs['source']!=share['source']
assert shutil.disk_usage('/tmp').free>60*2**30
r.S=Path(tempfile.mkdtemp(prefix='deps-cuda12-stable-resume-',dir='/tmp'))
r.save(r.B/'scratch-resume.json',dict(path=str(r.S),filesystem=fs,node=os.uname().nodename,job_id=os.getenv('SLURM_JOB_ID')))
try:
 r.bs1();r.bs4();r.save(r.B/'execution.json',dict(done=True,finished=time.time(),resumed_missing_only=True))
except Exception as e:
 r.save(r.B/'execution.json',dict(done=False,error=repr(e),finished=time.time()));raise
