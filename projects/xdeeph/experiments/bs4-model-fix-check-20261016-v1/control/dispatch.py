import os,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from workflow import E,C,PY,load,submit_formal
assert os.environ.get('SLURM_JOB_ID')
p=load(E/'pilot/completion.json')
if p['status']=='passed':submit_formal()
else:subprocess.run([PY,'-B',str(C/'finalize_stopped.py')],check=True)
