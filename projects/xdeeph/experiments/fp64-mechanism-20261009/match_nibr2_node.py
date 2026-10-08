import sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from inference import *
jobs=read(OUT/'scaling-submission.json');audit=[]
for j in jobs:
 if j['material']!='NiBr2':continue
 folder=Path(j['folder']);directory=folder/'job'
 assert not list((directory/'outputs').rglob('hamiltonian_pred.h5')),'Already predicted; refuse duplicate inference'
 subprocess.run(['scancel',j['job_id']],check=True)
 directory.rename(folder/'initial-node-attempt')
 oldout=ROOT/'results/NiBr2/se-taylor-v1-fp64'/j['run_id'];m=read(folder/'manifest.json')
 script=job(directory,'NiBr2',j['run_id'],m['runtime_model'],Path(m['combined_graph']),'NiBr2-mechanism-a2',oldout/'jax-cache','mechanism-a2-NiBr2-'+j['run_id'])
 script.write_text(script.read_text().replace('qdd10nb24a10g1','qdd10nb24a04g1').replace('--cpus-per-task=4','--cpus-per-task=8'))
 jid=submit_script(script);audit.append({'cancelled_job_id':j['job_id'],'new_job_id':jid,'predictions_before_cancel':0,'reason':'Use original NiBr2 A3 GPU hardware and its saved fp64 compilation cache','preserved_initial_attempt':str(folder/'initial-node-attempt')});j['job_id']=jid
save_json(OUT/'scaling-node-adjustment.json',audit);save_json(OUT/'scaling-submission.json',jobs);print(audit)
