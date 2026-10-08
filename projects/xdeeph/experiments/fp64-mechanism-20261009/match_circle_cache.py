from pathlib import Path
import sys,subprocess
sys.path.insert(0,str(Path(__file__).parent));from inference import *
folder=OUT/'crossing';directory=folder/'job';receipt=read(OUT/'crossing-submission.json');base=read(folder/'manifest.json')
assert not list((directory/'outputs').rglob('hamiltonian_pred.h5')),'Refuse duplicate inference'
subprocess.run(['scancel',receipt['job_id']],check=True)
directory.rename(folder/'initial-node-attempt')
source=ROOT/'results/NiBr2/s2-jitter-n3-fp64-v1'/jitter.MODEL/'256/jax-cache'
script=job(directory,'NiBr2',jitter.MODEL,base['source']['runtime_model_path'],Path(base['graph']),'NiBr2-perpendicular-crossing',source,'mechanism-perpendicular-crossing')
script.write_text(script.read_text().replace('qdd10nb24a04g1','qdd10nb24a10g1').replace('--cpus-per-task=8','--cpus-per-task=4'))
jid=submit_script(script);save_json(OUT/'crossing-node-adjustment.json',{'cancelled_job_id':receipt['job_id'],'new_job_id':jid,'predictions_before_cancel':0,'cache_source':str(source),'reason':'Match retained fp64 first-circle graph geometry and its compiled GPU architecture','initial_attempt_preserved':True});save_json(OUT/'crossing-submission.json',{'job_id':jid,'states':1616});print(jid)
