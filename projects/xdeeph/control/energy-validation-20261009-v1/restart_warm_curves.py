import json,shutil,subprocess,shlex
from pathlib import Path
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');p=json.loads((C/'energy-submission.json').read_text());analyses=json.loads((C/'circle-analysis-submission.json').read_text());changed=[]
for m in p['models']:
 old=Path(m['jobs']['circle']['directory'])
 if (old.parent/'summary.json').exists():continue
 assert not list((old/'outputs').rglob('hamiltonian_pred.h5')), 'Do not repeat a generated prediction'
 changed.append(m)
assert len(changed)==10
subprocess.run(['scancel',*[m['jobs']['circle']['job_id'] for m in changed]],check=True)
subprocess.run(['scancel',*[r['job_id'] for r in analyses if r['run_id'] in {m['run_id'] for m in changed}]],check=True)
for m in changed:
 previous=dict(m['jobs']['circle']);old=Path(previous['directory']);new=old.parent/'job-cachewarm';new.mkdir()
 (new/'inputs').mkdir();(new/'inputs/graph').symlink_to(Path(p['circle_graph']).parent,target_is_directory=True)
 (new/'config.toml').write_text((old/'config.toml').read_text().replace(str(old),str(new)))
 script=(old/'submit.sh').read_text().replace(str(old),str(new)).replace('--job-name=energy-circle-','--job-name=energy-warm-circle-')
 (new/'submit.sh').write_text(script)
 jid=subprocess.check_output(['sbatch','--parsable',str(new/'submit.sh')],text=True).strip()
 m['jobs']['circle']={'directory':str(new),'script':str(new/'submit.sh'),'job_id':jid,'initial_attempt_preserved':previous,'initial_attempt_predictions':0}
 dest=old.parent/'analysis-cachewarm';dest.mkdir();original=next(r for r in analyses if r['run_id']==m['run_id'])
 text=Path(original['script']).read_text().replace(str(Path(original['script']).parent),str(dest)).replace('--job-name=energy-spectra-','--job-name=energy-warm-spectra-')
 (dest/'submit.sh').write_text(text)
 aid=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+jid,str(dest/'submit.sh')],text=True).strip()
 m['jobs']['circle_analysis']={'directory':str(dest),'job_id':aid,'script':str(dest/'submit.sh')}
 (C/'energy-submission-cachewarm.json').write_text(json.dumps(p,indent=2)+'\n');print(m['label'],jid,aid,flush=True)
shutil.copy2(C/'energy-plan.json',C/'energy-plan-initial.json')
(C/'energy-plan.json').write_text(json.dumps(p,indent=2)+'\n')
