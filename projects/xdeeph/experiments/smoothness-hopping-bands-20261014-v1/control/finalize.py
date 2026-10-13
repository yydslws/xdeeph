from workflow import *
def collect_pilot_logs():
 jobs=load(C/'pilot-submission.json')['jobs']
 for mat,j in zip(['CrI3','NiBr2'],jobs):
  for ext in ['out','err']:
   p=Path(f'/share/lws/slurm/hopping-bands-pilot-{mat}-{j}.{ext}')
   if p.exists():
    # Slurm's site submission filter overrode pilot SBATCH directives. Only after the jobs finish,
    # move these exact task-created logs into the requested experiment; no other file is touched.
    q=C/f'pilot-{mat}-{j}.{ext}';shutil.copy2(p,q);assert st.sha(p)==st.sha(q);p.unlink()
if __name__=='__main__':
 collect_pilot_logs()
 job=submit('analysis',f'/share/lws/environments/deeph-xlafix/bin/python {C}/analyze.py',dependency=load(C/'full-submission.json')['job']);save(C/'analysis-submission.json',dict(job=job,dependency=load(C/'full-submission.json')['job'],cores=4,mem='16G',gpu_requested=False));print(job)
