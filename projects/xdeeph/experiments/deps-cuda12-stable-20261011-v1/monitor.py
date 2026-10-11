import pathlib,subprocess,time,json
b=pathlib.Path(__file__).resolve().parent
job=(b/'jobid.txt').read_text().strip()
while True:
 state=subprocess.check_output(['squeue','-j',job,'-h','-o','%T %M %N'],text=True).strip()
 log=b/'execution.log';done=[x for x in log.read_text(errors='replace').splitlines() if x.startswith('DONE')] if log.exists() else []
 dirs=list((b/'logs').glob('*/inference.log'))
 latest=max(dirs,key=lambda p:p.stat().st_mtime) if dirs else None
 print(json.dumps({'slurm':state,'completed_T1_T2_jobs':len(done),'last_completed':done[-1] if done else None,'latest_case':latest.parent.name if latest else None,'execution':json.loads((b/'execution.json').read_text()) if (b/'execution.json').exists() else None}),flush=True)
 if not state:break
 time.sleep(45)
