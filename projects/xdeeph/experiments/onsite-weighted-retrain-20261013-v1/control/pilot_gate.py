from lib import *
v=load(E/'control/pilot-comparison.json');assert v['done'] and v['pilot_agrees'] and abs(v['J_ratio']-.72411149)<1e-7
p=E/'pilot/pilot-original-best-reduced'
r=load(p/'receipt.json');assert r['status']=='done' and r['source_unchanged'] and r['scratch_deleted']
for f in r['statistics']:assert sha(f['path'])==f['sha256'] and Path(f['path']).stat().st_size==f['bytes']
save(E/'control/pilot-gate.json',dict(done=True,job_id=os.environ.get('SLURM_JOB_ID'),J_ratio=v['J_ratio'],historical_reduction_job=20560,reason='Completed reduction job has expired from Slurm controller; verify its completed stats-only receipt before new afterok dependencies'))
print('pilot completed receipt verified',v['J_ratio'])
