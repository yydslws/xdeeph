"""Only assemble reports/manifests from this experiment's completed CPU jobs."""
from pathlib import Path
import json, hashlib, os, datetime, re
O=Path(__file__).resolve().parent
def read(name): return json.loads((O/name).read_text())
assert read('sha256-before.json')==read('sha256-after.json')==read('sha256-final.json')
assert read('protection-verification.json')['unchanged']
jobs=[]
for jid,kind,err in [(22890,'network_pilot','cri3-bilayer-stageA-pilot-22890.err'),(22892,'inventory_pilot','cri3-bilayer-inventory-pilot-22892.err'),(22893,'network_confirm','link-confirm-22893.err'),(22894,'final_protection','verify-22894.err')]:
 status=(O/f'slurm-{jid}.txt').read_text()
 assert 'JobState=COMPLETED' in status and 'ExitCode=0:0' in status
 usage=(O/err).read_text()
 jobs.append({'job_id':jid,'kind':kind,'node':'qdd10nb24a09g1','state':'COMPLETED','exit_code':'0:0','requested_gpus':0,'requested_cpus':1,'requested_memory_mib':{22890:512,22892:512,22893:35,22894:109}[jid],'max_rss_kib':int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',usage).group(1)),'process_wall_seconds':{22890:1.56,22892:14.03,22893:0.65,22894:6.47}[jid],'slurm_runtime':re.search(r'RunTime=(\S+)',status).group(1),'evidence':f'slurm-{jid}.txt'})
manifest={str(p.relative_to(O)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(O.rglob('*')) if p.is_file() and p.name not in {'completion.json','artifacts-sha256.json'}}
(O/'artifacts-sha256.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
st=os.statvfs('/share')
result={'schema_version':1,'status':'stage_a_finished_link_invalid','overall_goal_completed':False,'stopped_after':'stage_a','confirm_over_20gib':False,'timestamp':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'jobs':jobs,'job_process_seconds_sum':sum(j['process_wall_seconds'] for j in jobs),'max_rss_kib':max(j['max_rss_kib'] for j in jobs),'new_dataset_structures':0,'raw_structure_samples_retained':0,'raw_scratch_peak_bytes':0,'archive_downloaded':False,'crc32_verification':'not_run_no_accessible_zip','training':'not_started','test_mae':'not_measured','training_curve':'not_generated_no_training','sha256':{'protected_files':44,'unchanged':True,'before':'sha256-before.json','intermediate':'sha256-after.json','after':'sha256-final.json','artifacts':'artifacts-sha256.json','baseline_timing_limitation':'Lightweight preliminary text reads preceded the baseline; graph and model payload reads followed it.'},'space':{'share_available_bytes_at_finalize':st.f_bavail*st.f_frsize,'new_logical_bytes':0,'new_allocated_bytes':0,'peak_experiment_allocated_bytes':0,'peak_scope':'experiment files plus directory metadata; monotonic accumulation, no dataset downloads or graph scratch; global /share fluctuations are not attributed to this task','graph_fp32_gib_formula':'22.405618273482027 * r','graph_fp64_nominal_gib_formula':'44.811236546964054 * r','r':'unknown: bilayer mean blocks / 1016','checkpoint_fp64_nominal_gib_per_snapshot':0.33397902362048626,'total_added_bytes_estimate':None,'space_1_5x_gate_passed':False},'limitations':['Source URL returns HTTP 200 HTML saying Link does not exist; ZIP filename, length, Range support and directory unverified.','fp64 conflicts with actual fp32 G160-short reference; no training config written.','Initial two CPU jobs inherited external SBATCH log paths; only their four newly generated logs were relocated into this experiment.','sacct database unavailable; measured RSS comes from /usr/bin/time -v.'],'pending_stages':['valid_link_and_zip_audit','stage_b','stage_c','stage_d']}
def emit(): (O/'completion.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
emit()
for _ in range(5):
 files=[p for p in O.rglob('*') if p.is_file()]
 dirs=[O]+[p for p in O.rglob('*') if p.is_dir()]
 result['space']['new_logical_bytes']=sum(p.stat().st_size for p in files)
 result['space']['new_allocated_bytes']=sum(p.stat().st_blocks*512 for p in files+dirs)
 result['space']['peak_experiment_allocated_bytes']=result['space']['new_allocated_bytes']
 emit()
print(json.dumps({'status':result['status'],'space':result['space'],'sha256_unchanged':True},indent=2,ensure_ascii=False))
