from onsite_lib import *
import subprocess,collections,shutil
models=load(E/'models.json');pres=load(E/'preservation-check.json')['files'];tasks=[]
for i,m in enumerate(models):
 r=load(E/'models'/m['id']/'receipt.json');err=(E/'control'/f'inference-20066-{i}.err').read_text();log=(E/'control'/f'inference-20066-{i}.log').read_text()
 tasks.append(dict(task=f'20066_{i}',model=m['id'],node=r['hostname'],physical_job_id=r['environment']['SLURM_JOB_ID'],scratch=r['scratch'],initial_filesystem=r['filesystem'],complete_log=log,complete_traceback=err,exception=err.strip().splitlines()[-1],read_file=str(R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz'),read_member='label.npy (task 6: magmom.npy); structure member index not recorded by traceback',code=['worker.py:66 extract -> worker.py:39 read_prediction -> inputs.py:108 archive.read','task 6: worker.py:82 geometry_features -> worker.py:44 geometry_features -> inputs.py:108'],no_space_in_log='No space left on device' in err+log,no_space_in_inference_log='No space left on device' in r.get('inference_log',''),raw_files=len(r['raw']),raw_bytes=sum(x['bytes'] for x in r['raw'])))
counts=collections.Counter(t['node'] for t in tasks)
for t in tasks:t['same_node_tasks']=counts[t['node']]
d=dict(tasks=tasks,node_counts=dict(counts),hypotheses={},input_hashes={},preservation_file=str(E/'preservation-check.json'),accounting_limitation='sacct database unavailable; completed scontrol job purged; node/physical ID from contemporaneous receipts')
save(E/'control/inference-failure-diagnosis.json',d)
for p,rec in pres.items():
 path=Path(p);actual=sha(path) if path.is_file() else None;expected=rec['start_sha256'];d['input_hashes'][p]=dict(expected=expected,actual=actual,matches=actual==expected)
save(E/'control/inference-failure-diagnosis.json',d)
rows=list(csv.DictReader((R/'control/cleanup/raw-output-deletion-20261012.csv').open()));paths=set(pres);overlap=[r for r in rows if r['path'] in paths or r['path'].startswith(str(E)+'/')]
d['deletion_manifest']=dict(path=str(R/'control/cleanup/raw-output-deletion-20261012.csv'),rows=len(rows),input_or_experiment_overlap=overlap)
d['hypotheses']['b_input_changed_or_deleted']=dict(answer='否' if all(v['matches'] for v in d['input_hashes'].values()) and not overlap else '是',evidence=f'{len(pres)} preservation SHA256 checked; see input_hashes and deletion_manifest')
d['hypotheses']['c_npz_write_read_overlap']=dict(answer='否',evidence='list(pool.map(extract,...)) completes and pool context joins before main reads onsite NPZ; second corrected_one pool starts only afterwards. All failures originate in read-only source graph, not onsite NPZ.')
save(E/'control/inference-failure-diagnosis.json',d)
print('hash check',len(pres),'mismatches',[p for p,v in d['input_hashes'].items() if not v['matches']],flush=True)
for node in counts:
 ts=[t for t in tasks if t['node']==node]
 cmd=['srun','--partition=gpu','--nodelist='+node,'--ntasks=1','--cpus-per-task=1','--mem=256M','--time=00:05:00','--job-name=ni3d-diagnosis','--immediate=30','/bin/bash','-c','df -B1 /tmp; du -s -B1 '+' '.join(t['scratch'] for t in ts)]
 out=subprocess.run(cmd,text=True,capture_output=True);d.setdefault('node_local_evidence',{})[node]=dict(command=cmd,exit_code=out.returncode,stdout=out.stdout,stderr=out.stderr);print(node,out.stdout,flush=True)
 for line in out.stdout.splitlines():
  fields=line.split()
  if len(fields)==2 and fields[0].isdigit():
   for t in ts:
    if t['scratch']==fields[1]:t['scratch_allocated_bytes']=int(fields[0])
d['hypotheses']['a_local_disk_full']=dict(answer='否',evidence='All 7 inference stages succeeded (300 raw H5 per task); no ENOSPC in controller/inference logs. Initial node-local free space 115–138 GiB, actual filesystem ~434 GiB (not 84 GiB); node counts 1/2/4; current sizes and df captured. Historical peak df unavailable, but failing read is shared read-only source ZIP.')
d['hypotheses']['d_other']=dict(answer='是',evidence='G[z] opened by parent init before ProcessPoolExecutor fork. Fork children inherit same OS open file description/offset, while ZipFile locks are process-local. Concurrent seek/read causes incorrect header/decompression. Serial scientific validation uses no pool and passes. Need controlled reproduction and per-process reopen verification.')
save(E/'control/inference-failure-diagnosis.json',d)
