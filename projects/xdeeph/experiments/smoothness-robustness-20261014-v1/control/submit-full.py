from workflow import *
models=load(C/'models.json');scans=load(C/'scans.json');edges=load(C/'edge-selection.json');pilots={mat:load(E/'pilot'/f'pilot-{mat}'/'completion.json') for mat in ['CrI3','NiBr2']}
assert all(load(E/'pilot'/f'pilot-{mat}'/'pilot-check.json')['passed'] for mat in pilots)
assert not (C/'full-submission.json').exists()
harmonics=sum(v['bytes_per_point']*180*4/2 for key,v in edges.items() if not key.endswith(':0'))
onsite=0
for mat,ds in scans.items():
 for si,d in enumerate(ds):
  v=next(v for v in edges[f'{mat}:{si+1}']['selected'] if v['edge_type']=='onsite');onsite+=4*360*np.prod(v['shape'])*16
# ZIP overhead plus all curves, receipts, protected-file hashes, summary and publication outputs.
upper=int(harmonics+onsite+256*2**20)
est=load(C/'space-estimate.json');est.update(harmonic_fp64_bytes=int(harmonics),onsite_complex128_bytes=int(onsite),statistics_logs_figures_reserve_bytes=256*2**20,share_upper_bytes=upper,local_reserve_bytes=math.ceil(max(p['local_peak_bytes']*360/3 for p in pilots.values())*1.5),local_reserve_definition='Pilot measured full peak conservatively scaled 3 to 360 points, plus 50%; no shared caches or foreign scratch removed',full_hamiltonian_on_share_bytes=0,precision='N3 fp64 bs1 float64 magmom complex128',harmonic_storage='One fp64 quadrature amplitude per complex matrix element per order; real and imaginary powers combined, not downcast')
timeinfo={}
for mat,p in pilots.items():
 times=sorted(r['finished'] for r in p['point_timings']);gaps=np.diff(times);warm=float(max(gaps));conservative=p['inference_and_extraction_seconds']*120
 timeinfo[mat]=dict(pilot_wall_seconds=p['elapsed_seconds'],steady_point_seconds=gaps.tolist(),point_seconds_including_initialization=p['inference_and_extraction_seconds']/3,estimated_360_seconds_including_one_initialization=p['inference_and_extraction_seconds']+357*warm,conservative_360_seconds=conservative,local_peak_bytes=p['local_peak_bytes'])
 # Including the whole pilot startup for every point is deliberately conservative.
 assert conservative<=10*3600,('split_into_two_180_required',mat,timeinfo[mat])
est['time_estimates']=timeinfo;save(C/'space-estimate.json',est)
print('SHARE_UPPER_GiB',upper/2**30,'LOCAL_RESERVE_GiB',est['local_reserve_bytes']/2**30,'TIMES',timeinfo,flush=True)
if upper>5*2**30:
 save(C/'submission-stopped.json',dict(reason='share_upper_exceeds_5_GiB',estimated_bytes=upper));raise SystemExit('STOP: >5 GiB')
# Only relocate the four files created by this experiment's pilot jobs.
for mat,job in zip(['CrI3','NiBr2'],load(C/'pilot-submission.json')['jobs']):
 for ext in ['out','err']:
  src=Path(f'/share/lws/slurm/robustness-pilot-{mat}-{job}.{ext}');target=C/f'pilot-{mat}-{job}.{ext}'
  if src.exists():src.rename(target)
job=submit('scan',f'/share/lws/environments/deeph-xlafix/bin/python {C}/workflow.py run "$SLURM_ARRAY_TASK_ID"',array='0-31')
final=submit('summary',f'/share/lws/environments/deeph-xlafix/bin/python {C}/finalize.py',dependency=job)
save(C/'full-submission.json',dict(job=job,summary_job=final,tasks=32,cores=4,memory='16G',time='12:00:00',cpu_only=True,gpu_requested=False,throttle=None,share_upper_bytes=upper,time_estimates=timeinfo))
report='扫描结构和原子见 scan-definition.md（编号从0开始），新平面两种材料都用c轴，无b轴回退。pilot 0、1、90度onsite、跳跃及NiBr2能带能量全部最大差0。\n'+json.dumps(dict(jobs=[job,final],space_upper_GiB=upper/2**30,local_reserve_GiB=est['local_reserve_bytes']/2**30,time_estimates=timeinfo),ensure_ascii=False,indent=2)+'\n'
(E/'first-report.md').write_text(report);print(report,flush=True)
