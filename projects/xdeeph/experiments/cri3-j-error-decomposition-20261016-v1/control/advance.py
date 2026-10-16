from workflow import *
PYTHON='/share/lws/environments/deeph-xlafix/bin/python'
def batch(name,command,cpus=8,mem=32768,minutes=240,dep=None,array=None):
 s=(C/'check-pilot.sbatch').read_text().replace('cri3-jerr-check-pilot',name).replace('--cpus-per-task=8',f'--cpus-per-task={cpus}').replace('--mem=32G',f'--mem={mem}M').replace('--time=04:00:00',f'--time={minutes//60:02}:{minutes%60:02}:00')
 a=s.index('exec >');b=s.index('\n',a);s=s[:a]+f'exec >"{C}/{name}-${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID:-main}}.out" 2>"{C}/{name}-${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID:-main}}.err"'+s[b:];s=s[:s.index('/usr/bin/time -v')]+f'/usr/bin/time -v {PYTHON} -B {C}/{command}\n';p=C/(name+'.sbatch');p.write_text(s);cmd=['sbatch','--parsable']
 if dep:cmd+=['--dependency=afterok:'+dep]
 if array:cmd+=['--array='+array]
 cmd.append(str(p));job=subprocess.check_output(cmd,text=True).strip();save(C/f'submit-{name}-{job}.json',dict(job_id=job,command=command,cpus=cpus,memory_MiB=mem,time_minutes=minutes,dependency=dep,array=array,concurrency_cap=None));return job

def formal(mode):
 models=load(C/'models.json');resources={};tasks=[];groups=load(C/'heldout-groups.json')
 for m in models:
  source=m['id'];rp=E/('pilot-'+mode)/source/'receipt.json'
  if rp.exists():r=load(rp)
  elif mode=='replace' and '--direct-full' in sys.argv:
   observed=[load(p) for p in (E/'pilot-replace').glob('*/receipt.json') if load(p)['passed']];assert observed
   r=dict(passed=True,job_id=observed[0]['job_id'],elapsed_seconds=max(a['elapsed_seconds'] for a in observed),peak_RSS_bytes=max(a['peak_RSS_bytes'] for a in observed),peak_scratch_bytes=max(a['peak_scratch_bytes'] for a in observed))
  else:raise RuntimeError('missing pilot receipt: '+str(rp))
  assert r['passed'];resources[source]=dict(cpus=12,memory_MiB=math.ceil(r['peak_RSS_bytes']*1.5/2**20),time_minutes=max(1,math.ceil(r['elapsed_seconds']*1.5/60)),scratch_reserve_bytes=math.ceil(r['peak_scratch_bytes']*1.5),scale=1.5,pilot_job=r['job_id'])
  flat=[a for items in groups.values() for a in items];chunk=load(C/'pilot-group.json')['structures']
  for i in range(0,len(flat),chunk):tasks.append(dict(index=len(tasks),source=source,group='chunk-'+str(i//chunk),items=flat[i:i+chunk]))
 save(C/(mode+'-tasks.json'),tasks);save(C/(mode+'-resources.json'),resources);jobs=[]
 for mi,m in enumerate(models):
  rr=resources[m['id']];ix=[a['index'] for a in tasks if a['source']==m['id']];jobs.append(batch(f'cjerr-{mode}-{mi}',f'workflow.py array {mode}',rr['cpus'],rr['memory_MiB'],rr['time_minutes'],array=f'{min(ix)}-{max(ix)}'))
 batch('cjerr-'+mode+'-collect',f'advance.py collected {mode}',dep=':'.join(jobs))
def merged(mode,name):
 out=[]
 for t in load(C/(mode+'-tasks.json')):
  dest=E/mode/str(t['index']);r=load(dest/'receipt.json');assert r['passed'],(mode,t,r)
  p=dest/name
  if p.exists():out+=csvread(p)
 return out

def check_collect():
 rr=merged('check','consistency.csv');csvout(E/'consistency.csv',rr);summary=[];ref=csvread(A/'mae-variants.csv')
 for m in load(C/'models.json'):
  rows=[r for r in rr if r['source']==m['id'] and r['reference_MAE_meV']!=''];assert rows,(m['id'],'no common test structures');value=np.mean([float(r['MAE_meV']) for r in rows]);old=np.mean([float(r['reference_MAE_meV']) for r in rows]);published=next(float(r['MAE_meV']) for r in ref if r['model']==m['id'] and r['algorithm']=='a_valid_complex' and r['aggregation']=='structure_mean');assert len(rows)!=196 or abs(value-published)<1e-7;diff=abs(value-old);assert diff<1e-7,(m['id'],value,old);summary.append(dict(source=m['id'],test_structures=len(rows),new_MAE_meV=float(value),reference_MAE_meV=old,absolute_difference_meV=float(diff),max_per_structure_difference_meV=max(float(r['absolute_difference_meV']) for r in rows),passed=True))
 save(C/'consistency-summary.json',dict(passed=True,rows=summary,interpretation='a_valid_complex reproduced; original 392-structure J workflow unchanged'))
 batch('cjerr-decomp-pilot','workflow.py pilot decomp');
 # Submit continuation only once pilot job ID is known from last submission receipt.
 latest=max((C).glob('submit-cjerr-decomp-pilot-*.json'),key=lambda p:p.stat().st_mtime);job=load(latest)['job_id'];batch('cjerr-decomp-advance','advance.py formal decomp',dep=job)

def regress(values,ids,nboot=1000):
 with np.load(C/'features.npz') as a:allids=list(map(str,a['ids']));X=a['X'][[allids.index(s) for s in ids]];groups=np.array([s.split('_')[0] for s in ids])
 y=np.asarray(values,dtype=float)*1000
 if y.ndim==1:y=y[:,None]
 xc=X.copy();yc=y.copy();gs=np.unique(groups)
 for g in gs:
  mask=groups==g;xc[mask]-=xc[mask].mean(axis=0);yc[mask]-=yc[mask].mean(axis=0)
 assert np.linalg.matrix_rank(xc)==4
 coef=np.linalg.lstsq(xc,yc,rcond=None)[0];res=yc-xc@coef;rmse=np.sqrt(np.mean(res**2,axis=0));sst=np.sum(yc**2,axis=0);r2=1-np.sum(res**2,axis=0)/np.maximum(sst,1e-30)
 grams=np.array([xc[groups==g].T@xc[groups==g] for g in gs]);rhs=np.array([xc[groups==g].T@yc[groups==g] for g in gs]);draws=np.random.default_rng(20261016).multinomial(len(gs),np.full(len(gs),1/len(gs)),size=nboot);G=np.einsum('bg,gij->bij',draws,grams);B=np.einsum('bg,gij->bij',draws,rhs);boot=np.array([np.linalg.lstsq(g,b,rcond=None)[0] for g,b in zip(G,B)]);return coef,boot,rmse,r2

def decomp_collect():
 bins=merged('decomp','bins.csv');cl=merged('decomp','closure.csv');csvout(E/'bin-contributions.csv',bins);csvout(E/'closure.csv',cl);fits=[];summary=[];selection={};rankings={}
 for m in load(C/'models.json'):
  source=m['id'];score={}
  for kind in ['all_occupied','valence']:
   cc=[r for r in cl if r['source']==source and r['band_range']==kind];ids=sorted(r['structure_id'] for r in cc);lookup={r['structure_id']:r for r in cc};names=sorted({r['bin'] for r in bins if r['source']==source and r['band_range']==kind});bv={(r['structure_id'],r['bin']):float(r['contribution_eV']) for r in bins if r['source']==source and r['band_range']==kind};y=np.array([[bv[(sid,n)] for n in names]+[float(lookup[sid]['exact_error_eV']),float(lookup[sid]['first_order_sum_eV']),float(lookup[sid]['DFT_energy_eV']),float(lookup[sid]['model_energy_eV'])] for sid in ids]);labels=names+['exact_error','first_order_total','DFT','model'];coef,boot,rmse,r2=regress(y,ids)
   for j,name in enumerate(labels):
    for z,co in enumerate(['J1','J2','J3','K']):
     lo,hi=np.percentile(boot[:,z,j],[2.5,97.5]);fits.append(dict(source=source,band_range=kind,bin=name,coefficient=co,value_meV=float(coef[z,j]),ci95_low_meV=float(lo),ci95_high_meV=float(hi),residual_RMSE_meV=float(rmse[j]),R2_within_geometry=float(r2[j]),structures=len(ids),bootstrap_replicates=1000))
    if name in names:score[name]=score.get(name,0)+abs(float(coef[0,j]))
   exact=y[:,-4];linear=y[:,-3];groups=np.array([sid.split('_')[0] for sid in ids]);ex=exact.copy();li=linear.copy()
   for g in np.unique(groups):ex[groups==g]-=ex[groups==g].mean();li[groups==g]-=li[groups==g].mean()
   ratio=coef[0,-3]/coef[0,-4];br=boot[:,0,-3]/boot[:,0,-4];lo,hi=np.percentile(br,[2.5,97.5]);summary.append(dict(source=source,band_range=kind,structures=len(ids),sum_linear_over_sum_exact=float(linear.sum()/exact.sum()),centered_slope=float(ex@li/(ex@ex)),relative_centered_remainder_norm=float(np.linalg.norm(ex-li)/np.linalg.norm(ex)),J1_linear_over_exact=float(ratio),J1_closure_ci95_low=float(lo),J1_closure_ci95_high=float(hi),J1_closure_0p8_to_1p2=bool(.8<=ratio<=1.2),maximum_old_error_difference_eV=max(abs(float(r['old_error_difference_eV'])) for r in cc)))
  ranked=sorted(score,key=score.get,reverse=True);top=ranked[:2];selection[source]=[top[0],top[1],'+'.join(top)];rankings[source]=dict(top_two=top,score_by_sum_abs_J1_both_ranges=score)
 csvout(E/'bin-fits.csv',fits);csvout(E/'closure-summary.csv',summary);save(C/'replacement-selection.json',selection);save(C/'category-ranking.json',rankings)
 job=batch('cjerr-replace-pilot','workflow.py pilot replace');batch('cjerr-replace-advance','advance.py formal replace',dep=job)

def collected(mode):
 if mode=='check':check_collect()
 elif mode=='decomp':decomp_collect()
 elif mode=='replace':
  csvout(E/'replacement-energies.csv',merged('replace','replacement.csv'));job=batch('cjerr-report-pilot','report.py pilot');batch('cjerr-report-advance','advance.py report-final',dep=job)
def report_final():
 r=load(E/'report-pilot/receipt.json');assert r['passed'];batch('cjerr-report','report.py final',12,math.ceil(r['peak_RSS_bytes']*1.5/2**20),max(1,math.ceil(r['elapsed_seconds']*1.5/60)))
if __name__=='__main__':
 if sys.argv[1]=='formal':formal(sys.argv[2])
 elif sys.argv[1]=='collected':collected(sys.argv[2])
 elif sys.argv[1]=='report-final':report_final()
