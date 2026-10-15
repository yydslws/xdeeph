"""Conditional CPU Slurm scan, refinement, and aggregation. Never run before pilot gates."""
import os,sys,json,math,time,zipfile,shutil,tempfile,subprocess,traceback,inspect,itertools,csv
from pathlib import Path
from fractions import Fraction
import workflow as w
import numpy as np
R,E,C,PY=w.R,w.E,w.C,w.PY
load,save,sha=w.load,w.save,w.sha
# Extend the established D-step geometry mapper to arbitrary row-HNF cells.
source=inspect.getsource(w.geo.fm_graph).replace('def fm_graph(base,dims,direction,magnitude):','def matrix_graph(base,matrix,direction,magnitude):')
source=source.replace("dims=np.array([*dims,1]);cells=np.array(list(itertools.product(*(range(int(v)) for v in dims))));newlat=plat*dims[:,None]", "M=np.eye(3,dtype=int);M[:2,:2]=matrix;det=int(round(np.linalg.det(M)));cells=np.array([[i,j,0] for i in range(int(M[0,0])) for j in range(int(M[1,1]))]);newlat=M@plat")
source=source.replace('np.array(tr)*dims','np.array(tr)@M').replace('int(np.prod(dims))','det').replace('(len(keys),dims)','(len(keys),M)').replace('dims=dims.tolist()','matrix=M.tolist()')
namespace=dict(w.geo.__dict__);exec(compile(source,'<D-step matrix generalization>','exec'),namespace);matrix_graph=namespace['matrix_graph']

def gate():
 p=load(E/'completion.json');checks=load(E/'checks.json')
 assert p['status']=='pilot_checks_passed',p
 assert len(checks['Br'])==4 and len(checks['consistency'])==12 and all(r['passed'] for key in ['Br','consistency'] for r in checks[key]);assert p['sha256']['unchanged']
 return p

def fractions(direction):
 end=Fraction(1,2) if direction=='GM' else Fraction(1,3)
 return sorted({Fraction(p,d) for d in range(1,37) for p in range(math.floor(float(end)*d)+1) if Fraction(p,d)<=end})

def point(direction,f,plane='cycloidal'):
 f=Fraction(f);p,d=f.numerator,f.denominator
 matrix=[[d,0],[0,1]] if direction=='GM' else [[1,2],[0,d]]
 q=[float(f),0.,0.] if direction=='GM' else [2*float(f),-float(f),0.]
 return dict(direction=direction,fraction=str(f),q_fractional=q,matrix=matrix,plane=plane,atoms=3*d,spin_repeat_a1_cells=(None if p==0 else d//math.gcd(p if direction=='GM' else 2*p,d)),spin_repeat_a2_cells=(None if p==0 else 1 if direction=='GM' else d))

def initial():
 gate();tasks=[]
 # Validate oblique geometry and folded grids inside this CPU Slurm coordinator.
 with zipfile.ZipFile(w.GRAPH) as z:
  ids=list(map(str,w.geo.rd(z,'__info__:all_structure_id')));base=w.geo.payload(z,ids.index('103'))
 validation=[]
 for direction,f in [('GM',Fraction(1,3)),('GM',Fraction(1,36)),('GK',Fraction(1,3)),('GK',Fraction(1,36))]:
  t=point(direction,f);a,q,period=make_spiral(base,t);pts,sampling=folded_kpoints(t);lookup={tuple(k) for k in a['edge_key']}
  assert len(lookup)==len(a['edge_key'])==117*f.denominator
  assert all((*map(int,-k[:3]),int(k[4]),int(k[3])) in lookup for k in a['edge_key'])
  validation.append(dict(task=t,edges=len(lookup),sampling=sampling,period_lattice_constants=period))
 save(C/'formal-geometry-validation.json',validation)
 for mi,m in enumerate(w.MODELS):
  for direction in ['GM','GK']:
   available=fractions(direction);end=available[-1];selected=sorted({min(available,key=lambda f:abs(f-end*i/14)) for i in range(15)})
   for j,f in enumerate(selected):tasks.append(dict(model_index=mi,stage='coarse',k_double=(direction=='GM' and j in [0,len(selected)//2]) or (direction=='GK' and j==len(selected)-1),**point(direction,f)))
   for f in ([selected[len(selected)//2],selected[-1]] if direction=='GM' else [selected[len(selected)//2]]):tasks.append(dict(model_index=mi,stage='plane',k_double=False,**point(direction,f,plane='proper_screw')))
 submit_stage(tasks,'coarse')

def make_spiral(base,t):
 a=matrix_graph(base,t['matrix'],'z',1.3833400011062622)[0];plat=np.array(load(w.geo.OLD/'preflight.json')['primitive_lattice_A']);b=2*np.pi*np.linalg.inv(plat).T;q=np.array(t['q_fractional'])@b
 normal=np.cross(plat[0],plat[1]);normal/=np.linalg.norm(normal);direction=np.array([1,0,0]) if t['direction']=='GM' or Fraction(t['fraction'])==0 else np.array([2,-1,0]);e1=direction@b;e1-=np.dot(e1,normal)*normal;e1/=np.linalg.norm(e1);u=e1 if t['plane']=='cycloidal' else np.cross(normal,e1)
 ni=a['x']==28;phase=(a['pos'][ni]-base['pos'][0])@q;vnormal=normal
 if t['plane']=='proper_screw':
  assert np.linalg.norm(q)>0;qhat=q/np.linalg.norm(q);u=np.cross(normal,qhat);u/=np.linalg.norm(u);vnormal=np.cross(qhat,u);assert abs(np.dot(u,qhat))<1e-12 and abs(np.dot(vnormal,qhat))<1e-12
 v=np.cos(phase)[:,None]*u+np.sin(phase)[:,None]*vnormal;a['magmom']=np.zeros((len(a['x']),4));a['magmom'][ni,0]=1;a['magmom'][ni,1]=1.3833400011062622;a['magmom'][ni,2]=np.rad2deg(np.arccos(np.clip(v[:,2],-1,1)));a['magmom'][ni,3]=np.rad2deg(np.arctan2(v[:,1],v[:,0]));a['structure_id']=np.array('spiral')
 assert len(a['x'])<=108 and abs(np.linalg.det(np.array(t['matrix']))-sum(ni))<1e-8
 assert np.max(abs(np.exp(1j*(a['lattice'].reshape(3,3)@q))-1))<1e-9
 return a,q,float(2*np.pi/(np.linalg.norm(q)*np.linalg.norm(plat[0]))) if np.linalg.norm(q)>1e-15 else None

def folded_kpoints(t,double=False):
 d=Fraction(t['fraction']).denominator;scale=2 if double else 1
 n1=math.ceil(12*scale/d)*d;n2=12*scale if t['direction']=='GM' else n1
 primitive=np.array([[i/n1,j/n2,0.] for i in range(n1) for j in range(n2)]);M=np.eye(3);M[:2,:2]=t['matrix'];folded=np.mod(primitive@M.T,1);folded[np.isclose(folded,1,atol=1e-12)]=0;pts,count=np.unique(np.round(folded,12),axis=0,return_counts=True)
 assert len(set(count.tolist()))==1 and int(count[0])==d
 return pts,dict(primitive_grid=[n1,n2],folded_k_count=len(pts),multiplicity=d)

def energy_points(g,points):
 hb,keys,counts,lat,sb,n=g;energies=[];gaps=[];maxherm=0.;started=time.time()
 for k in points:
  hk,sk,quality=w.pc.assemble_bloch(hb,keys,counts,lat,k[None],sb);h,s=hk[0],sk[0];values=w.linalg.eigh((h+h.conj().T)/2,(s+s.conj().T)/2,eigvals_only=True,check_finite=False,driver='gvd');assert np.isfinite(values).all();energies.append(float(values[:32*n].sum()));gaps.append([float(values[32*n-1]),float(values[32*n])]);maxherm=max(maxherm,quality['H_k'][0]['max_abs']);w.mon.sample()
 gaps=np.array(gaps)
 return dict(energy_meV_per_Ni=float(np.mean(energies)*1000/n),seconds=time.time()-started,k_count=len(points),occupied=32*n,Ni=n,gap_eV=float(gaps[:,1].min()-gaps[:,0].max()),hermitian_max_abs_eV=maxherm)

def task(stage,index):
 gate();t=load(C/(stage+'-tasks.json'))[index];resources=load(C/'formal-resources.json');job=os.environ['SLURM_JOB_ID'];dest=E/'tasks'/(stage+'-'+str(index).zfill(4));dest.mkdir(parents=True,exist_ok=True)
 if (dest/'completion.json').exists():
  previous=load(dest/'completion.json')
  if previous['status']=='done':return
  save(dest/('attempt-'+previous['job_id']+'.json'),previous)
 reg=dest/('reservation-'+job);reg.mkdir();res=w.Reservation(resources['scratch_reserve_bytes'],reg);scratch=Path(tempfile.mkdtemp(prefix='nibr2-spiral-'+job+'-',dir='/tmp'));(scratch/'.owned-task').write_text(job);(scratch/'jax-cache').mkdir();w.scratch=scratch;w.started=time.time();w.mon=w.Monitor(scratch);res.start(scratch);started=time.time();result=dict(status='running',task=t,job_id=job,hostname=__import__('socket').gethostname())
 try:
  with zipfile.ZipFile(w.GRAPH) as z:
   w.meta=w.geo.metadata(z);ids=list(map(str,w.geo.rd(z,'__info__:all_structure_id')));base=w.geo.payload(z,ids.index('103'))
  m=w.MODELS[t['model_index']];model=w.model_copy(m);pref=load(C/('padding-reference-'+m['id']+'.json'))['reference'];a,q,period=make_spiral(base,t);tag=stage+'-'+str(index).zfill(4);d,graph,pred,runtime=w.infer(m,model,[a],tag,pref);g=w.blocks(graph,pred['spiral']);pts,sampling=folded_kpoints(t);baseline=energy_points(g,pts);conv=None
  if t['k_double']:
   finepts,finesampling=folded_kpoints(t,True);fine=energy_points(g,finepts);delta=fine['energy_meV_per_Ni']-baseline['energy_meV_per_Ni'];conv=dict(base=baseline,fine=fine,base_sampling=sampling,fine_sampling=finesampling,difference_meV_per_Ni=delta,threshold=.01,passed=abs(delta)<.01)
  result.update(status='done',model=m['id'],energy=baseline,sampling=sampling,k_convergence=conv,q_cartesian_per_A=q.tolist(),period_lattice_constants=period,norms=runtime['norms'],raw_receipt=load(C/(tag+'-receipt.json'))['raw'])
  if stage=='coarse' and index==0:
   audit=E/'audit-one-structure';audit.mkdir();shutil.copy2(graph,audit/graph.name)
   for p in (d/'outputs').rglob('*.h5'):shutil.copy2(p,audit/p.name)
   save(audit/'provenance.json',dict(task=t,model=m,geometry_sha256=sha(graph),raw=result['raw_receipt']))
  w.discard(d)
 except BaseException as ex:result.update(status='failed',error=repr(ex),traceback=traceback.format_exc())
 finally:
  w.mon.close();res.peak=max(res.peak,w.mon.peak_bytes);res.close();assert (scratch/'.owned-task').read_text()==job;shutil.rmtree(scratch);result.update(elapsed_seconds=time.time()-started,peak_local_bytes=w.mon.peak_bytes,peak_process_tree_rss_bytes=w.mon.peak_rss,scratch_deleted=not scratch.exists());save(dest/'completion.json',result)
 if result['status']!='done':raise RuntimeError(result['error'])

def submit(command,name,resources,dependency=None,array=None):
 p=C/(name+'.sbatch');text=f'''#!/bin/bash
#SBATCH --job-name=nibr2-spiral-{name}
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task={resources['cpus']}
#SBATCH --mem={resources['memory_GiB']}G
#SBATCH --time={resources['time_minutes']}
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
'''+(f'#SBATCH --array={array}\n' if array else '')+f'''set -euo pipefail
cd {R}
exec >{C}/{name}-${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID:-0}}.out 2>{C}/{name}-${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID:-0}}.err
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS={resources['cpus']}
exec {PY} -B {C}/formal.py {command}
''';p.write_text(text);args=['sbatch','--parsable','--output=/dev/null','--error=/dev/null']+([f'--dependency=afterok:{dependency}'] if dependency else [])+[str(p)];return subprocess.check_output(args,text=True).strip().split(';')[0]

def submit_stage(tasks,stage):
 gate();resources=load(C/'formal-resources.json');save(C/(stage+'-tasks.json'),tasks);job=submit('task '+stage+' ${SLURM_ARRAY_TASK_ID}',stage,resources,array='0-'+str(len(tasks)-1));summary=submit('collect '+stage,stage+'-collect',resources,dependency=job);save(C/(stage+'-submission.json'),dict(array_job=job,collect_job=summary,tasks=len(tasks),concurrency_cap=None,resources=resources))

def collect(stage):
 gate();tasks=load(C/(stage+'-tasks.json'));completed=[load(E/'tasks'/(stage+'-'+str(i).zfill(4))/'completion.json') for i in range(len(tasks))];assert all(r['status']=='done' for r in completed);allrows=completed
 if stage=='refined':allrows=load(C/'coarse-completed.json')+completed
 save(C/(stage+'-completed.json'),allrows)
 # Never silently accept an unconverged energy curve.
 bad=[r for r in allrows if r.get('k_convergence') and not r['k_convergence']['passed']]
 if bad:
  save(C/'formal-stop.json',dict(reason='k-density convergence exceeded 0.01 meV/Ni',tasks=[r['task'] for r in bad]));raise RuntimeError('k convergence failed; stop and report')
 if stage=='coarse':
  fine=[]
  for mi in range(4):
   for direction in ['GM','GK']:
    rows=sorted([r for r in allrows if r['task']['model_index']==mi and r['task']['direction']==direction and r['task']['plane']=='cycloidal'],key=lambda r:Fraction(r['task']['fraction']));best=min(range(len(rows)),key=lambda i:rows[i]['energy']['energy_meV_per_Ni']);f0=Fraction(rows[best]['task']['fraction']);lo=Fraction(rows[max(0,best-1)]['task']['fraction']);hi=Fraction(rows[min(len(rows)-1,best+1)]['task']['fraction']);used={Fraction(r['task']['fraction']) for r in rows};available=[f for f in fractions(direction) if f not in used];selected=sorted(sorted(available,key=lambda f:abs(f-f0))[:6]);assert len(selected)==6
    for f in selected:fine.append(dict(model_index=mi,stage='refined',k_double=False,**point(direction,f)))
  submit_stage(fine,'refined')
 else:finish(allrows)

def finish(allrows):
 aggregate_started=time.time()
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties,fontManager
 font=R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf';fontManager.addfont(str(font));fp=FontProperties(fname=str(font));plt.rcParams.update({'font.family':fp.get_name(),'font.size':20,'axes.unicode_minus':False,'pdf.fonttype':42})
 cycl=[r for r in allrows if r['task']['plane']=='cycloidal'];zero={r['model']:r['energy']['energy_meV_per_Ni'] for r in cycl if Fraction(r['task']['fraction'])==0 and r['task']['direction']=='GM'};rows=[]
 for r in cycl:
  t=r['task'];rel=r['energy']['energy_meV_per_Ni']-zero[r['model']]
  if Fraction(t['fraction'])==0:
   assert abs(rel)<1e-4;rel=0.
  r['relative_energy_meV_per_Ni']=rel
  rows.append(dict(model=r['model'],direction=t['direction'],fraction=t['fraction'],q_primitive_fractional=json.dumps(t['q_fractional']),q_cartesian_per_A=json.dumps(r['q_cartesian_per_A']),supercell=json.dumps(t['matrix']),atoms=t['atoms'],Ni=r['energy']['Ni'],primitive_k_grid=json.dumps(r['sampling']['primitive_grid']),folded_k_count=r['sampling']['folded_k_count'],energy_meV_per_Ni=r['energy']['energy_meV_per_Ni'],relative_energy_meV_per_Ni=rel,period_lattice_constants=r['period_lattice_constants'],spin_repeat_a1_cells=t['spin_repeat_a1_cells'],spin_repeat_a2_cells=t['spin_repeat_a2_cells'],magnetic_primitive_cells=t['atoms']//3,stage=t['stage'],plane=t['plane']))
 def csvout(path,values):
  if not values:return
  with Path(path).open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
 csvout(E/'E-q.csv',rows)
 plat=np.array(load(w.geo.OLD/'preflight.json')['primitive_lattice_A']);vectors=np.array([[i,j,0]@plat for i in range(-3,4) for j in range(-3,4) if (i,j)!=(0,0)]);radii=np.linalg.norm(vectors,axis=1);shells=[];last=0
 for n in range(3):
  radius=min(x for x in radii if x>last+.01);shells.append(vectors[abs(radii-radius)<.01]);last=radius
 assert all(len(v)==6 for v in shells)
 save(C/'exchange-shells.json',dict(vectors_A=[v.tolist() for v in shells],moment_muB=1.3833400011062622,formula='DeltaE_meV_per_Ni=-S^2*sum_n(J_n_meV_per_muB2*sum_all_6_delta(cos(q.dot(delta))-1))',legacy_conversion='J_undirected_eV_per_muB2=2*J_formula_meV_per_muB2/1000',DFT_J13_legacy=-.094167))
 fitrows=[];minima=[];residuals=[];normrows=[];planechecks=[]
 train=list(csv.DictReader((R/'experiments/supercell-size-test-20261015-v1/C-norm-statistics.csv').open()))
 for m in w.MODELS:
  mid=m['id'];rr=[r for r in cycl if r['model']==mid];qq=np.array([r['q_cartesian_per_A'] for r in rr]);X=-1.3833400011062622**2*np.column_stack([np.cos(qq@v.T).sum(axis=1)-len(v) for v in shells]);y=np.array([r['relative_energy_meV_per_Ni'] for r in rr]);j,_,rank,singular=np.linalg.lstsq(X,y,rcond=None);assert rank==3;residual=y-X@j
  fitrows.append(dict(model=mid,J1_meV_per_muB2=float(j[0]),J2_meV_per_muB2=float(j[1]),J3_meV_per_muB2=float(j[2]),J1_plus_J3_meV_per_muB2=float(j[0]+j[2]),J13_legacy_eV_per_muB2=float(2*(j[0]+j[2])/1000),DFT_J13_legacy_eV_per_muB2=-.094167,J13_ratio_to_DFT=float(2*(j[0]+j[2])/1000/(-.094167)),residual_RMSE_meV_per_Ni=float(np.sqrt(np.mean(residual**2))),residual_max_abs_meV_per_Ni=float(abs(residual).max()),fit_rank=int(rank),condition_number=float(singular[0]/singular[-1]),points=len(rr),S_muB=1.3833400011062622))
  for r,pred,err in zip(rr,X@j,residual):residuals.append(dict(model=mid,direction=r['task']['direction'],fraction=r['task']['fraction'],relative_energy_meV_per_Ni=r['relative_energy_meV_per_Ni'],fit_meV_per_Ni=float(pred),residual_meV_per_Ni=float(err)))
  best=min(rr,key=lambda r:r['relative_energy_meV_per_Ni']);minima.append(best)
  for stat in best['norms'][0]:
   tr=next(r for r in train if r['model']==mid and r['layer']==stat['path'] and r['time_reversal_group']==stat['sector']);effective=stat['effective_reference_S_per_row'];lo,hi=float(tr['S_per_row_min']),float(tr['S_per_row_max']);normrows.append(dict(model=mid,direction=best['task']['direction'],fraction=best['task']['fraction'],layer=stat['path'],sector=stat['sector'],raw_S_per_row=stat['S_per_row'],effective_corrected_S_per_reference_row=effective,training_min=lo,training_median=float(tr['S_per_row_median']),training_max=hi,in_training_range=lo<=effective<=hi,real_rows=stat['real_rows'],rows=stat['rows']))
  for r in allrows:
   if r['model']!=mid or r['task']['plane']!='proper_screw':continue
   ref=next(a for a in rr if a['task']['direction']==r['task']['direction'] and a['task']['fraction']==r['task']['fraction']);delta=r['energy']['energy_meV_per_Ni']-ref['energy']['energy_meV_per_Ni'];planechecks.append(dict(model=mid,direction=r['task']['direction'],fraction=r['task']['fraction'],cycloidal_meV_per_Ni=ref['energy']['energy_meV_per_Ni'],proper_screw_meV_per_Ni=r['energy']['energy_meV_per_Ni'],plane_difference_meV_per_Ni=delta))
  fig,ax=plt.subplots(figsize=(12.8,7.2))
  for direction,label in [('GM','Γ–M 方向'),('GK','Γ–K 方向')]:
   vals=sorted([r for r in rr if r['task']['direction']==direction],key=lambda r:Fraction(r['task']['fraction']));end=.5 if direction=='GM' else 1/3;ax.plot([float(Fraction(r['task']['fraction']))/end for r in vals],[r['relative_energy_meV_per_Ni'] for r in vals],marker='o',markersize=5,linewidth=2.5,label=label)
  ax.axhline(0,color='gray',linewidth=.8);ax.set_xlabel('波矢占该方向布里渊区边界的比例');ax.set_ylabel('相对铁磁态的占据带能量\n（毫电子伏／镍原子）');ax.set_title(mid);ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(E/(mid+'-E-q.png'),dpi=200);fig.savefig(E/(mid+'-E-q.pdf'));plt.close(fig)
 csvout(E/'fit.csv',fitrows);csvout(E/'fit-residuals.csv',residuals);csvout(E/'minimum-norm-statistics.csv',normrows);csvout(E/'spiral-plane.csv',planechecks)
 checks=load(E/'checks.json');checks['k_convergence']=[dict(model=r['model'],direction=r['task']['direction'],fraction=r['task']['fraction'],**r['k_convergence']) for r in allrows if r.get('k_convergence')];checks['spiral_plane']=planechecks;checks['norm_range']=normrows;checks['formal_completed']=True;save(E/'checks.json',checks)
 preservation=w.protect_after();assert preservation['unchanged'];pilot=load(E/'completion.json');jobs=[load(C/(stage+'-submission.json')) for stage in ['coarse','refined']];peak=max([pilot['peak_local_bytes']]+[r['peak_local_bytes'] for r in allrows]);completion=dict(status='complete',pilot=pilot,submissions=jobs,job_ids=[pilot['job_id']]+[x for j in jobs for x in [j['array_job'],j['collect_job']]],aggregate_job_id=os.environ['SLURM_JOB_ID'],cpu_only=True,training=False,elapsed_task_seconds=sum(r['elapsed_seconds'] for r in allrows),pilot_elapsed_seconds=pilot['elapsed_seconds'],peak_local_bytes=peak,peak_process_tree_rss_bytes=max([pilot['peak_process_tree_rss_bytes']]+[r['peak_process_tree_rss_bytes'] for r in allrows]),all_task_scratch_deleted=pilot['scratch_deleted'] and all(r['scratch_deleted'] for r in allrows),sha256=preservation,share_retained_bytes=w.tree_bytes(E),share_free_bytes=shutil.disk_usage('/share').free,completed_tasks=len(allrows),audit_structures_retained=1)
 completion['elapsed_wall_seconds_from_source_manifest']=time.time()-(C/'sha256-before.json').stat().st_mtime
 completion['pilot_attempts']=load(C/'submissions.json')['pilot_attempts']
 completion['initial_submission']=load(C/'initial-submission.json')
 completion['retry_submissions']=[load(p) for p in sorted(C.glob('*-retry*-submission.json'))]
 completion['array_task_job_ids']=sorted({r['job_id'] for r in allrows})
 assert all(p.parent==E/'audit-one-structure' for p in E.rglob('*.h5'))
 save(E/'completion.json',completion)
 lines=['# 结论','', '以下最低波矢是两个方向及局部加密后的已计算点中的最低值，不是连续波矢上的严格全局最小值。螺旋周期按λ=2π/|q|计算，再除以原胞面内晶格常数|a₁|；铁磁态的波长为无穷；另列沿原胞a₁方向恢复相同自旋的最少整数晶格步数，它与连续波长不同。能量降低量为E(0)−E(q)，单位meV/Ni。','', '|模型|方向|原胞倒易分数波矢|连续波长／晶格常数|沿a₁重复步数|比铁磁低（meV/Ni）|','|---|---|---|---:|---:|---:|']
 for r in minima:lines.append(f'|{r["model"]}|{r["task"]["direction"]}|{r["task"]["q_fractional"]}|{r["period_lattice_constants"] if r["period_lattice_constants"] is not None else "∞"}|{r["task"]["spin_repeat_a1_cells"] if r["task"]["spin_repeat_a1_cells"] is not None else "铁磁"}|{-r["relative_energy_meV_per_Ni"]:.10g}|')
 lines += ['', '**没有DFT螺旋对照；训练数据分不开第一、第三近邻。** 训练仅用3×3胞，第一、第三近邻是同一原子的不同周期像，方向从未独立。因此下面独立J1/J3及最低螺旋波矢属于模型外推，不能视为已验证的DFT物理结论。这里的能量是占据带本征值和，不是包含全部DFT项的磁性总能量。','', '## 能量与结构定义','', '每个k点占据32×Ni数条spinor能带，求本征值之和，在k点平均、除以Ni数，再从eV乘1000得到meV/Ni。E(q)−E(0)统一减去同一模型、磁矩沿Γ–M面内方向的铁磁参考，以便直接比较两个方向。Γ–M采用倒易分数坐标(s,0)，0≤s≤1/2；Γ–K采用(2t,−t)，0≤t≤1/3。q=0处磁矩都取相同的Γ–M面内方向；q非零时e1沿各自q方向。每方向先取约15个点，再从分母≤36的可实现波矢中选距离最低点最近的6个未采样点加密。108原子上限使Γ–K的最小非零参数为1/36，不能据此排除更长周期的未采样极小值。所有实际波矢、超胞矩阵、原胞采样密度见E-q.csv。','', '螺旋为cos(q·r)e1+sin(q·r)e3，e1沿面内q，e3为原胞面法向；Ni模长固定1.3833400011062622 μB。通过Br检查后Br设零。既约分数p/d分别用[[d,0],[0,1]]及[[1,2],[0,d]]的最小超胞，行列式d≤36，至多108原子。按7.5 Å枚举邻居、用原3×3 DFT边的几何集合过滤，overlap按几何复制。','', '## 交换常数与残差','', '两个方向全部摆线点联合做无截距最小二乘：ΔE=−S²ΣₙJₙΣδ[cos(q·δ)−1]，每壳取全部6个向量，S=1.3833400011062622 μB。正J偏好平行。下表J按此全有向壳层公式给出，单位meV/μB²。旧analyze.py按无向键计数，比较时J旧约定(eV/μB²)=2×J本表/1000；DFT J13沿用给定−0.094167，不能把两种计数直接相除。残差为每个点实际ΔE减拟合ΔE的均方根，单位meV/Ni。','', '|模型|J1|J2|J3|J1+J3|转换为旧约定J13|与DFT J13之比|拟合残差均方根|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in fitrows:lines.append('|'+r['model']+'|'+ '|'.join(f'{r[k]:.9g}' for k in ['J1_meV_per_muB2','J2_meV_per_muB2','J3_meV_per_muB2','J1_plus_J3_meV_per_muB2','J13_legacy_eV_per_muB2','J13_ratio_to_DFT','residual_RMSE_meV_per_Ni'])+'|')
 lines += ['', '独立J1/J3只描述这批模型螺旋点的有效参数；有磁各向异性或非海森堡项时，残差反映这三壳双线性形式不能表达的变化。逐点残差见fit-residuals.csv。','', '## 三项一致性检查','', '所有比较都将同一12×12原胞网格严格折叠。铁磁3×3、6×1、4×1分别为4×4、2×12、3×12；q=(1/3,0)的3×3正式不注入路径、3×1及6×1校正路径分别用4×4、4×12、2×12。阈值均为1e-4 meV/Ni。','']
 for r in checks['consistency']:lines.append(f'- {r["model"]} 检查{r["test"]}：{r.get("maximum_difference_meV_per_Ni",r.get("difference_meV_per_Ni")):.8g} meV/Ni，通过={r["passed"]}。')
 lines += ['', '## 波矢积分与螺旋面','', '正式网格由每个原胞方向至少12点的等权网格折叠并去重，折叠重数均相等。每模型在三个波矢将线性k密度加倍，检查能量变化绝对值<0.01 meV/Ni；此采样误差与模型超胞误差分开验证。']
 for m in w.MODELS:
  vals=[abs(r['difference_meV_per_Ni']) for r in checks['k_convergence'] if r['model']==m['id']];lines.append(f'- {m["id"]}：加密k点最大变化{max(vals):.8g} meV/Ni。')
 lines += ['', '在三个非零波矢将螺旋面从(q,e3)改为(q的面内垂线,e3)，后者的磁矩转动平面垂直于q。下面是换面能量减摆线能量，单位meV/Ni；这测量模型对螺旋面方向的能量响应，不等于已由DFT验证的磁各向异性常数。','', '|模型|方向|分数参数|换面能量差（meV/Ni）|','|---|---|---|---:|']
 for r in planechecks:lines.append(f'|{r["model"]}|{r["direction"]}|{r["fraction"]}|{r["plane_difference_meV_per_Ni"]:.9g}|')
 lines += ['', '## 最低态归一化统计','', '逐层S是各不可约表示通道平方和按2l+1归一、再按E/O组的表示块数平均。比较新校正的有效参考统计(Qreal/c_real+Qpad_ref)/1053与训练3×3的S/行数分布；原始超胞S/实际行数也一并保存，避免混淆。Qpad_ref为每模型16个原验证结构、batch_size=1的算术平均。训练范围来自指定C-norm-statistics.csv；这是验证结构分布的经验范围，不是理论外推保证。','']
 for m in w.MODELS:
  vals=[r for r in normrows if r['model']==m['id']];outside=[r['layer'].split('/')[-3]+'/'+r['sector'] for r in vals if not r['in_training_range']];lines.append(f'- {m["id"]}：{len(vals)-len(outside)}/{len(vals)}项在经验范围；范围外：{outside}。')
 lines += ['', '## 曲线','']
 for m in w.MODELS:lines += [f'![{m["id"]}]({m["id"]}-E-q.png)','']
 lines += ['## 执行、存储与保护','',f'CPU试点及正式Slurm作业号见completion.json。正式资源按试点实测峰值×1.5申请，数组没有并发上限，排除qdd10nb24a01g1；未申请或使用GPU，未训练、未做DFT。节点本地scratch按共享Reservation协议预约，空间不足等待；原始Hamiltonian计算完成后删除，只保留一个结构的审计输出。全部本任务scratch删除={completion["all_task_scratch_deleted"]}，单任务本地空间峰值{peak/2**30:.4g}GiB。','',f'结束SHA256：{preservation["file_count"]}个保护文件全部一致；两个旧实验目录无新增文件。旧模型、checkpoint、图、split和HANDOFF未修改。新增/share文件约{completion["share_retained_bytes"]/2**30:.4g}GiB，剩余空间{completion["share_free_bytes"]/2**30:.4g}GiB。试点启动错误及修复记录保留于control/submissions.json。首轮另有38个点因共享进度临时文件竞争在推理前失败，改成独立进度路径后只重投这38个点；失败收据和重试作业号永久保留于tasks与control/coarse-retry1-submission.json。所有最终点均须有成功收据才能汇总。']
 (E/'report.md').write_text('\n'.join(lines)+'\n')
 completion['report_sha256']=sha(E/'report.md');completion['share_retained_bytes']=w.tree_bytes(E);save(E/'completion.json',completion)
if __name__=='__main__':
 if sys.argv[1]=='initial':initial()
 elif sys.argv[1]=='task':task(sys.argv[2],int(sys.argv[3]))
 elif sys.argv[1]=='collect':collect(sys.argv[2])
