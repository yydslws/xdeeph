import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS=os.environ.get('SLURM_CPUS_PER_TASK','8'),OMP_NUM_THREADS=os.environ.get('SLURM_CPUS_PER_TASK','8'),MPLBACKEND='Agg')
import sys,json,csv,zipfile,time,tempfile,shutil,subprocess,hashlib,socket,ast,fcntl,threading,math,traceback,itertools,tomllib,io
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-spiral-bands-paper-20261016-v1';C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python';GRAPH=Path('/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')
os.environ['MPLCONFIGDIR']=str(C/'mpl')
sys.path[:0]=[str(C),str(R/'code'),str(R/'control/storage-slim-20261011/v2')]
import numpy as np,psutil,tomli_w,h5py
from scipy import linalg
import geometry as geo
import storage_slim as slim
from evaluation import physical_consistency as pc
slim.BASE=E;slim.CACHE=C/'unused-cache';save=slim.save;sha=slim.sha;load=lambda p:json.loads(Path(p).read_text())
exec((C/'reservation.py').read_text(),globals());exec((C/'reused.py').read_text(),globals())
MODELS=load(C/'models.json');timings=[]
def csvout(p,rr):
 if not rr:return
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def protect():
 before=load(C/'sha256-before.json');after={p:sha(p) if Path(p).is_file() else None for p in before};changed=[p for p in before if before[p]!=after[p]];save(C/'sha256-after.json',after);r=dict(unchanged=not changed,changed=changed,file_count=len(before));save(C/'preservation-check.json',r);return r

def rectangular(base):
 plat=base['lattice'].reshape(3,3).copy();plat[:2]/=3;groups=load(geo.OLD/'preflight.json')['tiling_groups'];motifs=np.array([base['pos'][g['atom_indices'][0]] for g in groups]);which=np.empty(len(base['pos']),int);cell=np.empty((len(which),3),int)
 for mi,g in enumerate(groups):
  ix=g['atom_indices'];which[ix]=mi;cell[ix]=np.rint((base['pos'][ix]-motifs[mi])@np.linalg.inv(plat)).astype(int)
 lookup={}
 for e,k in enumerate(base['edge_key']):lookup.setdefault((int(which[k[3]]),int(which[k[4]]),*map(int,cell[k[4]]-cell[k[3]]+k[:3]*[3,3,1])),e)
 M=np.array([[19,0,0],[1,2,0],[0,0,1]]);lat=M@plat;cells=np.array([(i,j,0) for i in range(19) for j in range(2)]);pos=np.concatenate([motifs+c@plat for c in cells]);motif=np.tile(np.arange(3),38);cellid=np.repeat(cells,3,axis=0)
 wrap=np.floor(pos@np.linalg.inv(lat)+1e-10).astype(int);pos-=wrap@lat;cellid-=wrap@M
 x=np.tile([base['x'][g['atom_indices'][0]] for g in groups],38);keys=[];attrs=[];refs=[];gkeys=[];bounds=np.ceil(7.5*np.linalg.norm(np.linalg.inv(lat),axis=0)).astype(int)+1
 for tr in itertools.product(*(range(-v,v+1) for v in bounds)):
  disp=pos[None]-pos[:,None]+np.array(tr)@lat
  for i,j in zip(*np.where(np.linalg.norm(disp,axis=2)<=7.5+1e-8)):
   dcell=cellid[j]-cellid[i]+np.array(tr)@M;gk=(int(motif[i]),int(motif[j]),*map(int,dcell))
   if gk not in lookup:continue
   keys.append((*tr,int(i),int(j)));attrs.append(np.r_[np.linalg.norm(disp[i,j]),disp[i,j]]);refs.append(lookup[gk]);gkeys.append(gk)
 keys=np.array(keys,np.int64);attrs=np.array(attrs);refs=np.array(refs);assert len(x)==114 and np.sum(x==28)==38 and len(keys)==117*38
 assert np.max(abs(attrs-base['edge_attr'][refs]))<1e-8
 assert abs(np.dot(lat[0],lat[1]))/np.linalg.norm(lat[0])/np.linalg.norm(lat[1])<1e-4
 a=dict(base,lattice=lat[None],pos=pos,x=x,edge_key=keys,edge_index=keys[:,3:].T,edge_attr=attrs)
 for k in ['label','mask','shape_mask','overlap']:a[k]=base[k][refs]
 axis=plat[0]/np.linalg.norm(plat[0]);normal=np.cross(plat[0],plat[1]);normal/=np.linalg.norm(normal);perp=np.cross(normal,axis)
 audit=dict(in_plane_angle_degrees=float(np.rad2deg(np.arccos(np.dot(lat[0],lat[1])/np.linalg.norm(lat[0])/np.linalg.norm(lat[1])))),matrix=M.tolist(),atoms=len(x),Ni=int(np.sum(x==28)),edges=len(keys),lattice_A=lat.tolist(),a_axis=axis.tolist(),y_axis=perp.tolist(),geometry_max_error_A=float(abs(attrs-base['edge_attr'][refs]).max()),Ni_magnitude_muB=1.3833400011062622,Br_magnitude=0)
 return a,refs,audit,axis,perp,float(np.linalg.norm(plat[0]))
def moments(a,axis,perp,aa,spiral):
 a={k:np.copy(v) for k,v in a.items()};ni=a['x']==28;theta=np.pi-2*np.pi*(a['pos'][ni]@axis)/(19*aa) if spiral else np.zeros(np.sum(ni));vec=np.cos(theta)[:,None]*axis+np.sin(theta)[:,None]*perp
 mag=np.zeros((len(a['x']),4));mag[ni,0]=1;mag[ni,1]=1.3833400011062622;mag[ni,2]=np.rad2deg(np.arccos(np.clip(vec[:,2],-1,1)));mag[ni,3]=np.rad2deg(np.arctan2(vec[:,1],vec[:,0]));a['magmom']=mag;a['structure_id']=np.array('spiral' if spiral else 'FM');return a

def kpath(lat):
 vertices=np.array([[0,0,0],[.5,0,0],[.5,.5,0],[0,.5,0],[0,0,0]]);recip=2*np.pi*np.linalg.inv(lat.reshape(3,3)).T;lens=np.linalg.norm(np.diff(vertices@recip,axis=0),axis=1);counts=np.maximum(1,np.rint(204*lens/lens.sum()).astype(int));points=np.concatenate([np.linspace(a,b,n,endpoint=False) for a,b,n in zip(vertices[:-1],vertices[1:],counts)]+[vertices[-1:]]);distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points@recip,axis=0),axis=1))];ix=np.r_[0,np.cumsum(counts)];assert len(points)>=200;return points,distance,ix

def bands(g,mid):
 hb,keys,counts,lat,sb,n=g;points,distance,ticks=kpath(lat);ev=[];maxanti=0.;t=time.time()
 for i,k in enumerate(points):
  hk,sk,q=pc.assemble_bloch(hb,keys,counts,lat,k[None],sb);h=hk[0];s=sk[0];maxanti=max(maxanti,q['H_k'][0]['max_abs']);v=linalg.eigh((h+h.conj().T)/2,(s+s.conj().T)/2,eigvals_only=True,check_finite=False,driver='gvd');assert np.isfinite(v).all();ev.append(v);mon.sample()
  if i%10==0:save(C/('band-progress-'+mid+'.json'),dict(k_done=i+1,k_total=len(points),seconds=time.time()-t));print('BANDS',mid,i+1,len(points),time.time()-t,flush=True)
 ev=np.array(ev);vbm=float(ev[:,1215].max());cbm=float(ev[:,1216].min());zero=(vbm+cbm)/2;shifted=ev-zero
 assert cbm>vbm,'No positive gap at requested filling';dest=E/'results'/mid;dest.mkdir(parents=True,exist_ok=True)
 # Persist only window-relevant bands, plus complete indices for strict pairing.
 keep=np.any(abs(shifted)<=1.2,axis=0);np.savez_compressed(dest/'bands.npz',energy=shifted[:,keep],band=np.flatnonzero(keep)+1,k=points,distance=distance,ticks=ticks,midgap=zero)
 rows=[dict(model=mid,k_index=i,band=int(b),energy_eV=float(v)) for i,vals in enumerate(shifted[:,keep]) for b,v in zip(np.flatnonzero(keep)+1,vals) if abs(v)<=1.2];csvout(dest/'bands.csv',rows)
 row=dict(model=mid,vbm_eV=vbm-zero,cbm_eV=cbm-zero,gap_eV=cbm-vbm,midgap_raw_eV=zero,vbm_k_index=int(np.argmax(ev[:,1215])),cbm_k_index=int(np.argmin(ev[:,1216])),vbm_k_fractional=points[np.argmax(ev[:,1215])].tolist(),cbm_k_fractional=points[np.argmin(ev[:,1216])].tolist(),k_points=len(points),diagonalization_seconds=time.time()-t,H_antihermitian_max_eV=maxanti)
 for name,ix in zip(['Gamma','X','S','Y'],ticks[:4]):row[name+'_VB_eV']=float(shifted[ix,1215]);row[name+'_CB_eV']=float(shifted[ix,1216])
 save(dest/'summary.json',row);return row

def report_checks(checks):
 text=['# 结论','','前置检查四模型均通过用户更新后的相对差≤1e-8，继续CPU螺旋能带试点；正式能带与最终对比尚未完成。','','相对差为114原子FM与3×3 FM按几何边配对的全部复数Hamiltonian矩阵元差值Frobenius范数，除以3×3参考范数。前两模型复用作业22895已完成的实测，其余模型由续跑试点实测。','','|模型|实测相对差|阈值|测量作业|','|---|---:|---:|---|']
 for r in checks:text.append(f"|{r['model']}|{r['relative_Frobenius']:.12e}|1e-8|{r['measurement_job_id']}|")
 text+=['','论文源数据已取得，论文DFT带隙1.291052eV；论文xDeepH相对DFT的中点对齐MAE=5.434985meV，最大误差23.576667meV。详细源数据与零点说明见control/attempt-22895/report.md，最终报告将保留并整合这些说明。']
 (E/'report.md').write_text('\n'.join(text)+'\n')

def run(pilot,index):
 global started,scratch,mon,meta
 started=time.time();assert os.environ.get('SLURM_JOB_ID');assert socket.gethostname()!='qdd10nb24a01g1';assert not os.environ.get('CUDA_VISIBLE_DEVICES');est=load(C/'space-estimate.json');assert est['share_estimated_bytes']<=20*2**30 or '--confirm-over-20gib' in sys.argv
 reg=C/('reservation-'+os.environ['SLURM_JOB_ID']);reg.mkdir();reserve=est['pilot_local_reserve_bytes'] if pilot else load(C/'formal-resources.json')['scratch_bytes'];reservation=Reservation(reserve,reg);scratch=Path(tempfile.mkdtemp(prefix='nibr2-paper-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));token=os.urandom(16).hex();(scratch/'.owned-task').write_text(token);(scratch/'jax-cache').mkdir();reservation.start(scratch);mon=Monitor(scratch);status='running';reason=None;checks=[]
 try:
  with zipfile.ZipFile(GRAPH) as z:
   meta=geo.metadata(z);ids=list(map(str,geo.rd(z,'__info__:all_structure_id')));base=geo.payload(z,ids.index('103'))
  rect,refs,audit,axis,perp,aa=rectangular(base);save(C/'geometry-validation.json',audit)
  if pilot:
   # Gate every model before any spiral/band production.
   for m in MODELS:
    previous=next((r for r in load(C/'attempt-22895/checks.json') if r['model']==m['id']),None)
    if previous is not None:
     row=dict(previous,threshold=1e-8,passed=previous['relative_Frobenius']<=1e-8,measurement_job_id='22895',reused_measurement=True);checks.append(row);save(E/'checks.json',checks)
     if not row['passed']:raise RuntimeError('STOP_PRECONDITION: reused FM measurement exceeds 1e-8')
     continue
    model=model_copy(m);pref=load(C/('padding-reference-'+m['id']+'.json'))['reference'];h=[]
    for name,a in [('FM-3x3',moments(base,axis,perp,aa,False)),('FM-19x1',moments(rect,axis,perp,aa,False))]:
     d,graph,p,_=infer(m,model,[a],m['id']+'-'+name,pref);hb=blocks(graph,p['FM'])[0];h.append(hb);discard(d)
    u=np.concatenate([v.ravel() for v in h[1]]);v=np.concatenate([h[0][ref].ravel() for ref in refs]);rel=float(np.linalg.norm(u-v)/np.linalg.norm(v));row=dict(model=m['id'],measurement_job_id=os.environ['SLURM_JOB_ID'],reused_measurement=False,relative_Frobenius=rel,threshold=1e-8,passed=rel<=1e-8);checks.append(row);save(E/'checks.json',checks);shutil.rmtree(model);del h,u,v
    if not row['passed']:raise RuntimeError('STOP_PRECONDITION: '+m['id']+' FM relative difference exceeds 1e-8')
   index=2
   report_checks(checks)
  m=MODELS[index];model=model_copy(m);pref=load(C/('padding-reference-'+m['id']+'.json'))['reference'];a=moments(rect,axis,perp,aa,True);d,graph,p,_=infer(m,model,[a],m['id']+'-spiral-19x1',pref);g=blocks(graph,p['spiral']);bands(g,m['id'])
  if pilot:
   dest=E/'audit';dest.mkdir();shutil.copy2(p['spiral'],dest/'hamiltonian_pred.h5');save(dest/'receipt.json',dict(model=m['id'],structure='spiral',sha256=sha(dest/'hamiltonian_pred.h5'),bytes=(dest/'hamiltonian_pred.h5').stat().st_size,graph_sha256=sha(graph)))
  discard(d);status='pilot_done' if pilot else 'done'
 except BaseException as ex:status='stopped_precondition' if 'STOP_PRECONDITION' in str(ex) else 'failed';reason=repr(ex);save(C/('failure-'+os.environ['SLURM_JOB_ID']+'.json'),dict(reason=reason,traceback=traceback.format_exc()))
 finally:
  mon.close();reservation.peak=max(reservation.peak,mon.peak_bytes);reservation.close();assert (scratch/'.owned-task').read_text()==token;shutil.rmtree(scratch)
  receipt=dict(status=status,reason=reason,job_id=os.environ['SLURM_JOB_ID'],elapsed_seconds=time.time()-started,peak_local_bytes=mon.peak_bytes,peak_process_tree_rss_bytes=mon.peak_rss,cpu_only=True,training=False,hostname=socket.gethostname(),allocated_cpus=int(os.environ['SLURM_CPUS_PER_TASK']),scratch_deleted=not scratch.exists(),timings=timings)
  save(C/('pilot-metrics.json' if pilot else 'task-'+str(index)+'-metrics.json'),receipt)
 if status in ['failed','stopped_precondition']:
  receipt['sha256']=protect();save(E/'completion.json',receipt);(E/'report.md').write_text('# 结论\n\n前置检查未通过，按要求停止。'+str(reason)+'\n\n未生成正式能带，不能报告与论文DFT的能带误差。\n\n检查结果见 checks.json；论文源数据下载成功，内容见 control/paper-inventory.json。\n');raise RuntimeError(reason)
 if pilot:launch(receipt)

def batch(name,cpus,mem,seconds,command,dependency=None):
 path=C/(name+'.sbatch');path.write_text('#!/bin/bash\n#SBATCH --job-name=nibr2-paper-'+name+'\n#SBATCH --partition=gpu\n#SBATCH --exclude=qdd10nb24a01g1\n#SBATCH --cpus-per-task='+str(cpus)+'\n#SBATCH --mem='+str(mem)+'M\n#SBATCH --time='+str(max(1,math.ceil(seconds/60)))+'\n#SBATCH --output='+str(C/(name+'-%j.out'))+'\n#SBATCH --error='+str(C/(name+'-%j.err'))+'\nset -euo pipefail\ncd '+str(R)+'\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1\nexec '+PY+' -B '+str(C/'workflow.py')+' '+command+'\n');args=['sbatch','--parsable','--output='+str(C/(name+'-%j.out')),'--error='+str(C/(name+'-%j.err'))]
 if dependency:args+=['--dependency='+dependency]
 return subprocess.check_output(args+[str(path)],text=True).strip().split(';')[0]
def launch(receipt):
 # Aggregate pilot includes all four gates: conservative for each single formal task.
 cpus=math.ceil(receipt['allocated_cpus']*1.5);mem=math.ceil(receipt['peak_process_tree_rss_bytes']*1.5/2**20);seconds=math.ceil(receipt['elapsed_seconds']*1.5);scratchbytes=math.ceil(receipt['peak_local_bytes']*1.5)
 save(C/'formal-resources.json',dict(cpus=cpus,memory_MiB=mem,time_seconds=seconds,scratch_bytes=scratchbytes,multiplier=1.5,basis='entire pilot: 4 FM gates plus one complete spiral band task'))
 jobs=[dict(index=i,job_id=batch('model-'+str(i),cpus,mem,seconds,'formal '+str(i))) for i in [0,1,3]];dep='afterok:'+':'.join(j['job_id'] for j in jobs);collector=batch('collect',cpus,mem,seconds,'collect',dep);save(C/'formal-submission.json',dict(tasks=jobs,collector=collector,concurrency_limit=None));save(E/'completion.json',dict(status='formal_submitted',pilot=receipt,formal_jobs=jobs,collector=collector))
if __name__=='__main__':
 if sys.argv[1]=='pilot':run(True,2)
 elif sys.argv[1]=='formal':run(False,int(sys.argv[2]))
 elif sys.argv[1]=='collect':
  import analyze
  analyze.main()
 elif sys.argv[1]=='submit':
  jid=batch('pilot',8,32768,4*3600,'pilot');save(C/'pilot-submission.json',dict(job_id=jid));print(jid)
