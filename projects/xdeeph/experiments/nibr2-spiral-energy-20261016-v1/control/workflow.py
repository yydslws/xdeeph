import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=os.environ.get('SLURM_CPUS_PER_TASK','8'))
import sys,json,csv,zipfile,time,tempfile,shutil,subprocess,hashlib,socket,ast,fcntl,threading,math,traceback,itertools,tomllib
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-spiral-energy-20261016-v1';C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python';GRAPH=Path('/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')
os.environ['MPLCONFIGDIR']=str(C/'mpl')
sys.path[:0]=[str(C),str(R/'code'),str(R/'control/storage-slim-20261011/v2')]
import numpy as np,psutil,tomli_w,h5py
import geometry as geo
import storage_slim as slim
from evaluation import physical_consistency as pc
from scipy import linalg
slim.BASE=E;slim.CACHE=C/'unused-cache';save=slim.save;load=lambda p:json.loads(Path(p).read_text());sha=slim.sha
source=(R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py').read_text()
for node in ast.parse(source).body:
 if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in ['tree_bytes','Reservation']:exec(compile(ast.Module(body=[node],type_ignores=[]),'<Reservation>','exec'),globals())
MODELS=load(C/'models.json');checks=dict(Br=[],consistency=[],k_convergence=[]);timings=[]
class StopExperiment(Exception):pass
class Monitor:
 def __init__(self,p):self.p=p;self.peak_bytes=0;self.peak_rss=0;self.stop=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def sample(self):
  self.peak_bytes=max(self.peak_bytes,tree_bytes(self.p));rss=0
  for p in [psutil.Process()]+psutil.Process().children(recursive=True):
   try:rss+=p.memory_info().rss
   except psutil.Error:pass
  self.peak_rss=max(self.peak_rss,rss)
 def run(self):
  while not self.stop.wait(.5):self.sample()
 def close(self):self.sample();self.stop.set();self.thread.join()

def protect_after():
 before=load(C/'sha256-before.json');after={p:sha(p) if Path(p).is_file() else None for p in before};save(C/'sha256-after.json',after)
 roots=load(C/'protected-roots.json');extra=sorted({str(p) for r in roots for p in Path(r).rglob('*') if p.is_file()}-set(before));changed=[p for p,h in before.items() if after[p]!=h]
 result=dict(unchanged=not changed and not extra,file_count=len(before),changed=changed,added=extra,before_manifest_sha256=sha(C/'sha256-before.json'),after_manifest_sha256=sha(C/'sha256-after.json'));save(C/'preservation-check.json',result);return result

def model_copy(m):
 d=scratch/m['id'];d.mkdir()
 for n in ['train.toml','variables.json']:shutil.copy2(Path(m['source'])/n,d/n)
 for kind in ['params','states']:
  p=Path(m['source'])/kind/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}"
  if p.exists():shutil.copytree(p,d/kind/f"{m['kind']}.pytree"/p.name)
 text=(d/'train.toml').read_text()
 if 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):(d/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
 return d

def infer(m,model,records,tag,reference=None,observe=True):
 d=scratch/tag;d.mkdir();graph=geo.write_graph(d/'inputs/graph'/f'{tag}.infer-HSwithM.memory.npz',meta,records)
 geo.MODEL=m;cfg=geo.config(model,1);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag;cfg['system']['note']='NiBr2 spiral energy CPU fp64 batch_size=1'
 (d/'inputs/.jax_jit_cache').symlink_to(scratch/'jax-cache',target_is_directory=True);(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(observe=observe,corrected=reference is not None,padding_reference=reference))
 env={**os.environ,'TMPDIR':str(scratch),'TMP':str(scratch),'TEMP':str(scratch),'XDG_CACHE_HOME':str(scratch/'cache'),'MPLCONFIGDIR':str(scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(scratch/'jax-cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':str(8*2**30),'PYTHONPATH':str(R/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(R/'code')}
 print('INFER',tag,flush=True);save(C/('progress-'+tag+'.json'),dict(job_id=os.environ['SLURM_JOB_ID'],current=tag,elapsed_seconds=time.time()-started));t=time.time()
 with (C/(tag+'.log')).open('w') as f:subprocess.run([PY,'-B',str(C/'runner.py'),str(d/'config.toml'),str(d/'runtime.json'),str(d/'options.json')],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
 runtime=load(d/'runtime.json');assert runtime['x64'] and all('cpu' in v.lower() for v in runtime['devices']);pred={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(pred)=={str(a['structure_id']) for a in records}
 receipt=dict(code_sha256={name:sha(C/name) for name in ['runner.py','workflow.py','geometry.py']},tag=tag,model=m['id'],job_id=os.environ['SLURM_JOB_ID'],seconds=time.time()-t,runtime=runtime,configuration=cfg,graph_sha256=sha(graph),raw=[dict(structure=sid,bytes=p.stat().st_size,sha256=sha(p)) for sid,p in pred.items()]);save(C/(tag+'-receipt.json'),receipt);timings.append(dict(tag=tag,seconds=receipt['seconds'],structures=len(records),max_atoms=max(len(a['x']) for a in records)));mon.sample()
 return d,graph,pred,runtime

def discard(d):
 assert d.parent==scratch and d.is_dir() and not d.is_symlink();mon.sample();shutil.rmtree(d)

def blocks(graph,p):
 with zipfile.ZipFile(graph) as z:
  keys=geo.rd(z,'0:edge_key');x=geo.rd(z,'0:x');mapping=geo.rd(z,'__info__:elements_orbital_map').item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(v)]) for v in x]);common=int(geo.rd(z,'__info__:common_orbital_num'));sb=pc.decode_spatial_overlap(geo.rd(z,'0:overlap'),keys,counts,common);lat=geo.rd(z,'0:lattice')
 with h5py.File(p) as f:assert f['entries'].dtype==np.dtype('complex128')
 hb=pc.read_hdf5_blocks(p,keys,counts);return hb,keys,counts,lat,sb,int(np.sum(x==28))

def energy(g,grid):
 hb,keys,counts,lat,sb,n=g;points=np.array([[i/grid[0],j/grid[1],0.] for i in range(grid[0]) for j in range(grid[1])]);acc=[];t=time.time();qmax=0.;smin=1e99
 for k in points:
  hk,sk,quality=pc.assemble_bloch(hb,keys,counts,lat,k[None],sb);h,s=hk[0],sk[0];qmax=max(qmax,quality['H_k'][0]['max_abs']);ev=linalg.eigh((h+h.conj().T)/2,(s+s.conj().T)/2,eigvals_only=True,check_finite=False,driver='gvd');assert np.isfinite(ev).all();acc.append(float(ev[:32*n].sum()));mon.sample()
 result=dict(energy_meV_per_Ni=float(np.mean(acc)*1000/n),k_grid=list(grid),k_count=len(points),occupied=32*n,Ni=n,seconds=time.time()-t,hermitian_max_abs_eV=qmax);print('ENERGY',result,flush=True);return result

def spiral(base,dims,qfrac,direction='GM',plane='cycloidal',original=False):
 if original:a={k:np.copy(v) for k,v in base.items()}
 else:a=geo.fm_graph(base,dims,'z',1.3833400011062622)[0]
 plat=np.array(load(geo.OLD/'preflight.json')['primitive_lattice_A']);recip=2*np.pi*np.linalg.inv(plat).T;axis=np.array([1.,0.,0.]) if direction=='GM' else np.array([2.,1.,0.]);q=np.array(qfrac)@recip
 normal=np.cross(plat[0],plat[1]);normal/=np.linalg.norm(normal);e1=axis@recip;e1-=np.dot(e1,normal)*normal;e1/=np.linalg.norm(e1);e3=normal;e2=np.cross(e3,e1)
 ni=a['x']==28;phase=(a['pos'][ni]-base['pos'][0])@q;u=e1 if plane=='cycloidal' else e2;v=np.cos(phase)[:,None]*u+np.sin(phase)[:,None]*e3
 a['magmom']=np.zeros((len(a['x']),4));a['magmom'][ni,0]=1;a['magmom'][ni,1]=1.3833400011062622;a['magmom'][ni,2]=np.rad2deg(np.arccos(np.clip(v[:,2],-1,1)));a['magmom'][ni,3]=np.rad2deg(np.arctan2(v[:,1],v[:,0]));a['structure_id']=np.array('spiral');assert len(a['x'])<=108
 lat=a['lattice'].reshape(3,3);assert np.max(abs(np.exp(1j*(lat@q))-1))<1e-10
 return a

def one(m,model,base,dims,q,tag,pref,grid,original=False,formal=False):
 a=spiral(base,dims,q,original=original);d,graph,pred,runtime=infer(m,model,[a],tag,None if formal else pref,observe=not formal);g=blocks(graph,pred['spiral']);r=energy(g,grid);discard(d);return r

def pilot():
 global started,scratch,mon,meta
 started=time.time();assert os.environ.get('SLURM_JOB_ID');assert socket.gethostname()!='qdd10nb24a01g1';assert int(os.environ.get('SLURM_CPUS_PER_TASK'))==8
 est=load(C/'space-estimate.json')
 if est['share_estimated_bytes']>20*2**30 and '--confirm-over-20gib' not in sys.argv:raise RuntimeError('requires --confirm-over-20gib')
 reg=C/('pilot-reservation-'+os.environ['SLURM_JOB_ID']);reg.mkdir();reservation=Reservation(est['pilot_local_reserve_bytes'],reg);scratch=Path(tempfile.mkdtemp(prefix='nibr2-spiral-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));token=os.urandom(16).hex();(scratch/'.owned-task').write_text(token);(scratch/'jax-cache').mkdir();reservation.start(scratch);mon=Monitor(scratch);status='running';reason=None
 save(C/'scratch.json',dict(path=str(scratch),hostname=socket.gethostname(),job_id=os.environ['SLURM_JOB_ID']))
 try:
  with zipfile.ZipFile(GRAPH) as z:
   meta=geo.metadata(z);ids=list(map(str,geo.rd(z,'__info__:all_structure_id')));base=geo.payload(z,ids.index('103'));cal=[geo.payload(z,ids.index(s)) for s in geo.validation()[:16]]
  for m in MODELS:
   model=model_copy(m);mid=m['id'];a=dict(base);b=dict(base);b['magmom']=base['magmom'].astype(float).copy();b['magmom'][base['x']==35]=0
   d,g,p,_=infer(m,model,[a],mid+'-Br-formal',observe=False);h0=blocks(g,p['103'])[0];discard(d)
   d,g,p,_=infer(m,model,[b],mid+'-Br-zero',observe=False);h1=blocks(g,p['103'])[0];u=np.concatenate([v.ravel() for v in h0]);v=np.concatenate([v.ravel() for v in h1]);rel=float(np.linalg.norm(v-u)/np.linalg.norm(u));discard(d)
   row=dict(model=mid,relative_difference=rel,threshold=1e-12,passed=rel<=1e-12);checks['Br'].append(row);save(E/'checks.json',checks)
   if not row['passed']:raise StopExperiment('Br磁矩置零影响预测，按用户要求停止；未自行选择Br规则。')
   # Calibration preserves the untouched 16 validation structures, batch_size=1.
   d,g,p,rt=infer(m,model,cal,mid+'-padding-C16');assert len(rt['norms'])==16
   pref={}
   for rows in rt['norms']:
    assert len(rows)==6
    for r in rows:pref.setdefault(r['path'],{}).setdefault(r['sector'],[]).append(r['Qpad'])
   pref={path:{s:float(np.mean(vals)) for s,vals in sectors.items()} for path,sectors in pref.items()};save(C/('padding-reference-'+mid+'.json'),dict(structures=[str(a['structure_id']) for a in cal],batch_size=1,reference=pref,per_structure_norms=rt['norms']));discard(d)
   # Exactly equivalent folding of primitive meshes: LCM(3,6,4)=12 by 12.
   fm={}
   for dims in [(3,3),(6,1),(4,1)]:fm[dims]=one(m,model,base,dims,[0,0,0],mid+'-FM-'+str(dims[0])+'x'+str(dims[1]),pref,(12//dims[0],12//dims[1]))
   err=max(abs(r['energy_meV_per_Ni']-fm[(3,3)]['energy_meV_per_Ni']) for r in fm.values());check=dict(model=mid,test=1,description='FM 3x3,6x1,4x1; primitive grid 12x12',energies={str(k):v for k,v in fm.items()},maximum_difference_meV_per_Ni=err,threshold=1e-4,passed=err<=1e-4);checks['consistency'].append(check);save(E/'checks.json',checks)
   if not check['passed']:raise StopExperiment(mid+' 铁磁超胞一致性检查1未通过')
   # q=(1/3,0): primitive period 3; reference path is untouched native inference.
   rr={}
   for dims,orig,formal in [((3,3),True,True),((3,1),False,False),((6,1),False,False)]:rr[dims]=one(m,model,base,dims,[1/3,0,0],mid+'-spiral-check-'+str(dims[0])+'x'+str(dims[1]),pref,(12//dims[0],12//dims[1]),original=orig,formal=formal)
   for test,k0,k1 in [(2,(3,3),(3,1)),(3,(3,1),(6,1))]:
    err=abs(rr[k0]['energy_meV_per_Ni']-rr[k1]['energy_meV_per_Ni']);check=dict(model=mid,test=test,q_fractional=[1/3,0,0],energies={str(k):v for k,v in rr.items()},difference_meV_per_Ni=err,threshold=1e-4,passed=err<=1e-4);checks['consistency'].append(check);save(E/'checks.json',checks)
    if not check['passed']:raise StopExperiment(mid+' 螺旋一致性检查'+str(test)+'未通过')
   shutil.rmtree(model)
  # Largest allowed cell, measured inside this same pilot allocation.
  m=MODELS[2];model=model_copy(m);pref=load(C/('padding-reference-'+m['id']+'.json'))['reference']
  sample=one(m,model,base,(36,1),[1/36,0,0],m['id']+'-resource-108atoms',pref,(1,12))
  save(C/'pilot-largest-cell.json',sample);shutil.rmtree(model)
  status='pilot_checks_passed'
 except StopExperiment as ex:status='stopped_precondition';reason=str(ex)
 except BaseException as ex:status='failed';reason=repr(ex);save(C/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc()))
 finally:
  mon.close();reservation.peak=max(reservation.peak,mon.peak_bytes);reservation.close();preserve=protect_after()
  completion=dict(status=status,reason=reason,job_id=os.environ['SLURM_JOB_ID'],elapsed_seconds=time.time()-started,peak_local_bytes=mon.peak_bytes,peak_process_tree_rss_bytes=mon.peak_rss,sha256=preserve,cpu_only=True,training=False,hostname=socket.gethostname(),allocated_cpus=8,allocated_memory_GiB=32,time_limit_hours=4,scratch=str(scratch),timings=timings)
  assert (scratch/'.owned-task').read_text()==token;shutil.rmtree(scratch);completion['scratch_deleted']=not scratch.exists();completion['share_retained_bytes']=tree_bytes(E);save(E/'completion.json',completion);save(E/'checks.json',checks)
  report=['# 结论','',reason or '试点一致性检查通过，待完成代表性最大超胞资源实测后提交正式任务。','',f'状态：{status}。CPU Slurm 作业 {completion["job_id"]}；没有使用 GPU、没有训练。','', 'Br检查：原始验证结构103的正式预测与将全部Br磁矩置零的正式预测比较，使用全部Hamiltonian矩阵元的Frobenius相对差，阈值1e-12。']
  report += [f'- {r["model"]}：{r["relative_difference"]:.12g}，通过={r["passed"]}。' for r in checks['Br']]
  report += ['', '能量按占据32×Ni数条本征值之和、对k点平均、除以Ni数并乘1000，单位meV/Ni。一致性比较用同一12×12原胞网格的严格折叠；3×3、6×1、4×1分别为4×4、2×12、3×12。']
  report += [f'- {r["model"]} 检查{r["test"]}：差值 {r.get("maximum_difference_meV_per_Ni",r.get("difference_meV_per_Ni")):.12g} meV/Ni，通过={r["passed"]}。' for r in checks['consistency']]
  report += ['', '如前置条件失败，未运行正式能量曲线、加密、螺旋面比较或J拟合；没有可报告的最低波矢、周期或J数值。没有DFT对照。训练数据分不开第一、第三近邻，任何螺旋外推均需注明这一限制。','',f'耗时{completion["elapsed_seconds"]:.1f}秒；进程树峰值内存{mon.peak_rss/2**30:.3f}GiB；本地scratch峰值{mon.peak_bytes/2**30:.3f}GiB。只删除本任务生成的scratch。保护SHA256一致={preserve["unchanged"]}，文件数{preserve["file_count"]}。HANDOFF未修改。']
  (E/'report.md').write_text('\n'.join(report)+'\n')
  for name,header in [('E-q.csv','model,direction,q,supercell,energy_meV_per_Ni,relative_energy_meV_per_Ni\n'),('fit.csv','model,J1,J2,J3,J13,residual_RMSE_meV_per_Ni\n')]:
   if not (E/name).exists():(E/name).write_text(header)
  print(json.dumps(completion,ensure_ascii=False),flush=True)
 if status=='failed':raise RuntimeError(reason)
if __name__=='__main__':pilot()
