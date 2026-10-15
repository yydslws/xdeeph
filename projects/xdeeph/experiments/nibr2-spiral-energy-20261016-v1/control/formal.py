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
 return dict(direction=direction,fraction=str(f),q_fractional=q,matrix=matrix,plane=plane,atoms=3*d)

def initial():
 gate();tasks=[]
 for mi,m in enumerate(w.MODELS):
  for direction in ['GM','GK']:
   available=fractions(direction);end=available[-1];selected=sorted({min(available,key=lambda f:abs(f-end*i/14)) for i in range(15)})
   for j,f in enumerate(selected):tasks.append(dict(model_index=mi,stage='coarse',k_double=j in [0,len(selected)//2,len(selected)-1],**point(direction,f)))
   for f in [selected[0],selected[len(selected)//2],selected[-1]]:tasks.append(dict(model_index=mi,stage='plane',k_double=False,**point(direction,f,plane='proper_screw')))
 submit_stage(tasks,'coarse')

def make_spiral(base,t):
 a=matrix_graph(base,t['matrix'],'z',1.3833400011062622)[0];plat=np.array(load(w.geo.OLD/'preflight.json')['primitive_lattice_A']);b=2*np.pi*np.linalg.inv(plat).T;q=np.array(t['q_fractional'])@b
 normal=np.cross(plat[0],plat[1]);normal/=np.linalg.norm(normal);direction=np.array([1,0,0]) if t['direction']=='GM' else np.array([2,-1,0]);e1=direction@b;e1-=np.dot(e1,normal)*normal;e1/=np.linalg.norm(e1);u=e1 if t['plane']=='cycloidal' else np.cross(normal,e1)
 ni=a['x']==28;phase=(a['pos'][ni]-base['pos'][0])@q;v=np.cos(phase)[:,None]*u+np.sin(phase)[:,None]*normal;a['magmom']=np.zeros((len(a['x']),4));a['magmom'][ni,0]=1;a['magmom'][ni,1]=1.3833400011062622;a['magmom'][ni,2]=np.rad2deg(np.arccos(np.clip(v[:,2],-1,1)));a['magmom'][ni,3]=np.rad2deg(np.arctan2(v[:,1],v[:,0]));a['structure_id']=np.array('spiral')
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
 gate();t=load(C/(stage+'-tasks.json'))[index];resources=load(C/'formal-resources.json');job=os.environ['SLURM_JOB_ID'];dest=E/'tasks'/(stage+'-'+str(index).zfill(4));dest.mkdir(parents=True);reg=dest/'reservation';reg.mkdir();res=w.Reservation(resources['scratch_reserve_bytes'],reg);scratch=Path(tempfile.mkdtemp(prefix='nibr2-spiral-'+job+'-',dir='/tmp'));(scratch/'.owned-task').write_text(job);(scratch/'jax-cache').mkdir();w.scratch=scratch;w.started=time.time();w.mon=w.Monitor(scratch);res.start(scratch);started=time.time();result=dict(status='running',task=t,job_id=job,hostname=__import__('socket').gethostname())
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
    rows=sorted([r for r in allrows if r['task']['model_index']==mi and r['task']['direction']==direction and r['task']['plane']=='cycloidal'],key=lambda r:Fraction(r['task']['fraction']));best=min(range(len(rows)),key=lambda i:rows[i]['energy']['energy_meV_per_Ni']);f0=Fraction(rows[best]['task']['fraction']);lo=Fraction(rows[max(0,best-1)]['task']['fraction']);hi=Fraction(rows[min(len(rows)-1,best+1)]['task']['fraction']);used={Fraction(r['task']['fraction']) for r in rows};available=[f for f in fractions(direction) if lo<=f<=hi and f not in used];selected=sorted(sorted(available,key=lambda f:abs(f-f0))[:6]);assert len(selected)==6
    for f in selected:fine.append(dict(model_index=mi,stage='refined',k_double=False,**point(direction,f)))
  submit_stage(fine,'refined')
 else:finish(allrows)

def finish(allrows):
 raise RuntimeError('Final aggregation has not yet been implemented; do not mark complete')
if __name__=='__main__':
 if sys.argv[1]=='initial':initial()
 elif sys.argv[1]=='task':task(sys.argv[2],int(sys.argv[3]))
 elif sys.argv[1]=='collect':collect(sys.argv[2])
