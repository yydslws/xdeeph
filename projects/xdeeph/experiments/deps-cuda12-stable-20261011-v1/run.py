"""One GPU, serial inference; all Hamiltonians and element arrays stay on node disk."""
from pathlib import Path
import os,sys,json,tomllib,subprocess,tempfile,shutil,csv,time,zipfile,io,hashlib,copy
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
sys.path[:0]=[str(B),str(R/'code')]
import numpy as np,tomli_w,h5py
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import npy,unpack,masked,partitions
from evaluation.smoothness.metrics import taylor_residual
OLD='/share/lws/environments/deeph-xlafix/bin/python';NEW='/share/lws/environments/deeph-cuda12-stable/bin/python'
FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
plan=json.loads((B/'plan.json').read_text());batch=json.loads((B.parent/'batch-dependence-20261010/manifest.json').read_text());test=json.loads((B.parent/'bs1-test-remeasure-20261010/manifest.json').read_text())

def save(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def write(name,rows):
 with (B/name).open('w',newline='') as f:
  fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def rel(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def env(py,precision='fp64',flags=FLAGS):
 e=os.environ.copy();e.pop('JAX_PLATFORMS',None);e.pop('JAX_PLATFORM_NAME',None)
 e.update(PYTHONPATH=str(B)+':'+str(R/'code'),PYTHONDONTWRITEBYTECODE='1',JAX_COMPILATION_CACHE_DIR=str(B/('jax-cache-stable' if py==NEW else 'jax-cache-old')),JAX_COMPILATION_CACHE_MAX_SIZE=str(8*2**30),JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES='none',JAX_ENABLE_X64='1' if precision=='fp64' else '0',XLA_FLAGS=flags,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',TMPDIR=str(S),XDG_CACHE_HOME=str(S/'cache'),MPLCONFIGDIR=str(S/'matplotlib'))
 return e

def inference(name,config,graph,py=NEW,bs=None,source=None,expected=None,profile=None,flags=FLAGS):
 d=S/name;d.mkdir();log=B/'logs'/name
 if log.exists():
  i=2
  while log.with_name(log.name+f'-attempt{i}').exists():i+=1
  log=log.with_name(log.name+f'-attempt{i}')
 log.mkdir(parents=True,exist_ok=False)
 cfg=copy.deepcopy(config);cfg['system']['device']='gpu*1'
 model=Path(cfg['model']['model_dir']);epoch=cfg['model']['load_model_epoch'];mode=cfg['model']['load_model_type'];runtime=d/'model';runtime.mkdir()
 for f in ['train.toml','variables.json']:shutil.copy2(model/f,runtime/f)
 for kind in ['params','states']:
  p=model/kind/f'{mode}.pytree'/f'epoch_{epoch}'
  if p.exists():shutil.copytree(p,runtime/kind/f'{mode}.pytree'/p.name)
 # NiBr2's accepted runtime config supplies the missing documented vr_focus_size.
 text=(runtime/'train.toml').read_text()
 if 'NiBr2' in str(model) and 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):
  (runtime/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
 inp=d/'inputs';(inp/'graph').mkdir(parents=True);(inp/'graph'/graph.name).symlink_to(graph)
 cfg['model']['model_dir']=str(runtime);cfg['data'].update(inputs_dir=str(inp),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=graph.name.split('.infer-')[0]
 if bs is not None:cfg['data']['dataloader']['batch_size']=bs
 (d/'config.toml').write_text(tomli_w.dumps(cfg));shutil.copy2(d/'config.toml',log/'config.toml')
 if source=='test':
  text=(B.parent/'bs1-test-remeasure-20261010/infer.py').read_text();a=text.index('D=Path(sys.argv[1])');b=text.index('import jax',a)
  text=text[:a]+"D=Path(sys.argv[1]);job=json.loads((D/'job.json').read_text());profile=json.loads((D/'profile.json').read_text())\n"+text[b:]
  save(d/'job.json',expected);save(d/'profile.json',profile)
 else:text=(B.parent/'batch-dependence-20261010/infer.py').read_text()
 text=text.replace("/share/lws/environments/deeph-xlafix/bin/deeph",str(Path(py).parent/'deeph'))
 (d/'infer.py').write_text(text)
 with (log/'inference.log').open('w') as f:r=subprocess.run([py,'-B',str(d/'infer.py'),str(d)],env=env(py,cfg['system']['float_type'],flags),stdout=f,stderr=subprocess.STDOUT)
 for f in ['runtime.json','actual-batches.json','sampler-order.json','loader-api.json']:
  if (d/f).exists():shutil.copy2(d/f,log/f)
 save(log/'exit.json',dict(returncode=r.returncode,finished=time.time()))
 if r.returncode:raise RuntimeError(f'{name}: inference failed, see {log}')
 runtime=json.loads((d/'runtime.json').read_text());assert all('cuda' in x.lower() or 'gpu' in x.lower() for x in runtime['devices']),runtime
 assert runtime['jax_enable_x64']==(cfg['system']['float_type']=='fp64')
 files={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')}
 assert files
 return d,files

def values(graph,files):
 rows=[];vv=[];blocks=[];valids=[]
 with zipfile.ZipFile(graph) as z:
  mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();common=int(npy(z,'__info__:common_orbital_num.npy'));ids=npy(z,'__info__:all_structure_id.npy')
  for i,sid in enumerate(ids):
   sid=str(sid);sm=npy(z,f'{i}:shape_mask.npy');keys=npy(z,f'{i}:edge_key.npy');counts=np.array([sum(2*int(l)+1 for l in mapping[int(a)]) for a in npy(z,f'{i}:x.npy')]);valid=[v.real.astype(bool) for v in decode_graph_labels((sm&npy(z,f'{i}:mask.npy')).astype(np.complex128),sm,keys,counts,common)];lab=decode_graph_labels(npy(z,f'{i}:label.npy'),sm,keys,counts,common);pred=read_hdf5_blocks(files[sid],keys,counts)
   v=np.concatenate([a[b] for a,b in zip(pred,valid)]);label=np.concatenate([a[b] for a,b in zip(lab,valid)]);assert np.isfinite(v).all()
   rows.append(dict(structure_id=sid,mae=float(np.mean(abs(v-label))),elements=len(v),dtype=str(v.dtype)));vv.append(v);blocks.append(pred);valids.append(valid)
 return rows,vv,blocks,valids

def cleanup(d):
 assert d.is_relative_to(S) and d.parent==S and not d.is_symlink();shutil.rmtree(d)
def t12():
 preds={};stats={};rows=[]
 for j in batch['jobs']:
  if j['task'] not in ['T1','T2']:continue
  # Use the final verified controlled-order pair-32 entry.
  if j['name'] in ['A-pair-32','B-pair-32']:continue
  config=tomllib.loads((Path(j['directory'])/'config.toml').read_text());p=batch['profiles'][j['profile']];g=Path(p['graph'])
  d,files=inference('stable-'+j['name'],config,g)
  rr,v,_,_=values(g,files);stats[j['name']]=rr
  stats[j['name']][0]['duplicate_max_relative_difference']=max(rel(u,v[0]) for u in v) if j['task']=='T1' else None
  idx=1 if 'reverse' in j['name'] else 0
  preds[j['name']]=v[idx];cleanup(d)
  print('DONE',j['name'],flush=True)
 for model in ['A','B']:
  base=preds[model+'-n1']
  for n in [1,2,3,4,5,6,8]:
   name=f'{model}-n{n}';old=next(x for x in csv.DictReader((B.parent/'batch-dependence-20261010/T1.csv').open()) if x['model']==model and int(x['n'])==n)
   rows.append(dict(model=model,n=n,new_relative_difference=rel(preds[name],base),old_relative_difference=float(old['relative_difference']),new_duplicate_max_relative_difference=stats[name][0]['duplicate_max_relative_difference'],new_DFT_MAE=float(np.mean([x['mae'] for x in stats[name]])),old_DFT_MAE=float(old['DFT_MAE'])))
 write('T1.csv',rows)
 t2=[]
 for model in ['A','B']:
  for name in ['n2','pair-32-ordered','pair-20','reverse-32']:
   v=preds[model+'-'+name];t2.append(dict(model=model,combination=name,relative_to_single=rel(v,preds[model+'-n1']),relative_to_duplicate=rel(v,preds[model+'-n2']),relative_to_pair32=rel(v,preds[model+'-pair-32-ordered'])))
 write('T2.csv',t2)
 # Preserve only node-local baseline until supercell statistic has been written.
 np.save(S/'A-n1.npy',preds['A-n1'])
 return rows,t2

def supercell():
 old=B.parent/'batch-dependence-20261010';g=Path(batch['profiles']['n1']['graph']);cfg=tomllib.loads((old/'jobs/A-n1/config.toml').read_text());d,files=inference('supercell-base',cfg,g);_,_,p,m=values(g,files);cleanup(d)
 sc=old/'T8/2x1x1';g=next((sc/'inputs/graph').glob('*.npz'));cfg=tomllib.loads((sc/'config.toml').read_text());d,files=inference('supercell-2x1x1',cfg,g);rr,_,sp,sm=values(g,files);refs=np.load(sc/'primitive-edge-map.npy');u=np.concatenate([p[0][i][m[0][i]] for i in refs]);v=np.concatenate([a[b] for a,b in zip(sp[0],sm[0])]);rows=[dict(model='A',cell='2x1x1',relative_prediction_difference=rel(v,u),old_relative_prediction_difference=0.026453591373843777,DFT_MAE=rr[0]['mae'])];write('supercell.csv',rows);cleanup(d);return rows

def bs1():
 rows=[];dtr=[]
 for x in plan['bs1']:
  cfg=tomllib.loads(Path(x['config']).read_text());cfg['model'].update(model_dir=x['model'],load_model_epoch=x['epoch'],load_model_type='best');cfg['system']['float_type']='fp64';g=Path(x['graph'])
  left,lf=inference('old-validation-'+x['id'],cfg,g,py=OLD);lr,lv,_,_=values(g,lf)
  right,rf=inference('stable-validation-'+x['id'],cfg,g);rr,rv,_,_=values(g,rf)
  for a,b,u,v in zip(lr,rr,lv,rv):rows.append(dict(model=x['id'],structure_id=a['structure_id'],max_absolute_difference=float(np.max(abs(v-u))),mean_absolute_difference=float(np.mean(abs(v-u))),relative_difference=rel(v,u),old_MAE=a['mae'],new_MAE=b['mae'],MAE_change=b['mae']-a['mae'],elements=a['elements']))
  write('bs1-consistency.csv',rows);cleanup(left);cleanup(right)
  # Reuse the new wide entry's scoring formula on stats-only, GPU outputs.
  info=x['wide_info'];g=Path(info['graph']);centers=[];direction_rows=[]
  for tag,py in [('old',OLD),('stable',NEW)]:
   d,files=inference(tag+'-wide-'+x['id'],cfg,g,py=py)
   with zipfile.ZipFile(g) as z:ei,ea,ek,shape,mask=[npy(z,f'0:{f}.npy') for f in ['edge_index','edge_attr','edge_key','shape_mask','mask']]
   can=partitions(ei,ea,ek)['full_canonical'];valid=shape&mask
   def load(r):return masked(unpack(files[r['state_id']],shape,ek),valid,can)
   center=load(next(r for r in info['records'] if r['kind']=='zero'));rs=[]
   for atom in info['magnetic_atoms']:
    for az in [0.,45.,90.,135.]:
     records=[r for r in info['records'] if r['kind']=='tangent' and r['atom']==atom and r['azimuth_deg']==az];assert len(records)==6
     se,res,response=taylor_residual(center,np.stack([load(r) for r in records]),np.array([r['sign']*r['absolute_step'] for r in records]));rs.append(se);direction_rows.append(dict(model=x['id'],environment=tag,structure=info['structure_id'],atom=atom,azimuth_deg=az,DTR=se))
   centers.append(float(np.mean(rs)));cleanup(d)
  dtr.append(dict(model=x['id'],structure=info['structure_id'],old_wide_DTR=centers[0],new_wide_DTR=centers[1],absolute_change=centers[1]-centers[0],relative_change=(centers[1]-centers[0])/centers[0]));write('bs1-wide-dtr.csv',dtr);write('wide-directions-'+x['id']+'.csv',direction_rows)
 return rows,dtr

def bs4():
 rows=[]
 for model in test['models']:
  if model['name'] not in ['batch-4','wide-batch-4','wide-batch-4-long']:continue
  for bs in [1,4]:
   job=next(x for x in test['jobs'] if x['model_key']==model['key'] and x['bs']==bs);p=test['profiles'][job['profile']];g=Path(p['graph']);cfg=tomllib.loads((Path(job['directory'])/'config.toml').read_text());cfg['model']['model_dir']=model['model_path']
   d,files=inference('stable-test-'+model['name']+f'-bs{bs}',cfg,g,source='test',expected=job,profile=p)
   rr,v,_,_=values(g,files);assert len(rr)==196
   write('test-'+model['name']+f'-bs{bs}-per-structure.csv',rr)
   old=next(x for x in csv.DictReader((B.parent/'bs1-test-remeasure-20261010/summary.csv').open()) if x['model']==model['name'] and x['material']=='CrI3')
   rows.append(dict(model=model['name'],inference_bs=bs,structures=len(rr),precision=cfg['system']['float_type'],test_MAE_structure_mean=float(np.mean([x['mae'] for x in rr])),test_MAE_pooled=sum(x['mae']*x['elements'] for x in rr)/sum(x['elements'] for x in rr),old_test_MAE=float(old['bs1_structure_mean'] if bs==1 else old['train_bs_structure_mean'])));write('bs4-retest.csv',rows);cleanup(d)
 return rows

if __name__=='__main__':
 # Never fall back to shared storage for raw Hamiltonians.
 fs=json.loads(subprocess.check_output(['findmnt','-J','-T','/tmp','-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0];share=json.loads(subprocess.check_output(['findmnt','-J','-T','/share','-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
 assert fs['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and fs['source']!=share['source'],fs
 assert shutil.disk_usage('/tmp').free>60*2**30
 S=Path(tempfile.mkdtemp(prefix='deps-cuda12-stable-',dir='/tmp'));save(B/'scratch.json',dict(path=str(S),filesystem=fs,node=os.uname().nodename,job_id=os.getenv('SLURM_JOB_ID')))
 (B/'logs').mkdir(exist_ok=True)
 try:
  g=Path(batch['profiles']['n1']['graph']);cfg=tomllib.loads((Path(batch['jobs'][0]['directory'])/'config.toml').read_text())
  d,files=inference('smoke-flags',cfg,g);rr,*_=values(g,files);save(B/'smoke.json',dict(success=True,rows=rr,runtime=json.loads((d/'runtime.json').read_text())));cleanup(d)
  # Check the unpatched library without the two workaround flags; inference only.
  try:
   d,files=inference('smoke-default-xla',cfg,g,flags='');rr,*_=values(g,files);save(B/'xlafix-probe.json',dict(success=True,flags='',rows=rr,limitation='single inference; no training was performed'));cleanup(d)
  except Exception as e:save(B/'xlafix-probe.json',dict(success=False,error=repr(e)))
  t12();supercell();bs1();bs4();save(B/'execution.json',dict(done=True,finished=time.time()))
 except Exception as e:save(B/'execution.json',dict(done=False,error=repr(e),finished=time.time()));raise
