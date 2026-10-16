from base import *
from evaluation.physical_consistency import read_hdf5_blocks
import csv
J=R/'experiments/cri3-exchange-j-20261016-v1'; A=R/'experiments/accuracy-vs-paper-20261016-v1'; N=R/'experiments/j-error-decomposition-20261012-v2'
def load(p):return json.loads(Path(p).read_text())
def csvout(p,rows):
 if not rows:return
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def csvread(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def prepare():
 models=load(J/'control/models.json');files={geom.GRAPH,R/'AGENTS.md',R/'HANDOFF.md',Path('/share/lws/AGENTS.md'),R/'code/evaluation/physical_consistency.py',R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml'}
 for m in models:
  files.update(p for p in Path(m['source']).rglob('*') if p.is_file());files.add(Path(m['source']).parent/'dataset_split.json')
 for p in [J/'control',A/'control',N/'control']:
  files.update(q for q in p.glob('*.py'))
 for p in [J/'control/models.json',J/'control/groups.json',J/'control/features.npz',J/'control/graph-meta.npz',J/'band-energies.csv',J/'fit.csv',J/'report.md',J/'control/reservation.py',J/'audit-one-structure/receipt.json',J/'audit-one-structure/hamiltonian_pred.h5',A/'mae-variants.csv',A/'per-structure.csv',A/'report.md',N/'results.md',R/'experiments/cri3-nanotube-bands-paper-20261016-v1/control/geometry.py',R/'experiments/cri3-nanotube-bands-paper-20261016-v1/fonts/wqy/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']:files.add(p)
 files.update((J/'overlap').glob('*.npz'));save(C/'sha256-before.json',{str(p):sha(p) for p in sorted(files)})
 for name in ['models.json','groups.json','features.npz','graph-meta.npz']:shutil.copy2(J/'control'/name,C/name)
 splits=[load(Path(m['source']).parent/'dataset_split.json') for m in models];assert all(s==splits[0] for s in splits);split=splits[0];held=set(split['validate'])|set(split['test']);assert len(held)==392
 groups={g:[a for a in items if a['id'] in held] for g,items in load(C/'groups.json').items()};groups={g:v for g,v in groups.items() if v};save(C/'heldout-groups.json',groups)
 maxn=max(map(len,groups.values()));pilotgroup=next(g for g,v in groups.items() if len(v)==maxn);save(C/'pilot-group.json',dict(group=pilotgroup,structures=maxn))
 # Audit is rerun separately in the same pilot, including if it lies outside heldout.
 estimate=350*2**20;save(C/'space-estimate.json',dict(retained_upper_bound_bytes=estimate,threshold_bytes=20*2**30,requires_confirm_over_20gib=estimate>20*2**30,raw_H='node-local scratch only; no new raw audit retained'))
 if estimate>20*2**30 and '--confirm-over-20gib' not in sys.argv:raise RuntimeError('requires --confirm-over-20gib')
 save(C/'prepared.json',dict(passed=True,protected_files=len(files),heldout_count=len(held),test_count=len(split['test']),pilot_group=pilotgroup))

def spinparts(b):
 n,m=b.shape[0]//2,b.shape[1]//2;t=(b[:n,:m]+b[n:,m:])/2;scalar=linalg.block_diag(t,t);return scalar,b-scalar
ORBS14=np.array(['s']*3+['p']*6+['d']*5);ORBS19=np.r_[ORBS14,['d']*5]
def categories(key,x,counts):
 i,j=key[3:];ni,nj=counts[i],counts[j]
 if i==j and np.all(key[:3]==0):
  el='Cr' if x[i]==24 else 'I';o=ORBS14 if ni==14 else ORBS19;out={}
  for a,b in [('s','s'),('p','p'),('d','d'),('s','p'),('s','d'),('p','d')]:
   mask=((o[:,None]==a)&(o[None,:]==b))|((o[:,None]==b)&(o[None,:]==a));out[el+'_onsite_'+(a if a==b else a+b)]=np.tile(mask,(2,2))
  return out
 els=sorted([int(x[i]),int(x[j])]);name='Cr-Cr_hopping' if els==[24,24] else 'I-I_hopping' if els==[53,53] else 'Cr-I_hopping';return {name:np.ones((2*ni,2*nj),bool)}

def decompose(rec,pred,replacements=None):
 keys=rec['edge_key'];counts=np.where(rec['x']==24,14,19);dft=decode_graph_labels(rec['label'],rec['shape_mask'],keys,counts);skeys,_,sb=overlap(str(rec['structure_id']).split('_')[0]);lookup={tuple(k):s for k,s in zip(skeys,sb)};S=[lookup[tuple(k)] for k in keys];sblocks=[linalg.block_diag(s,s) for s in S];deltas=[p-d for p,d in zip(pred,dft)];off=np.r_[0,np.cumsum(counts*2)];cat=[categories(k,rec['x'],counts) for k in keys];names=sorted({name+'__'+spin for d in cat for name in d for spin in ['scalar','spin']});bn={n:i for i,n in enumerate(names)};bins=np.zeros((2,len(names)));true=np.zeros(2);baseenergy=np.zeros(2);pe=np.zeros(2);testerrors=[];directlinear=np.zeros(2);ortho=0.;gap112=float('inf');replener={v:np.zeros(2) for v in (replacements or [])}
 # Density is in the nonorthogonal AO basis: P=Cocc Cocc†, with C†SC=I.
 for a,b in itertools.product(range(6),repeat=2):
  k=np.array([a/6,b/6,0]);h,_=assemble(keys,counts,dft,k,True);s,_=assemble(keys,counts,sblocks,k,True);hp,_=assemble(keys,counts,pred,k,True);ev,c=linalg.eigh(h,s,subset_by_index=[0,280],driver='gvx',check_finite=False);pv=linalg.eigvalsh(hp,s,subset_by_index=[0,280],driver='gvx',check_finite=False);gap112=min(gap112,float(ev[112]-ev[111]));ortho=max(ortho,float(abs(c.conj().T@s@c-np.eye(281)).max()))
  baseenergy+=np.array([ev[:280].sum(),ev[112:280].sum()])/36;pe+=np.array([pv[:280].sum(),pv[112:280].sum()])/36
  for wi,lo in enumerate([0,112]):
   v=c[:,lo:280];density=v@v.conj().T;total=0.
   for e,(key,delta,ca) in enumerate(zip(keys,deltas,cat)):
    i,j=key[3:];sensitivity=np.exp(2j*np.pi*k@key[:3])*density[off[j]:off[j+1],off[i]:off[i+1]].T;total+=float(np.sum(sensitivity*delta).real)/36
    scalar,spin=spinparts(delta)
    for name,mask in ca.items():
     for sn,part in [('scalar',scalar),('spin',spin)]:bins[wi,bn[name+'__'+sn]]+=float(np.sum(sensitivity[mask]*part[mask]).real)/36
   directlinear[wi]+=total;testerrors.append(abs(total-(np.einsum('ij,ji->',density,hp-h).real/36)))
  for selection in replener:
   fixed=[]
   for p,delta,ca in zip(pred,deltas,cat):
    correction=np.zeros_like(delta)
    for full in selection.split('+'):
     name,sn=full.split('__');part=spinparts(delta)[0 if sn=='scalar' else 1]
     if name in ca:correction+=part*ca[name]
    fixed.append(p-correction)
   hr,_=assemble(keys,counts,fixed,k,True);rv=linalg.eigvalsh(hr,s,subset_by_index=[0,280],driver='gvx',check_finite=False);replener[selection]+=np.array([rv[:280].sum(),rv[112:280].sum()])/36
 binerror=float(np.max(abs(bins.sum(axis=1)-directlinear)));assert binerror<1e-7,('bin completeness',binerror)
 true=pe-baseenergy;assert max(testerrors)<1e-7 and ortho<1e-8,(max(testerrors),ortho)
 return names,bins,true,baseenergy,pe,replener,dict(bin_sum_max_error_eV=binerror,contraction_max_error_eV=max(testerrors),S_orthogonality_max_error=ortho,gap_112_113_min_eV=gap112)

def process(rec,pred,source,mode,oldref,reference,replacements=None):
 sid=str(rec['structure_id']);keys=rec['edge_key'];counts=np.where(rec['x']==24,14,19);dft=decode_graph_labels(rec['label'],rec['shape_mask'],keys,counts);valid=[v.real.astype(bool) for v in decode_graph_labels((rec['shape_mask']&rec['mask']).astype(complex),rec['shape_mask'],keys,counts)];vv=np.concatenate([(p-d)[v] for p,d,v in zip(pred,dft,valid)]);row=dict(source=source,structure_id=sid,valid_n=len(vv),valid_abs_sum_eV=float(abs(vv).sum()),MAE_meV=float(abs(vv).mean()*1000),reference_MAE_meV='',absolute_difference_meV='',passed=True,audit_max_abs_eV='')
 if (source,sid) in reference:
  r=reference[(source,sid)];ref=float(r['valid_abs_sum_eV'])/float(r['valid_n'])*1000;row.update(reference_MAE_meV=ref,absolute_difference_meV=abs(row['MAE_meV']-ref),passed=abs(row['MAE_meV']-ref)<1e-7)
 audit=load(J/'audit-one-structure/receipt.json')
 if source==audit['source'] and sid==audit['structure_id']:
  aa=read_hdf5_blocks(J/'audit-one-structure/hamiltonian_pred.h5',keys,counts);err=max(float(abs(p-a).max()) for p,a in zip(pred,aa));row['audit_max_abs_eV']=err;row['passed']=row['passed'] and err<1e-9
 if mode=='check':return row,[],[],[]
 names,bins,true,de,pe,repl,checks=decompose(rec,pred,replacements);bs=[];cl=[];rr=[]
 for wi,kind in enumerate(['all_occupied','valence']):
  total=float(bins[wi].sum());exact=float(true[wi]);old=oldref[(sid,source,kind)]-oldref[(sid,'DFT',kind)]
  cl.append(dict(source=source,structure_id=sid,geometry=sid.split('_')[0],band_range=kind,exact_error_eV=exact,first_order_sum_eV=total,linear_over_exact=total/exact if abs(exact)>1e-12 else '',remainder_eV=exact-total,DFT_energy_eV=float(de[wi]),model_energy_eV=float(pe[wi]),old_exact_error_eV=old,old_error_difference_eV=exact-old,**checks))
  for name,value in zip(names,bins[wi]):bs.append(dict(source=source,structure_id=sid,geometry=sid.split('_')[0],band_range=kind,bin=name,contribution_eV=float(value)))
  for sel,values in repl.items():rr.append(dict(source=source,structure_id=sid,geometry=sid.split('_')[0],band_range=kind,replaced_bins=sel,energy_eV=float(values[wi]),DFT_energy_eV=float(de[wi]),original_model_energy_eV=float(pe[wi])))
 return row,bs,cl,rr

def infer(source,items,scratch,dest):
 with zipfile.ZipFile(geom.GRAPH) as z:records=[record(z,a['index']) for a in items]
 paths={}
 if source!='DFT':
  model=next(m for m in json.loads((C/'models.json').read_text()) if m['id']==source);mp=Path(model['source']);runtime=scratch/'model';runtime.mkdir()
  for name in ['train.toml','variables.json']:shutil.copy2(mp/name,runtime/name)
  for kind in ['params','states']:
   p=mp/kind/'best.pytree'/f'epoch_{model["epoch"]}';shutil.copytree(p,runtime/kind/'best.pytree'/p.name)
  d=scratch/'inference';d.mkdir();ids=[a['id'] for a in items]
  with np.load(C/'graph-meta.npz',allow_pickle=True) as a:meta={k:a[k] for k in a.files}
  geom.write_graph(d/'inputs/graph/exchange.infer-HwithM.memory.npz',meta,records,ids)
  cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['system'].update(device='cpu',float_type='fp64');cfg['model'].update(model_dir=str(runtime),load_model_epoch=model['epoch'],diffusion_iterations=model['diffusion_iterations']);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']='exchange';cfg['data']['dataloader']['batch_size']=1;cfg['data']['dataloader']['edge_budget']=8192;(d/'inputs/.jax_jit_cache').mkdir();(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(mode='normal',ids=ids,batches=[[i] for i in range(len(ids))]))
  env={**os.environ,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'1','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':str(scratch),'XDG_CACHE_HOME':str(scratch/'cache'),'MPLCONFIGDIR':str(scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(scratch/'jax-cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':str(2*2**30),'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES':'none','PYTHONPATH':str(R/'code')}
  with (dest/'inference.log').open('w') as f:subprocess.run([PYTHON,'-B',str(C/'infer_runner.py'),str(d)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  runtimecheck=json.loads((d/'runtime.json').read_text());assert runtimecheck['success'] and runtimecheck['x64'] and all('cpu' in s.lower() for s in runtimecheck['devices']);shutil.copy2(d/'actual-batches.json',dest/'actual-batches.json');paths={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(paths)==set(ids)
 return records,paths,runtimecheck,d

def task(source,items,mode,dest,pilot=False):
 start=time.time();dest.mkdir(parents=True,exist_ok=True);scratch=None;monitor=None;reservation=None;result=dict(source=source,mode=mode,pilot=pilot,passed=False,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname());cons=[];bins=[];closure=[];rep=[];skipped=[]
 try:
  resourcefile=C/(mode+'-resources.json');resources=load(resourcefile) if resourcefile.exists() else {};reserve=resources.get(source,{}).get('scratch_reserve_bytes',8*2**30);reservation=Reservation(reserve,dest);scratch=Path(tempfile.mkdtemp(prefix='cri3-j-decomp-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));reservation.start(scratch);monitor=Monitor(scratch)
  records,paths,runtimecheck,d=infer(source,items,scratch,dest);result['inference']=runtimecheck;shutil.copy2(d/'config.toml',dest/'config.toml')
  reference={(r['model'],r['structure_id']):r for r in csvread(A/'per-structure.csv') if r['material']=='CrI3'};oldref={(r['structure_id'],r['source'],r['band_range']):float(r['energy_eV']) for r in csvread(J/'band-energies.csv')};replacements=load(C/'replacement-selection.json').get(source,[]) if mode=='replace' else None
  for rec,item in zip(records,items):
   sid=item['id']
   try:
    counts=np.where(rec['x']==24,14,19);pred=read_hdf5_blocks(paths[sid],rec['edge_key'],counts);row,bs,cl,rp=process(rec,pred,source,mode,oldref,reference,replacements);cons.append(row);bins+=bs;closure+=cl;rep+=rp
   except Exception as ex:skipped.append(dict(structure_id=sid,error=repr(ex),traceback=traceback.format_exc()));traceback.print_exc()
   finally:
    monitor.sample()
    if sid in paths and paths[sid].exists():paths[sid].unlink()
   print('DONE',mode,source,sid,flush=True)
  csvout(dest/'consistency.csv',cons);csvout(dest/'bins.csv',bins);csvout(dest/'closure.csv',closure);csvout(dest/'replacement.csv',rep);save(dest/'skipped.json',skipped);result.update(passed=all(r['passed'] for r in cons),structures_completed=len(cons),skipped=skipped)
 except Exception as ex:result.update(error=repr(ex),traceback=traceback.format_exc());traceback.print_exc()
 finally:
  if monitor:monitor.close()
  if reservation:
   if monitor:reservation.peak=max(reservation.peak,monitor.disk)
   reservation.close()
  if scratch:shutil.rmtree(scratch)
  result.update(elapsed_seconds=time.time()-start,peak_RSS_bytes=monitor.rss if monitor else 0,peak_scratch_bytes=monitor.disk if monitor else 0,scratch_removed=scratch is not None);save(dest/'receipt.json',result)
 if not result['passed']:raise RuntimeError(result.get('error','MAE/audit mismatch'))

def pilot(mode):
 if mode=='check' and not (C/'prepared.json').exists():prepare()
 group=load(C/'pilot-group.json')['group'];items=load(C/'heldout-groups.json')[group]
 for m in load(C/'models.json'):
  selected=list(items)
  if mode=='check' and m['id']==load(J/'audit-one-structure/receipt.json')['source']:
   sid=load(J/'audit-one-structure/receipt.json')['structure_id'];audit=next(x for v in load(C/'groups.json').values() for x in v if x['id']==sid)
   if sid not in {x['id'] for x in selected}:selected.append(audit)
  task(m['id'],selected,mode,E/('pilot-'+mode)/m['id'],True)
if __name__=='__main__':
 if sys.argv[1]=='pilot':pilot(sys.argv[2])
 elif sys.argv[1]=='array':
  mode=sys.argv[2];t=load(C/(mode+'-tasks.json'))[int(os.environ['SLURM_ARRAY_TASK_ID'])];task(t['source'],t['items'],mode,E/mode/str(t['index']))
