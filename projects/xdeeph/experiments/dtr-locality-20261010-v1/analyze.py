"""Read-only CPU locality analysis; all writes are restricted to this directory."""
import os
for k,v in {'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}.items():os.environ[k]=v
import sys, json, csv, zipfile, importlib.util, tomllib, hashlib
from pathlib import Path
from collections import deque,defaultdict
import numpy as np
import h5py
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
spec=importlib.util.spec_from_file_location('mechanism',ROOT/'experiments/fp64-mechanism-20261009/analyze.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
fit=old.fit;npy=old.npy

def read(p):return json.loads(Path(p).read_text())
def save(name,v): (OUT/name).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(name,rr):
 if not rr:return
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def index(directory,expected=None):
 d={}
 for p in (Path(directory)/'outputs').rglob('hamiltonian_pred.h5'):
  if p.parent.name in d:raise ValueError('duplicate output '+str(p))
  d[p.parent.name]=p
 return d
# Only change strict all-output existence gate; graph record ordering, load and fit stay original.
old.output_index=index
plan=read(ROOT/'control/a3-fp64-20261009/a3-plan.json')['models']
sources=[];protected=read(OUT/'preservation-check.json')['before'] if (OUT/'preservation-check.json').exists() else {}
journal=OUT/'starting-hashes.jsonl'
if journal.exists():
 for line in journal.read_text().splitlines():protected.update(json.loads(line))
def protect(p):
 p=Path(p)
 if p.is_file() and str(p) not in protected:
  protected[str(p)]=sha(p)
  with journal.open('a') as h:h.write(json.dumps({str(p):protected[str(p)]})+'\n')
def add(dataset,item,mp,m):
 m['material']=item['material'];m.setdefault('job_dir',str(Path(item.get('out',item.get('folder','')))/'jobs'/item['run_id']/'combined'))
 idx=index(m['job_dir']);sources.append(dict(dataset=dataset,item=item,m=m,index=idx,manifest=str(mp)))
 protect(mp);protect(m['combined_graph']);protect(Path(m['job_dir'])/'config.toml');protect(Path(m['job_dir'])/'runtime.json')
 for p in idx.values():protect(p)
for p in [ROOT/'HANDOFF.md',ROOT/'control/a3-fp64-20261009/a3-plan.json',ROOT/'control/cleanup/a-class-audit-samples-20261010.csv',ROOT/'control/cleanup/a-class-skipped-20261010.json',ROOT/'experiments/fp64-mechanism-20261009/partition-directions.csv',ROOT/'experiments/fp64-mechanism-20261009/analyze.py',ROOT/'experiments/fp64-noise-validation/manifest.json',ROOT/'experiments/fp64-noise-validation/results.md']:protect(p)
for item in plan:
 print('hash start audit',item['material'],item['run_id'],flush=True)
 mp=Path(item['out'])/'manifest.json';add('audit',item,mp,read(mp))
for item in read(ROOT/'experiments/fp64-mechanism-20261009/scaling-submission.json'):
 print('hash start scaling',item['material'],item['run_id'],flush=True)
 mp=Path(item['folder'])/'manifest.json';m=read(mp)
 m['combined_records']=[dict(r,source_id=r['source_id'] if r['lambda_value']==1 else 'excluded-'+r['source_id']) for r in m['combined_records']]
 add('scaling4',item,mp,m)
# Manifest-led additional complete N3/fp64/batch1 data. No whole-project traversal.
for item in read(ROOT/'experiments/fp64-noise-validation/manifest.json')['models']:
 j=next(j for j in item['jobs'] if j['name']=='fp64');base=read(item['formal_manifest'])
 rr=[dict(r,profile='zero' if r.get('kind')=='zero' else r.get('profile','excluded'),source_id=r.get('source_id',r.get('structure_id','excluded'))) for r in j['profile']['records']]
 m={**base,'runtime_model':item['runtime_model'],'combined_graph':j['profile']['graph_path'],'combined_records':rr,'job_dir':str(Path(j['config']).parent),'formal_row':{'run_id':item['run_id']}}
 add('noise4',item,ROOT/'experiments/fp64-noise-validation/manifest.json',m);protect(item['formal_manifest'])
for src in sources:
 item=src['item'];cp=ROOT/'checkpoints'/item['material']/item['run_id']/'model/train.toml'
 if not cp.is_file():cp=Path(src['m']['runtime_model'])/'train.toml'
 protect(cp);protect(Path(src['m']['runtime_model'])/'train.toml')
 cfg=tomllib.loads(cp.read_text());adv=cfg['model']['advanced'];src['cfg']={'config_path':str(cp),'num_blocks':adv['num_blocks'],'receptive_hops':adv['num_blocks'],'basis_rmax':adv.get('basis_rmax'),'gaussian_basis_rmax':adv.get('gaussian_basis_rmax'),'latent_edge_cutoff':adv.get('latent_edge_cutoff'),'third_center_rcut':cfg['data']['dataloader'].get('third_center_rcut')}
save('preservation-check.json',{'status':'before','before':protected})
inventory=[]
for src in sources:
 m=src['m'];idx=src['index'];src['available']=[]
 for st in m['structures']:
  sid=st['structure_id'];rec=[r for r in m['combined_records'] if r['source_id']==sid];zero=[r for r in rec if r.get('profile')=='zero'];tang=[r for r in rec if r.get('direction') in ('tangent_1','tangent_2')];allrec=zero+tang
  present=[];errors=[]
  for r in allrec:
   p=idx.get(r['state_id'])
   if p is None:errors.append('missing:'+r['state_id']);continue
   try:
    with h5py.File(p,'r') as h:
     a=h['entries'][:];assert a.dtype==np.complex128;assert np.isfinite(a).all();h['atom_pairs'][:];h['chunk_boundaries'][:]
    present.append(r['state_id'])
   except Exception as e:errors.append('unreadable/dtype:'+r['state_id']+':'+str(e))
  dirs=[]
  for dr in ('tangent_1','tangent_2'):
   rs=[r for r in tang if r['direction']==dr]
   if len(rs)==6 and all(r['state_id'] in present for r in rs) and zero and zero[0]['state_id'] in present:dirs.append(dr)
  if len(dirs)==2:src['available'].append(sid)
  inventory.append({'dataset':src['dataset'],'material':src['item']['material'],'run_id':src['item']['run_id'],'structure_id':sid,'available_directions':';'.join(dirs),'expected_zero_tangent_files':len(allrec),'readable_complex128_files':len(present),'all_output_files_in_job':len(idx),'missing_or_invalid':';'.join(errors),'manifest':src['manifest']})
 print('inventory',src['dataset'],src['item']['material'],src['item']['run_id'],src['available'],flush=True)
csvout('data-inventory.csv',inventory)
# Read only the retained-directory list to rule out irrelevant protocols/models.
skip=read(ROOT/'control/cleanup/a-class-skipped-20261010.json')
save('other-directory-review.json',{'source':'control/cleanup/a-class-skipped-20261010.json and named experiment manifests','directories':skip,'included':'scaling4 (4 models), noise4 (5 long models)','excluded':'a1 is fp32/noise controls; se-taylor-v1 historical models are fp32 or not formal24; spectral/jitter/circle has different sampling; seed-variance and exchange protocols differ; bs1-test-remeasure is validation/test MAE, not directional six-point output'})
# Validation is an absolute prerequisite to every locality calculation.
reference={(r['material'],r['run_id'],r['structure_id'],r['direction'],r['partition']):r for r in old.rows(ROOT/'experiments/fp64-mechanism-20261009/partition-directions.csv')}
checks=[]
for src in sources:
 if src['dataset']!='audit':continue
 for sid in src['available']:
  for dr,v,s,a,vec,where in old.load(src['m'],sid):
   residual,_,_=fit(v,s)
   for part in ('full_canonical','onsite','hopping','near-target'):
    w=where[part];R=float(np.linalg.norm(residual[:,w]));S=float(np.linalg.norm(v[:,w]));ref=reference[src['item']['material'],src['item']['run_id'],sid,dr,part]
    for field,val,rf in [('R',R,'R'),('S',S,'response'),('DTR',R/(S+1e-12),'DTR')]:
     rv=float(ref[rf]);error=abs(val-rv)/max(abs(rv),1e-300);checks.append({'material':src['item']['material'],'run_id':src['item']['run_id'],'structure_id':sid,'direction':dr,'partition':part,'field':field,'old':rv,'new':val,'relative_error':error})
validation={'passed':all(r['relative_error']<=1e-8 for r in checks),'comparisons':len(checks),'maximum_relative_error':max(r['relative_error'] for r in checks),'checks':checks};save('validation.json',validation)
if not validation['passed']:raise RuntimeError('STOP: old partition validation failed')
print('VALIDATION PASSED',validation['maximum_relative_error'],flush=True)

def geometry(m,sid):
 i=next(i for i,r in enumerate(m['combined_records']) if r['source_id']==sid and r.get('profile')=='zero');target=next(st['target_magnetic_atom'] for st in m['structures'] if st['structure_id']==sid)
 with zipfile.ZipFile(m['combined_graph']) as z:
  ei,ea,ek,sm,mask,pos,lat=[npy(z,f'{i}:{f}.npy') for f in ('edge_index','edge_attr','edge_key','shape_mask','mask','pos','lattice')]
 parts=old.partitions(ei,ea,ek);dist=np.full(len(pos),np.inf);dist[target]=0;adj=[set() for _ in pos]
 for u,v in ei.T:adj[u].add(v);adj[v].add(u)
 q=deque([target])
 while q:
  u=q.popleft()
  for v in adj[u]:
   if np.isinf(dist[v]):dist[v]=dist[u]+1;q.append(v)
 hops=np.minimum(dist[ei[0]],dist[ei[1]])
 # Exact MIC: finite integer search bounded by smallest lattice singular value.
 # Nearest rounded fractional image gives an upper bound for distance; every
 # improving image has fractional norm <= upper_bound/sigma_min(lattice).
 def find_mic(delta,cell,pbc=True):
  from itertools import product
  frac=delta@np.linalg.inv(cell);nearest=np.rint(frac);centered=(frac-nearest)@cell
  bound=max(np.linalg.norm(centered,axis=1))/np.linalg.svd(cell,compute_uv=False)[-1]
  extent=int(np.ceil(bound+.5));offset=np.array(list(product(range(-extent,extent+1),repeat=3)))
  candidates=(frac[:,None,:]-nearest[:,None,:]-offset[None,:,:])@cell
  sq=np.sum(candidates*candidates,axis=2);which=np.argmin(sq,axis=1)
  return candidates[np.arange(len(delta)),which],np.sqrt(sq[np.arange(len(delta)),which])
 lat=lat.reshape(3,3);p1=pos[ei[0]];p2=pos[ei[1]]+ek[:,:3]@lat
 _,d1=find_mic(p1-pos[target],lat,pbc=True);_,d2=find_mic(p2-pos[target],lat,pbc=True);real=np.minimum(d1,d2)
 # Packed entries per edge exactly follow shape_mask in original load.
 count=sm.sum(axis=1);edgeid=np.repeat(np.arange(len(ek)),count);valid=np.concatenate([(sm&mask)[e,np.flatnonzero(sm[e])] for e in range(len(ek))])
 return parts,hops,real,edgeid,valid
geoms={};edgeshell={};shellinfo={}
for src in sources:
 for sid in src['available']:
  key=(src['item']['material'],sid)
  g=geometry(src['m'],sid)
  if key not in geoms:geoms[key]=g
  else:
   assert np.array_equal(g[1],geoms[key][1]);assert np.allclose(g[2],geoms[key][2],atol=1e-8)
for mat in ('CrI3','NiBr2'):
 # Entry-weighted quantiles across unique available structures, avoiding thin outer shells.
 vals=np.concatenate([g[2][g[3]][g[4]&g[0]['hopping'][g[3]]] for (mm,sid),g in geoms.items() if mm==mat])
 cuts=np.unique(np.quantile(vals,[.2,.4,.6,.8]));cuts=cuts[(cuts>0)&(cuts<vals.max())];edgeshell[mat]=cuts
 hs=sorted(set(np.minimum(g[1][g[0]['hopping']],4).astype(int).tolist()[j] for (mm,sid),g in geoms.items() if mm==mat for j in range(int(g[0]['hopping'].sum()))))
 shellinfo[mat]={'real_boundaries_A':cuts.tolist(),'hop_nonempty_bins':hs,'empty_hop_bins_omitted':sorted(set(range(5))-set(hs))}
save('layer-definitions.json',shellinfo)
print('SHELLS',shellinfo,flush=True)
detail=[];modes=[];rfrows=[]
for src in sources:
 mat=src['item']['material'];run=src['item']['run_id'];cfg=src['cfg']
 for sid in src['available']:
  parts,hops,real,edgeid,valid=geoms[mat,sid];rf=cfg['receptive_hops'];outside=parts['hopping']&(hops>rf)
  rfrows.append({'dataset':src['dataset'],'material':mat,'run_id':run,'structure_id':sid,**cfg,'max_edge_min_hops':float(max(hops)),'outside_hopping_edges':int(outside.sum())})
  for dr,v,s,a,vec,where in old.load(src['m'],sid):
   residual,_,_=fit(v,s);Sfull=float(np.linalg.norm(v[:,where['full_canonical']]));Rfull=float(np.linalg.norm(residual[:,where['full_canonical']]));Dfull=Rfull/(Sfull+1e-12)
   masks={}
   for h in shellinfo[mat]['hop_nonempty_bins']:masks['hop',str(h) if h<4 else '>=4']=parts['hopping']&(np.minimum(hops,4)==h)
   rb=np.searchsorted(edgeshell[mat],real,side='right')
   for h in range(len(edgeshell[mat])+1):masks['real',str(h)]=parts['hopping']&(rb==h)
   for scheme in ('hop','real'):masks[scheme,'onsite']=parts['onsite']
   for (scheme,layer),mask in masks.items():
    w=np.flatnonzero(valid&mask[edgeid]);R=float(np.linalg.norm(residual[:,w]));S=float(np.linalg.norm(v[:,w]));qv=R**2/(Sfull+1e-12)**2
    row={'dataset':src['dataset'],'material':mat,'run_id':run,'structure_id':sid,'direction':dr,'distance':scheme,'layer':layer,'elements':len(w),'R':R,'R_squared':R**2,'S':S,'DTR':R/(S+1e-12),'q':qv,'full_DTR':Dfull,'full_R_squared':Rfull**2,'full_S':Sfull,'outside_receptive_elements':int(np.sum(valid&mask[edgeid]&(hops[edgeid]>rf)))};detail.append(row)
   # Real scalar mode: concatenate real and imaginary entries, so alpha(s) is real, not a complex phase.
   mode_masks={'near_hop0':parts['hopping']&(hops==0),'remote_hop_ge1':parts['hopping']&(hops>=1),'outside_receptive':outside}
   mode_masks.update({'hop_'+str(h):parts['hopping']&(np.minimum(hops,4)==h) for h in shellinfo[mat]['hop_nonempty_bins']})
   mode_masks.update({'real_'+str(h):parts['hopping']&(rb==h) for h in range(len(edgeshell[mat])+1)})
   for label,mask in mode_masks.items():
    w=np.flatnonzero(valid&mask[edgeid]);V=v[:,w];Res=residual[:,w];S=float(np.linalg.norm(V));R=float(np.linalg.norm(Res));energy=0.;explained=0.;alpha=np.zeros(6);Ra=0.;alphaD=0.
    if len(w) and S>0:
     Vreal=np.concatenate([V.real,V.imag],axis=1);gram=Vreal@Vreal.T;lam,U=np.linalg.eigh(gram);u=U[:,-1];alpha=u*np.sqrt(max(0,lam[-1]));energy=float(max(0,lam[-1])/np.trace(gram));ar,_,_=fit(alpha[:,None],s);Ra=float(np.linalg.norm(ar));explained=Ra**2/(R**2+1e-300);alphaD=Ra/(np.linalg.norm(alpha)+1e-12)
    modes.append({'dataset':src['dataset'],'material':mat,'run_id':run,'structure_id':sid,'direction':dr,'region':label,'elements':len(w),'S':S,'R':R,'R_squared':R**2,'sv1_response_energy_fraction':energy,'alpha_R':Ra,'alpha_DTR':alphaD,'sv1_explained_R_squared_fraction':explained,'signed_steps':json.dumps(s.tolist()),'alpha':json.dumps(alpha.tolist()),'available':bool(len(w))})
 print('analyzed',src['dataset'],mat,run,flush=True)
csvout('layers-directions.csv',detail);csvout('global-mode.csv',modes);csvout('receptive-fields.csv',rfrows)
# Scaling audit subset is independent of the original audit inference.
for r in list(detail):
 if r['dataset']=='scaling4' and r['structure_id']==('20_7' if r['material']=='CrI3' else '181'):detail.append(dict(r,dataset='scaling_audit'))
groups=defaultdict(list)
for r in detail:groups[r['dataset'],r['material'],r['run_id'],r['distance'],r['layer']].append(r)
models=[]
for k,rr in groups.items():
 models.append(dict(zip(('dataset','material','run_id','distance','layer'),k),directions=len(rr),**{f:float(np.mean([r[f] for r in rr])) for f in ('elements','R','R_squared','S','DTR','q','full_DTR','full_R_squared','full_S','outside_receptive_elements')}))
csvout('layers-models.csv',models)
lookup={(r['dataset'],r['material'],r['run_id'],r['structure_id'],r['direction'],r['distance'],r['layer']):r for r in detail};pairs=[];closure=[]
for k,rr in groups.items():
 dataset,mat,run,scheme,layer=k
 if run.endswith('-long'):continue
 paired=[(a,lookup[(dataset,mat,run+'-long',a['structure_id'],a['direction'],scheme,layer)]) for a in rr if (dataset,mat,run+'-long',a['structure_id'],a['direction'],scheme,layer) in lookup]
 if not paired:continue
 delta=float(np.mean([b['R_squared']-a['R_squared'] for a,b in paired]));hopdelta=[]
 for a,b in paired:
  onA=lookup[dataset,mat,run,a['structure_id'],a['direction'],scheme,'onsite'];onB=lookup[dataset,mat,run+'-long',a['structure_id'],a['direction'],scheme,'onsite']
  hopdelta.append(b['full_R_squared']-a['full_R_squared']-(onB['R_squared']-onA['R_squared']))
 hd=float(np.mean(hopdelta));contrib=float(np.mean([(b['q']-a['q'])/(b['full_DTR']+a['full_DTR']) for a,b in paired]))
 pairs.append({'dataset':dataset,'material':mat,'pair':run,'distance':scheme,'layer':layer,'directions':len(paired),'delta_R_squared':delta,'hopping_delta_R_squared':hd,'share_hopping_delta_pct':100*delta/hd if hd else 0.,'full_DTR_contribution':contrib,'full_DTR_change':float(np.mean([b['full_DTR']-a['full_DTR'] for a,b in paired])),'S_long_short_ratio':float(np.mean([b['S'] for a,b in paired])/np.mean([a['S'] for a,b in paired])),'mean_direction_S_long_short_ratio':float(np.mean([b['S']/(a['S']+1e-300) for a,b in paired]))})
for dataset,mat,run,scheme in sorted(set((r['dataset'],r['material'],r['pair'],r['distance']) for r in pairs)):
 rr=[r for r in pairs if (r['dataset'],r['material'],r['pair'],r['distance'])==(dataset,mat,run,scheme)];err=sum(r['full_DTR_contribution'] for r in rr)-rr[0]['full_DTR_change'];closure.append({'dataset':dataset,'material':mat,'pair':run,'distance':scheme,'closure_absolute_error':err});assert abs(err)<1e-12
csvout('layers-pairs.csv',pairs);save('contribution-check.json',{'passed':True,'maximum_absolute_error':max(abs(r['closure_absolute_error']) for r in closure),'checks':closure})
# End hashes are recomputed independently, not metadata comparisons.
after={p:sha(p) for p in protected};changed=[p for p in protected if protected[p]!=after[p]]
save('preservation-check.json',{'status':'complete','files':len(protected),'all_unchanged':not changed,'changed':changed,'before':protected,'after':after});assert not changed
print('DONE',len(detail),len(modes),len(protected),flush=True)
