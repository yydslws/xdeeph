from eval_base import *
import eval_base as eb
from contribution import contribution
from scipy import linalg
BASE_FIT=fit

def setup(graph):
 eb.init(graph,1);g=eb.G;g['sb']=s.pc.decode_spatial_overlap(g['ov'],g['keys'],g['counts'],g['common'])
 indices=np.load(V/'layer-index.npz');g['postags']=indices['position'];g['poslabels']=load(V/'layer-definitions.json')['labels']['position']

def evaluate_one(item):
 row=eb.one(item);sid,path=item;g=eb.G;i=eb.INDEX[sid]
 with h5py.File(path) as f:v=f['entries'][:]
 label=rd(g['inferz'],f'{i}:label').ravel()[g['perm']].astype(np.complex128);delta=v-label;sens=np.load(V/'sensitivities'/f'{sid}.npy');assert abs((sens*delta).imag.sum())<1e-8
 row['total_first_order']=float((sens*delta).real.sum());bins=np.bincount(g['postags'],weights=(sens*delta).real,minlength=len(g['poslabels']));row['v2_Ni_valence_onsite']=float(bins[g['poslabels'].index('Ni_onsite_valence')]);row['v2_Br_onsite']=float(bins[g['poslabels'].index('Br_onsite')])
 parts={28:0.,35:0.};levels={28:[],35:[]};dlevels={28:[],35:[]}
 for e,el,spin in g['onsite']:
  a,b=g['boundaries'][e:e+2];ii=np.ix_(spin,spin);p=v[a:b].reshape(*g['shapes'][e])[ii];d=label[a:b].reshape(*g['shapes'][e])[ii];se=sens[a:b].reshape(*g['shapes'][e])[ii];ix=spin[:len(spin)//2];ov=g['sb'][e][np.ix_(ix,ix)];n=len(ov)
  parts[el]+=float((se*(p-d)).real.sum())
  for h,dest in [(p,levels),(d,dlevels)]:
   h0=(h[:n,:n]+h[n:,n:])/2;dest[el].append(float(np.sum((ov.conj()*h0).real)/np.sum(abs(ov)**2)))
 row.update(Ni_d_first_order=parts[28],Br_p_first_order=parts[35],Ni_model_levels=levels[28],Br_model_levels=levels[35],Ni_DFT_levels=dlevels[28],Br_DFT_levels=dlevels[35]);return row

def slope(a,b,draws):
 def calc(x,y):
  x=x-x.mean(0);y=y-y.mean(0);den=(x*x).sum();sl=(x*y).sum()/den;co=(x*y).sum()/np.sqrt(den*(y*y).sum());return sl,co
 sl,co=calc(a,b);bs=np.array([calc(a[q],b[q]) for q in draws]);lo,hi=np.quantile(bs,[.025,.975],axis=0)
 return dict(slope=float(sl),slope_CI95_low=float(lo[0]),slope_CI95_high=float(hi[0]),Pearson=float(co),Pearson_CI95_low=float(lo[1]),Pearson_CI95_high=float(hi[1]))

def finish(rows,dest,m):
 ref=np.load(M/'reference.npz');ids=list(map(str,ref['structures']));assert [r['structure'] for r in rows]==ids
 scalar=[{k:v for k,v in r.items() if not k.endswith('_levels')} for r in rows];csvout(dest/'per-structure.csv',scalar);result=BASE_FIT(rows,dest);result.pop('validation_unweighted_MAE');result.pop('validation_physical_MAE');x=ref['X'];total=np.array([r['total_first_order'] for r in rows]);names=['Ni_d_first_order','Br_p_first_order','v2_Ni_valence_onsite','v2_Br_onsite'];parts=np.array([[r[k] for k in names] for r in rows]);lin,c=contribution(x,total,parts)
 draws=np.load(V/'bootstrap-structure-indices.npy');bc=[]
 for start in range(0,len(draws),25):
  q=draws[start:start+25];bc.append(contribution(x[q],total[q],parts[q])[1])
 bc=np.concatenate(bc);lo,hi=np.quantile(bc,[.025,.975],axis=0)
 for i,k in enumerate(names):result.update({k+'_J13':float(c[i]),k+'_CI95_low':float(lo[i]),k+'_CI95_high':float(hi[i])})
 result['total_first_order_J13']=float(lin)
 slopes=[];leveldraws=np.load(R/'experiments/onsite-magnetic-dependence-20261013-v1/bootstrap-structure-indices.npy')
 for el in ['Ni','Br']:
  a=np.array([r[el+'_DFT_levels'] for r in rows]);b=np.array([r[el+'_model_levels'] for r in rows]);v=slope(a,b,leveldraws);result.update({el+'_'+k:val for k,val in v.items()});slopes.append(dict(element=el,atom='pooled',model=m['id'],**v))
  atoms=[int(eb.G['keys'][e,3]) for e,element,spin in eb.G['onsite'] if element==(28 if el=='Ni' else 35)]
  for site,atom in enumerate(atoms):slopes.append(dict(element=el,atom=atom,model=m['id'],**slope(a[:,site:site+1],b[:,site:site+1],leveldraws)))
 csvout(dest/'level-slopes.csv',slopes)
 np.savez_compressed(dest/'statistics.npz',structures=ids,total_first_order=total,first_order_components=parts,first_order_bootstrap=bc,energies=[r['energy'] for r in rows],Ni_model_levels=[r['Ni_model_levels'] for r in rows],Br_model_levels=[r['Br_model_levels'] for r in rows],Ni_DFT_levels=[r['Ni_DFT_levels'] for r in rows],Br_DFT_levels=[r['Br_DFT_levels'] for r in rows])
 log=Path(m['log']);history={int(e):float(v) for e,v in re.findall(r'\[train\] Epoch\s+(\d+).*?Val-Loss\s+([\d.eE+-]+)',log.read_text())};assert m['epoch'] in history;result.update(validation_MAE_log=history[m['epoch']],validation_log=str(log),done=True,model=m['id'],seed=m['seed'],num_blocks=m['num_blocks'],epoch=m['epoch'],kind=m['kind'],w=1,precision='N3 fp64 bs1 float64 magmom complex128 diffusion_iterations2',valence=[109,288],k_points=16,bootstrap_n=2000,level_site_centering='per atom, re-centered inside each structure bootstrap',sensitivity='j-error-decomposition-v2 corrected valence109:288',contribution_weights='total first-order error Huber weights shared for all parts; refit each bootstrap',MAE_units='native Hamiltonian units')
 save(dest/'completion.json',result);csvout(dest/'metrics.csv',[result]);return result

def run(mode,index):
 pilot=mode=='pilot'
 if pilot:m=load(E/'control/baselines.json')[0]
 else:m=load(E/'control/checkpoints.json' if mode=='depth5' else E/'control/baselines.json')[index]
 dest=E/('pilot' if pilot else 'metrics')/m['id'];regdest=E/'control/space'/m['id'];regdest.mkdir(parents=True,exist_ok=False)
 # Use measured identical 300-structure 3-layer peak + 50%; extra full cache cap for 5-layer compilation.
 peak=6398570409
 for p in (E/'control/space').glob('*/scratch-peak.json'):
  if m['num_blocks']==5 or p.parent.name.startswith('G96-3block'):peak=max(peak,load(p)['measured_peak_bytes'])
 if m['num_blocks']==5:peak=max(peak,6398570409+8*2**30)
 reserve=math.ceil(peak*1.5);reservation=Reservation(reserve,regdest)
 try:
  with LocalTask(m['id'],dest,peak_bytes=reserve,model_id=m['id']) as t:
   reservation.start(t.scratch);model=t.model(m['source_model'],m['epoch'],m['kind'],target_mode='best',ensure_vr_focus=True);cfg=tomllib.loads((R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch']);cfg['data']['dataloader']['batch_size']=1
   graph=Path(load(M/'first-order-inputs.json')['graph']);assert rd(zipfile.ZipFile(graph),'0:magmom').dtype==np.float64
   t.hashes.update(slim.protect([R/'HANDOFF.md',*list((V/'sensitivities').glob('*.npy')),V/'layer-index.npz',V/'layer-definitions.json']))
   pred=t.infer(cfg,graph);setup(graph);ids=eb.G['inp']['train'];assert set(pred)==set(ids)
   with ProcessPoolExecutor(max_workers=int(os.environ.get('SLURM_CPUS_PER_TASK','8')),initializer=eb.worker_open,initargs=(str(graph),)) as pool:rows=list(pool.map(evaluate_one,[(sid,str(pred[sid])) for sid in ids]))
   result=finish(rows,dest,m)
   if pilot:
    expected=load(E/'control/pilot-expected.json');checks={k:dict(expected=v,actual=result[k],difference=result[k]-v,passes=abs(result[k]-v)<(1e-7 if k=='J_ratio' else 1e-8)) for k,v in expected.items()};agrees=all(v['passes'] for v in checks.values());save(E/'control/pilot-comparison.json',dict(done=True,pilot_agrees=agrees,checks=checks,model=m['id']));assert agrees,checks
   t.receipt['manifest']=dict(path=str(graph),sha256=sha(graph),records=[dict(state_id=sid,source_id=sid) for sid in ids]);reservation.peak=max(reservation.peak,tree_bytes(t.scratch));t.finish()
 finally:reservation.close()
 print(json.dumps(result),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
