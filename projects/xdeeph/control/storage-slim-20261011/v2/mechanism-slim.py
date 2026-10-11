# Submit through v2/submit.py (whole-experiment estimate and 20 GiB gate).
# Default: --storage-mode stats-only. Compact: --storage-mode compact
# --storage-models MODEL_ID [MODEL_ID ...] --storage-structures SID [SID ...].
# Audit: --storage-mode audit --storage-models ONE_MODEL --storage-structures ONE_SID.
# Options follow positional arguments. No automatic per-model audit is kept.
"""Checkpoint exchange and onsite-gap measurement using retained scientific definitions."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys
sys.path.insert(0,str(__import__('pathlib').Path('/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1')))
from wide_followup import *
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
from storage_slim import storage_args,Task,protect,audit_sid
B=Path(__file__).resolve().parent
import io,subprocess,tempfile,time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(R/'control/robust-implied-exchange-20261010-v1'))
from regression import regress,DELTA
from evaluation import physical_consistency as pc
from scipy import linalg
SOURCE_O=O;O=B/'mechanism-source';M=SOURCE_O/'mechanism';PRIOR=R/'results/NiBr2/band-exchange-first-order-20261010-v1'
energy=module('retained_energy',R/'control/energy-validation-20261009-v1/analyze_energy.py')

def prepare():
 M.mkdir(parents=True,exist_ok=False);(M/'sensitivities').mkdir();split=read(R/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json');ids=list(map(str,split['train']));assert len(ids)==300
 source=R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz';graph=M/'inputs/graph/NiBr2-trajectory-train64.infer-HSwithM.memory.npz';graph.parent.mkdir(parents=True)
 fields=w.graph_fields('HSwithM')
 with zipfile.ZipFile(source) as z,zipfile.ZipFile(graph,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
  ix={str(v):i for i,v in enumerate(w.npy(z,'__info__:all_structure_id.npy'))}
  for item in z.infolist():
   if not item.filename.split(':',1)[0].isdigit() and not item.filename.startswith(('__num_graphs__','__info__:node_num_list','__info__:edge_num_list','__info__:structure_num','__info__:all_structure_id')):out.writestr(item.filename,z.read(item))
  counts=[];edges=[]
  for i,sid in enumerate(ids):
   for f in fields:
    v=w.npy(z,f'{ix[sid]}:{f}.npy');v=v.astype(np.float64) if f=='magmom' else v;out.writestr(f'{i}:{f}.npy',w.npy_bytes(v))
    if f=='x':counts.append(len(v))
    if f=='edge_index':edges.append(v.shape[1])
   if i%50==0:print('INPUT',i,flush=True)
  for key,v in [('__num_graphs__',np.array(300)),('__info__:structure_num',np.array(300)),('__info__:node_num_list',np.array(counts)),('__info__:edge_num_list',np.array(edges)),('__info__:all_structure_id',np.array(ids))]:out.writestr(key+'.npy',w.npy_bytes(v))
 save(M/'first-order-inputs.json',dict(source=str(source),train=ids,k_points=energy.POINTS.tolist(),graph=str(graph),graph_sha256=sha(graph)))
 (M/'DFT-training-occupied-eigenvalues.npy').symlink_to(PRIOR/'DFT-training-occupied-eigenvalues.npy')
 with np.load(PRIOR/'analysis-data.npz') as z:
  assert list(map(str,z['structures'][:300]))==ids
  np.savez_compressed(M/'reference.npz',structures=np.array(ids),X=z['X'][:300],dft=z['dft'][:300])
 models=[m for m in read(O/'models-plan.json') if m['trajectory'] is not None and m['material']=='NiBr2']
 # Existing same-execution NiBr2 trajectories also need the requested third objective.
 plan=read(R/'results/summaries/basis-size-comparison/training-trajectories/plan.json')
 for ent in plan['entries']:
  if ent['material']!='NiBr2':continue
  src=next(Path(ent['run_dir']).glob('outputs/*/model'));basis='G'+str(ent['absolute_basis_num'])
  for row in list(csv.DictReader((Path(ent['output_dir'])/'checkpoint-summary.csv').open())):
   epoch=int(row['epoch']);kind='latest' if (src/f'params/latest.pytree/epoch_{epoch}').exists() else 'best'
   models.append(dict(id=f'NiBr2-existing-{basis}-epoch{epoch}',material='NiBr2',basis=basis,stage='long',seed=42,source_model=str(src),epoch=epoch,kind=kind,trajectory=f'NiBr2-existing-{basis}'))
 save(M/'models.json',models);save(M/'definition.json',dict(exchange='all300 Huber direction-only J13 model/DFT, sorted occupied valence bands109-288,16 k points',onsite_gap='shared-total-first-order-Huber-weight J13 error contribution; Br onsite; Ni semicore-touch + Ni valence onsite',Ni_separate_components=True,exact_Huber_ratio_and_first_order_gap_distinct=True,precision='N3 fp64 bs1 float64 magmom',old_protocol_DTR_not_mixed_with_wide=True))
 print('MECHANISM READY',len(models),flush=True)

# Reuse the already validated assembly and sensitivity algorithm without source edits.
def sensitivity_module():
 source=(PRIOR/'first_order.py').read_text();start=source.index('def initialize():');end=source.index('\ndef one(',start);init=source[start:end]
 a=init.index('    with np.load(OUT/');b=init.index('    ev=np.load',a);init=init[:a]+'    exact={}\n'+init[b:]
 env=dict(OUT=M,read=read,zipfile=zipfile,read_npy=w.npy,np=np,linalg=linalg,pc=pc,G=None)
 exec(init,env);env['initialize']();return env['G']
G=None

def initialize():
 global G
 G=sensitivity_module()

def sensitivity_one(ti):
 g=G;sid=g['inp']['train'][ti];si=g['ix'][sid];z=g['z'];label=w.npy(z,f'{si}:label.npy')
 for key,ref in [('edge_key',g['keys']),('x',g['atoms']),('shape_mask',g['shape']),('lattice',g['lat']),('overlap',g['ov'])]:assert np.array_equal(w.npy(z,f'{si}:{key}.npy'),ref)
 hb=pc.decode_graph_labels(label,g['shape'],g['keys'],g['counts'],g['common']);hk,_,_=pc.assemble_bloch(hb,g['keys'],g['counts'],g['lat'],g['points']);sensitivity=np.zeros(len(g['perm']),complex);maxev=0.;maxortho=0.
 for k,(h,s) in enumerate(zip(hk,g['sk'])):
  ev,c=linalg.eigh((h+h.conj().T)/2,s,subset_by_index=[0,287],driver='gvx',check_finite=False);maxev=max(maxev,float(abs(ev-g['ev'][ti,k]).max()));density=c@c.conj().T
  if k==0:maxortho=float(abs(c.conj().T@s@c-np.eye(288)).max())
  for e,(rr,cc) in enumerate(g['slices']):sensitivity[g['boundaries'][e]:g['boundaries'][e+1]]+=g['phases'][k,e]*density[cc,rr].T.ravel()/16
 assert maxev<2e-8 and maxortho<1e-8
 np.save(M/'sensitivities'/f'{sid}.npy',sensitivity);return dict(structure_id=sid,max_eigenvalue_error=maxev,max_S_orthogonality=maxortho)

def sensitivities():
 with ProcessPoolExecutor(max_workers=8,initializer=initialize) as pool:quality=list(pool.map(sensitivity_one,range(300)))
 save(M/'sensitivity-completion.json',dict(done=True,quality=quality,structures=300,reference='DFT occupied eigenvectors, c dagger S c=1'))

PRED=None;GEOM=None

def initialize_prediction(pred):
 global PRED,GEOM
 initialize();PRED=pred;GEOM=energy.geometry(G['inp']['source'],G['ix'][G['inp']['train'][0]])

def prediction_one(ti):
 import h5py
 g=G;sid=g['inp']['train'][ti];p=PRED[sid]
 with h5py.File(p) as f:
  assert f['entries'].dtype==np.complex128 and np.array_equal(f['atom_pairs'][:],g['keys']);v=f['entries'][:]
  assert np.array_equal(f['chunk_boundaries'][:],g['boundaries']) and np.array_equal(f['chunk_shapes'][:],g['shapes'])
 label=w.npy(g['z'],f'{g["ix"][sid]}:label.npy').ravel()[g['perm']].astype(np.complex128);delta=v-label;sens=np.load(M/'sensitivities'/f'{sid}.npy');parts=np.bincount(g['tags'],weights=(sens*delta).real,minlength=6)
 assert abs((sens*delta).imag.sum())<1e-8
 hb=pc.read_hdf5_blocks(p,g['keys'],g['counts']);ev,q=energy.eigens(hb,GEOM,verify=ti==0)
 vals=[float(ev[:,lo:hi].sum(1).mean()) for lo,hi in [(0,72),(72,108),(108,288)]]
 return dict(structure_id=sid,energies=vals,parts=parts.tolist(),prediction_sha256=sha(p),quality=q)

def task(index):
 m=read(M/'models.json')[index]
 with Task('mechanism-'+m['id'],B/'new-results'/'mechanism'/m['id'],peak_bytes=14*2**30,model_id=m['id']) as t:
  m=read(M/'models.json')[index];dest=t.dest
  source=Path(m['source_model']);kind=m['kind'];epoch=m['epoch']
  epoch=epoch if epoch is not None else int(next((source/f'params/{kind}.pytree').glob('epoch_*')).name[6:])
  runtime=dict(model=str(t.model(source,epoch,kind,target_mode='best')),source=str(source),epoch=epoch,source_hashes=t.hashes.copy())
  scratch=t.scratch;inputs=scratch/'inputs';graph=Path(read(M/'first-order-inputs.json')['graph']);cache=B/'shared-jax-cache'
  base=R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml';text=base.read_text();cfg=tomllib.loads(text)
  for a,b in [(cfg['data']['inputs_dir'],str(inputs)),(cfg['data']['outputs_dir'],str(scratch/'outputs')),(cfg['model']['model_dir'],runtime['model']),('device = "gpu*1"','device = "cpu"'),(f'load_model_epoch = {cfg["model"]["load_model_epoch"]}',f'load_model_epoch = {runtime["epoch"]}'),('dataset_name = "NiBr2-population-x64"','dataset_name = "NiBr2-trajectory-train64"')]:text=text.replace(a,b)
  config=dest/'config.toml';effective=tomllib.loads(text);assert effective['system']['float_type']=='fp64' and effective['data']['dataloader']['batch_size']==1 and effective['model']['diffusion_iterations']==2
  t.hashes.update(protect([R/'HANDOFF.md',M/'models.json',M/'first-order-inputs.json',graph,M/'reference.npz',M/'DFT-training-occupied-eigenvalues.npy',*list((M/'sensitivities').glob('*.npy'))]))
  pred={s:str(p) for s,p in t.infer(effective,graph).items()};receipt=read(dest/'runtime.json');assert set(pred)==set(read(M/'first-order-inputs.json')['train'])
  with ProcessPoolExecutor(max_workers=4,initializer=initialize_prediction,initargs=(pred,)) as pool:rows=list(pool.map(prediction_one,range(300)))
  with np.load(M/'reference.npz') as z:x=z['X'];dft=z['dft'];assert list(map(str,z['structures']))==[r['structure_id'] for r in rows]
  pe=np.array([r['energies'] for r in rows]);parts=np.array([r['parts'] for r in rows]);beta,_,_=regress(x,np.column_stack([dft[:,2],pe[:,2]]),huber=True);j=-beta[0,0]/27
  total=parts.sum(1);b,a,info=regress(x,total[:,None],huber=True);res=total-(x@b[0,:,0]+a[0,0]);weights=np.minimum(1,DELTA*info['scale'][0][0]/np.maximum(abs(res),1e-30));design=np.column_stack([np.ones(300),x]);sw=np.sqrt(weights);shared=np.linalg.lstsq(design*sw[:,None],parts*sw[:,None],rcond=None)[0];contrib=-shared[1]/27;assert abs(contrib.sum()-(-b[0,0,0]/27))<1e-8
  log=Path(m.get('source_model',runtime['source'])).parent/'deepx.log';history={int(e):float(v) for e,v in __import__('re').findall(r'\[train\] Epoch\s+(\d+).*?Val-Loss\s+([\d.eE+-]+)',log.read_text())};assert runtime['epoch'] in history
  np.savez_compressed(dest/'per-structure.npz',structures=np.array([r['structure_id'] for r in rows]),energies=pe,first_order_components=parts,shared_weights=weights)
  result=dict(done=True,model=m['id'],trajectory=m['trajectory'],epoch=runtime['epoch'],validation_mae=history[runtime['epoch']],valence_exchange_ratio=float(j[1]/j[0]),DFT_valence_J13=float(j[0]),model_valence_J13=float(j[1]),Br_onsite_gap=float(contrib[2]),Ni_onsite_gap=float(contrib[0]+contrib[1]),Ni_semicore_onsite_gap=float(contrib[0]),Ni_valence_onsite_gap=float(contrib[1]),onsite_components=contrib.tolist(),precision_receipt=receipt)
  save(dest/'completion.json',result);save(dest/'prediction-provenance.json',rows);assert all(sha(p)==h for p,h in runtime['source_hashes'].items())
  ids=read(M/'first-order-inputs.json')['train'];records=[dict(state_id=s,source_id=s,kind='training') for s in ids];pred={s:Path(p) for s,p in pred.items()}
  for sid in ids:t.compact(graph,records,sid,pred)
  audit,reason=audit_sid('NiBr2',ids);t.audit(audit,reason) if audit is not None else None;t.receipt['manifest']=dict(path=str(M/'first-order-inputs.json'),sha256=sha(M/'first-order-inputs.json'),records=records);t.finish();print('MECHANISM DONE',m['id'],flush=True)

if __name__=='__main__':
 storage_args();
 assert sys.argv[1]=='task', 'Only future task execution is supported; existing plans stay read-only'
 task(int(sys.argv[2]))

