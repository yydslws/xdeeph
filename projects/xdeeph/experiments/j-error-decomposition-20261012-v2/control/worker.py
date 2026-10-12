from tasklib import *
import h5py,tomllib,time,fcntl,socket
def local_slot():
 # At most two 14-GiB inference scratch tasks on a node; do not touch shared caches.
 locks=E/"control/node-slots";locks.mkdir(exist_ok=True);host=socket.gethostname();last=-1
 while True:
  for slot in range(2):
   f=(locks/f"{host}-{slot}.lock").open("a")
   try:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);print("node-local slot",host,slot,flush=True);return f
   except BlockingIOError:f.close()
  time.sleep(15)

from concurrent.futures import ProcessPoolExecutor
GEOM=None
def exact_one(item):
 ti,sid,path=item;hb=s.pc.read_hdf5_blocks(path,s.G["keys"],s.G["counts"]);ev,q=s.energy.eigens(hb,GEOM,verify=ti==0)
 return [float(ev[:,lo-1:hi].sum(1).mean()) for lo,hi in WINDOWS]

import storage_slim as slim
# Reuse the v2 new inference entry and its strict scratch lifecycle. Rebind only
# the output containment root so every new persistent file stays in this experiment.
slim.BASE=E;slim.CACHE=E/'control/unused-readonly-cache';slim.POLICY.update(mode='stats-only',models=[],structures=[])
s=module('slim_mechanism',R/'control/storage-slim-20261011/v2/mechanism-slim.py')
def run(index):
 global GEOM
 m=load(os.environ.get('J_ERROR_MODEL_PLAN',str(E/'all-models.json')))[index];defs=load(E/'layer-definitions.json');indices=np.load(E/'layer-index.npz');s.initialize();g=s.G;ids=g['inp']['train'];track_dummy=None
 with slim.Task('J-decomp-'+m['id'],Path(os.environ.get('J_ERROR_MODEL_DEST',str(E/'models')))/m['id'],peak_bytes=14*2**30,model_id=m['id']) as t:
  model=t.model(m['source_model'],m['epoch'],m['kind'],target_mode='best')
  config=tomllib.loads((R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml').read_text());config['model'].update(model_dir=str(model),load_model_epoch=m['epoch']);config['data']['dataloader']['batch_size']=1
  assert config['model']['diffusion_iterations']==2
  t.hashes.update(slim.protect([E/'sensitivity-completion.json',E/'sensitivity-window.diff',E/'layer-definitions.json']))
  graph=Path(g['inp']['graph']);t.hashes.update(slim.protect([R/'HANDOFF.md',Path(g['inp']['source']),graph,M/'reference.npz',*list((M/'sensitivities').glob('*.npy'))]))
  assert npy(zipfile.ZipFile(graph),'0:magmom').dtype==np.float64
  print(m['id'],'CPU inference begin',time.time(),flush=True)
  pred=t.infer(config,graph);assert set(pred)==set(ids)
  slim.save(t.dest/'inference-receipt.json',t.receipt);print(m['id'],'CPU inference complete, reduce statistics',time.time(),flush=True)
  result={k:[] for k in ['position','orbital','spin']};error={k:[] for k in result};reference={k:[] for k in result};sensitivity={k:[] for k in result};counts={};total=[];quality=[];window_energies=[];old_parts=[]
  GEOM=s.energy.geometry(g['inp']['source'],g['ix'][ids[0]])
  if os.environ.get('J_ERROR_ONLY_ATTRIBUTION')=='1' or m['id'] not in {v['id'] for v in load(E/'models.json')}:window_energies=None
  else:
   with ProcessPoolExecutor(max_workers=8) as pool:window_energies=list(pool.map(exact_one,[(ti,sid,pred[sid]) for ti,sid in enumerate(ids)]))
  print(m['id'],'exact windows done',flush=True)
  for ti,sid in enumerate(ids):
   with h5py.File(pred[sid]) as f:
    assert f['entries'].dtype==np.complex128 and np.array_equal(f['atom_pairs'][:],g['keys']) and np.array_equal(f['chunk_boundaries'][:],g['boundaries'])
    v=f['entries'][:]
   label=s.w.npy(g['z'],f'{g["ix"][sid]}:label.npy').ravel()[g['perm']].astype(np.complex128);delta=v-label;sens=np.load(E/'sensitivities'/f'{sid}.npy');product=sens*delta;assert abs(product.sum().imag)<1e-8;prod=product.real;tot=float(prod.sum());total.append(tot)
   old_sens=np.load(M/'sensitivities'/f'{sid}.npy');old_parts.append(np.bincount(indices['position'],weights=(old_sens*delta).real,minlength=len(defs['labels']['position'])))
   for k in ['position','orbital']:
    tags=indices[k];n=len(defs['labels'][k]);result[k].append(np.bincount(tags,weights=prod,minlength=n));error[k].append(np.bincount(tags,weights=abs(delta),minlength=n));reference[k].append(np.bincount(tags,weights=abs(label),minlength=n));sensitivity[k].append(np.bincount(tags,weights=abs(sens),minlength=n));counts[k]=np.bincount(tags,minlength=n)
   sums=np.zeros(4);errs=np.zeros(4);refs=np.zeros(4);sensitivity_sum=np.zeros(4)
   for e,(begin,end) in enumerate(zip(g['boundaries'][:-1],g['boundaries'][1:])):
    a,b=g['keys'][e,3:];na,nb=g['counts'][a],g['counts'][b];d=delta[begin:end].reshape(2,na,2,nb);l=label[begin:end].reshape(2,na,2,nb);se=sens[begin:end].reshape(2,na,2,nb)
    def coeff(t):return [(t[0,:,0,:]+t[1,:,1,:])/2,(t[0,:,1,:]+t[1,:,0,:])/2,(t[1,:,0,:]-t[0,:,1,:])/(2j),(t[0,:,0,:]-t[1,:,1,:])/2]
    ss=[se[0,:,0,:]+se[1,:,1,:],se[0,:,1,:]+se[1,:,0,:],1j*(se[1,:,0,:]-se[0,:,1,:]),se[0,:,0,:]-se[1,:,1,:]]
    for h,(dc,lc,sc) in enumerate(zip(coeff(d),coeff(l),ss)):
     sums[h]+=(dc*sc).real.sum();errs[h]+=2*abs(dc).sum();refs[h]+=2*abs(lc).sum();sensitivity_sum[h]+=abs(sc).sum()
   result['spin'].append(sums);error['spin'].append(errs);reference['spin'].append(refs);sensitivity['spin'].append(sensitivity_sum);counts['spin']=np.full(4,len(delta))
   close=max(abs(np.sum(result[k][-1])-tot) for k in result);assert close<=1e-8,(sid,close);quality.append(close)
   if ti%25==0:print(m['id'],'reduce',ti,'closure',close,flush=True)
  arrays=dict(structures=np.array(ids),total_first_order=np.array(total),closure_abs=np.array(quality),old_position_contribution=np.array(old_parts))
  if window_energies is not None:arrays['window_energies']=np.array(window_energies)
  for k in result:
   arrays.update({k+'_contribution':np.array(result[k]),k+'_abs_error_sum':np.array(error[k]),k+'_abs_DFT_sum':np.array(reference[k]),k+'_abs_sensitivity_sum':np.array(sensitivity[k]),k+'_element_count':counts[k]})
  np.savez_compressed(t.dest/'binned-statistics.npz',**arrays)
  slim.save(t.dest/'completion.json',dict(done=True,model=m['id'],max_closure_abs=max(quality),structures=300,sensitivity_bands='valence109:288',precision='N3 fp64 bs1 float64 magmom complex128 diffusion_iterations2',epoch=m['epoch']))
  t.receipt['manifest']=dict(path=str(M/'first-order-inputs.json'),sha256=slim.sha(M/'first-order-inputs.json'),records=[dict(state_id=sid,source_id=sid,kind='training') for sid in ids]);t.finish()
if __name__=='__main__':
 slot=local_slot()
 run(int(sys.argv[1]))
