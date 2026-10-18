from ref_tasklib import *
import tomllib,signal,time,h5py
from scipy import linalg
import storage_slim as slim
slim.BASE=E;slim.CACHE=C/'unused-cache';slim.POLICY.update(mode='stats-only',models=[],structures=[])
class LocalTask(slim.Task):
 def __exit__(self,typ,err,tb):
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err),source_hashes=self.hashes,node_local_scratch_preserved=str(self.scratch));save(self.dest/'receipt.json',self.receipt)
  return False

def main(stage,index):
 pr=Protect(f'{stage}-{index}-sha256');pr.add(R/'HANDOFF.md');pr.add(R/'control/robust-implied-exchange-20261010-v1/regression.py')
 models=pr.js(NI/'models.json');m=models[[1,2][index]];name=m['id'];inp=pr.js(M/'first-order-inputs.json');source=pr.add(inp['source']);pr.add(inp['graph']);pr.add(M/'reference.npz');pr.add(M/'DFT-training-occupied-eigenvalues.npy')
 old=pr.arr(NI/'retry2/models'/name/'statistics.npz');oldg=pr.js(NI/'retry2/models'/name/'global-gauge.json');v2=pr.arr(V/'models'/name/'binned-statistics.npz')
 assert np.array_equal(old['structures'],v2['structures']);assert np.max(abs(old['total']-v2['total_first_order']))<1e-8
 ids=list(map(str,old['structures']));ref=pr.arr(M/'reference.npz');assert ids==list(map(str,ref['structures']))
 if stage=='full':assert json.loads((E/'pilot'/name/'comparison.json').read_text())['passed']
 cfgpath=pr.add(R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml')
 for code in [R/'control/storage-slim-20261011/v2/mechanism-slim.py',OSC/'control/pilot.py',R/'control/energy-validation-20261009-v1/analyze_energy.py']:pr.add(code)
 # Import existing read-only geometry/permutation assembly; all caches go to owned scratch.
 s=module('saved_mechanism',R/'control/storage-slim-20261011/v2/mechanism-slim.py');s.initialize();g=s.G
 sb=s.pc.decode_spatial_overlap(g['ov'],g['keys'],g['counts'],g['common']);sf=np.concatenate([linalg.block_diag(b,b).ravel() for b in sb]).astype(complex)
 br=np.zeros(len(sf),bool);hop=np.ones(len(sf),bool);bs=np.zeros(len(sf),bool)
 for e,k in enumerate(g['keys']):
  if np.all(k[:3]==0) and k[3]==k[4]:
   lo,hi=g['boundaries'][e:e+2];hop[lo:hi]=False
   if g['atoms'][k[3]]==35:
    br[lo:hi]=True;n=g['counts'][k[3]];ii=np.r_[np.arange(3),np.arange(3)+n];mask=np.zeros((2*n,2*n),bool);mask[np.ix_(ii,ii)]=True;bs[lo:hi]=mask.ravel()
 masks=[np.ones(len(sf),bool),br,hop,bs];den=np.array([np.vdot(sf[q],sf[q]).real for q in masks]);assert (den>0).all()
 selected=ids[:20] if stage=='pilot' else ids
 with LocalTask(stage+'-'+name,E/stage/name,peak_bytes=16*2**30,model_id=name) as t:
  t.hashes.update(pr.h)
  if stage=='pilot':
   pilot=module('graph_subset_util',OSC/'control/pilot.py');slim.BASE=E;slim.POLICY.update(mode='stats-only',models=[],structures=[])
   graph=t.scratch/'graphs/pilot.infer-HSwithM.memory.npz';graph.parent.mkdir();pilot.graph_subset(source,selected,graph)
  else:graph=Path(inp['graph'])
  runtime=t.model(m['source_model'],m['epoch'],m['kind']);cfg=tomllib.loads(cfgpath.read_text());cfg['model'].update(model_dir=str(runtime),load_model_epoch=m['epoch']);cfg['data']['dataloader']['batch_size']=1
  save(t.dest/'sha256-before.json',{**pr.h,**t.hashes})
  print('inference begin',stage,name,len(selected),flush=True);pred=t.infer(cfg,graph);assert set(pred)==set(selected);print('inference done',flush=True)
  cs=[];dftcs=[];total=[];energies=[];compare=[]
  for i,sid in enumerate(selected):
   ti=ids.index(sid)
   with h5py.File(pred[sid]) as f:
    assert f['entries'].dtype==np.complex128 and np.array_equal(f['atom_pairs'][:],g['keys']);v=f['entries'][:]
   label=s.w.npy(g['z'],f'{g["ix"][sid]}:label.npy').ravel()[g['perm']].astype(complex);delta=v-label
   cs.append([np.vdot(sf[q],delta[q]).real/d for q,d in zip(masks,den)])
   dftcs.append(np.vdot(sf[bs],label[bs]).real/den[-1])
   sens=np.load(pr.add(V/'sensitivities'/f'{sid}.npy'));total.append((sens*delta).real.sum())
   assert abs(cs[-1][0]-old['global_c_per_structure'][ti])<1e-10
   assert abs(total[-1]-old['total'][ti])<1e-8
   if stage=='pilot':
    geom=s.energy.geometry(source,g['ix'][sid]);blocks=s.pc.read_hdf5_blocks(pred[sid],g['keys'],g['counts']);ev,quality=s.energy.eigens(blocks,geom,verify=i==0);energy=float(ev[:,108:288].sum(1).mean());energies.append(energy)
    assert abs(energy-v2['window_energies'][ti,2])<1e-8
   if i%25==0:print('reduce',i,flush=True)
  cs=np.array(cs);np.savez_compressed(t.dest/'references.npz',structures=np.array(selected),c=cs,methods=np.array(['full','Br_onsite','hopping','Br_s']),dft_Br_s=np.array(dftcs),total=np.array(total),denominators=den,raw_valence_energy=np.array(energies) if stage=='pilot' else v2['window_energies'][:,2],energy_source=np.array('new_pilot_eigensolve' if stage=='pilot' else 'saved_v2'))
  if stage=='pilot':
   x=ref['X'][:len(selected)];new=float(jfit(x,np.array(energies)[:,None])[0,0]);prior=float(jfit(x,v2['window_energies'][:len(selected),2,None])[0,0]);diff=abs(new-prior)
   save(t.dest/'comparison.json',dict(passed=diff<=1e-8,new_J13=new,v2_same_subset_J13=prior,J_absolute_difference=diff,tolerance=1e-8,structures=len(selected)))
   assert diff<=1e-8
  t.hashes.update(pr.h);t.receipt['manifest']=dict(records=[dict(state_id=sid,source_id=sid,kind='training') for sid in selected]);t.finish()
 pr.finish();print('DONE',stage,name,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
