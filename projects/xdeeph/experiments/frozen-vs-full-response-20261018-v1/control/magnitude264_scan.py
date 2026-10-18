"""Authorized 264 single-magnitude intervention; CPU Slurm only."""
from response_core import *

OUT=E/'supplementary/magnitude264-scan'


def run(mi):
 assert os.environ.get('SLURM_JOB_ID'),'CPU Slurm required'
 assert mi in [0,5]
 m=MS[mi];root=OUT/m['id'];root.mkdir(parents=True,exist_ok=True)
 prot=p.Protection(root/'protection')
 prot.add(GRAPHS['NiBr2'],m['split'],Path(__file__),C/'response_core.py',OUT/'amendment-snapshot.md')
 table=R/'results/summaries/magnetic-pairs-decomposition-20261009-v1/atom-directions-vs-group-reference.csv'
 prot.add(table)
 split=json.loads(Path(m['split']).read_text())
 training=set(map(str,split['train']))
 with table.open() as f:
  mags=[float(r['magnitude']) for r in csv.DictReader(f) if r['material']=='NiBr2' and r['structure_id'] in training and r['atomic_number']=='28']
 lower=min(mags);assert len(mags)==2700
 assert abs(lower-1.3788100481033325)<1e-12
 with zipfile.ZipFile(GRAPHS['NiBr2']) as z:
  lookup={str(s):i for i,s in enumerate(rd(z,'__info__:all_structure_id'))}
  idx=lookup['264'];rec=p.record(z,idx)
 original=np.asarray(rec['magmom'],np.float64)
 assert int(rec['x'][5])==28 and original[5,1]<lower
 points=np.linspace(lower-.002,lower+.002,21)
 assert abs(points[10]-lower)<1e-15
 records=[(idx,'264__original',None)]
 for j,mag in enumerate(points):
  replacement=original.copy();replacement[5,1]=mag
  mask=np.ones(original.shape,bool);mask[5,1]=False
  assert np.array_equal(replacement[mask],original[mask])
  records.append((idx,f'264__mag{j:02d}',replacement))
 cache=E/'pair-energy-cache'/m['id']/'264.json'
 dftcache=E/'pair-energy-cache/NiBr2-DFT/264.json'
 source=E/'pairs-500'/m['id']/'107/statistics.json'
 dftsource=E/'pairs-500'/MS[0]['id']/'107/statistics.json'
 prot.add(cache,dftcache,source,dftsource)
 previous=json.loads(cache.read_text())['full_energy_eV']
 raw=json.loads(source.read_text());partner=raw['partners'].index('264')
 efrozen=raw['sources']['model']['frozen_energy_eV'][partner]
 dft=json.loads(dftsource.read_text());dftfrozen=dft['sources']['DFT']['frozen_energy_eV'][dft['partners'].index('264')]
 dftrelax=json.loads(dftcache.read_text())['full_energy_eV']-dftfrozen
 task=p.LocalTask('magnitude264-'+m['id'],root/'run',peak_bytes=8*2**30,model_id=m['id'])
 mon=p.Monitor(task.scratch);passed=False
 try:
  with task:
   predictions=infer_task(task,m,records)
   assert set(predictions)==set(r[1] for r in records)
   # Read back every actual serialized input, not only the proposed replacement.
   graph=Path(task.receipt['graph']['path'])
   readback=[]
   with zipfile.ZipFile(graph) as z:
    for j,(_,sid,replacement) in enumerate(records):
     expected=original if replacement is None else replacement
     actual=rd(z,f'{j}:magmom');assert actual.dtype==np.float64 and np.array_equal(actual,expected)
     for key in ['x','pos','lattice','edge_key','edge_index','edge_attr','overlap']:
      assert np.array_equal(rd(z,f'{j}:{key}'),rec[key]),(sid,key)
     readback.append(dict(state=sid,target_magnitude_muB=float(actual[5,1]),all_other_fields_unchanged=True))
   save(root/'input-readback.json',dict(atom_index=5,only_changed_field='magmom[5,1]',training_lower_muB=lower,rows=readback))
   counts,S=p.sb_for(rec,'NiBr2',prot)
   sites=p.onsite(rec,S);ni=[s for s in sites if s['category']=='Ni_d']
   assert len(ni)==9
   rows=[]
   with threadpool_limits(limits=int(os.environ['SLURM_CPUS_PER_TASK'])):
    band=Bands(rec,counts,S,288,8)
    for j,(_,sid,replacement) in enumerate(records):
     path=predictions[sid]
     with p.h5py.File(path) as hf:assert hf['entries'].dtype==np.complex128
     H=p.pc.read_hdf5_blocks(path,rec['edge_key'],counts)
     energy,gap,_=band.evaluate(H)
     scalar={}
     for s in ni:
      h=H[s['edge']];n=h.shape[0]//2;h0=(h[:n,:n]+h[n:,n:])/2;d=h0[np.ix_(s['ix'],s['ix'])];ss=s['S']
      scalar[str(s['atom'])]=float(np.vdot(ss,d).real/np.vdot(ss,ss).real)
     row=dict(state=sid,kind='original' if j==0 else 'grid',grid_index=None if j==0 else j-1,
       magnitude_muB=float(original[5,1] if replacement is None else replacement[5,1]),
       target_Ni_d_scalar_eV=scalar['5'],all_Ni_d_scalars_eV=scalar,
       mean_Ni_d_scalar_eV=float(np.mean(list(scalar.values()))),
       band_energy_eV=energy,full_global_gap_eV=gap,metallic=bool(gap<=0),
       pair_107_to_264_relax_eV=energy-efrozen)
     if j==0:
      assert abs(energy-previous)<=1e-8,('original energy mismatch',energy,previous)
     row['energy_minus_original_eV']=energy-rows[0]['band_energy_eV'] if rows else 0.
     row['target_scalar_minus_original_eV']=scalar['5']-rows[0]['target_Ni_d_scalar_eV'] if rows else 0.
     rows.append(row)
     save(root/'progress.json',dict(points_done=len(rows),points_total=len(records),last=row))
     print('POINT',m['id'],len(rows),row['magnitude_muB'],energy,energy-efrozen,flush=True)
   clipped=rows[11];assert clipped['grid_index']==10 and abs(clipped['magnitude_muB']-lower)<1e-15
   result=dict(model=m['id'],atom_index=5,training_lower_muB=lower,original_magnitude_muB=float(original[5,1]),
      original_energy_cache_eV=previous,original_control_energy_difference_eV=rows[0]['band_energy_eV']-previous,
      frozen_pair_energy_eV=efrozen,frozen_pair_reused_reason='target magnitude does not enter the frozen direction-only rotation',
      DFT_original_pair_relax_eV=dftrelax,original_pair_relax_eV=previous-efrozen,
      clipped_pair_relax_eV=clipped['pair_107_to_264_relax_eV'],
      clipped_to_DFT_ratio=clipped['pair_107_to_264_relax_eV']/dftrelax,
      clipped_minus_DFT_eV=clipped['pair_107_to_264_relax_eV']-dftrelax,
      same_order_as_original_DFT=bool(.5<=clipped['pair_107_to_264_relax_eV']/dftrelax<=2),
      cpu=True,float_type='fp64',batch_size=1,rows=rows)
   save(root/'statistics.json',result)
   save(task.dest/'statistics.json',result)
   task.receipt['manifest']=dict(records=[dict(state_id=sid,source_id='264',kind='magnitude_scan') for _,sid,_ in records])
   task.hashes.update(prot.hashes);task.finish();prot.finish();passed=True
   save(root/'completion.json',dict(done=True,model=m['id'],points=21,original_control=True,raw_deleted=True,source_hashes_unchanged=True))
 finally:
  mon.close(root/'resources.json',passed)


if __name__=='__main__':run(int(sys.argv[1]))
