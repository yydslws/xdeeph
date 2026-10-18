"""Bounded magnitude scans. Reuse existing CPU inference code, write only audit outputs."""
import sys
from pathlib import Path
ROOT=Path('/share/lws/projects/xdeeph');OLD=ROOT/'experiments/frozen-vs-full-response-20261018-v1'
sys.path.insert(0,str(OLD/'control'))
from response_core import *
AUDIT=ROOT/'experiments/moment-range-audit-20261018-v1';OUT=AUDIT/'supplementary/scans'
p.E=AUDIT;p.C=AUDIT/'control';p.slim.BASE=AUDIT
TARGETS=[('129',2,28),('4',14,35),('171',25,35)]

def run(ti,mi):
 assert os.environ.get('SLURM_JOB_ID') and mi in [0,5]
 sid,atom,znum=TARGETS[ti];m=MS[mi];root=OUT/sid/m['id'];root.mkdir(parents=True,exist_ok=True)
 prot=p.Protection(root/'protection');prot.add(GRAPHS['NiBr2'],m['split'],Path(__file__),OLD/'control/response_core.py',AUDIT/'control/predeclared.md')
 table=AUDIT/'atoms.csv';prot.add(table)
 train=set(map(str,json.loads(Path(m['split']).read_text())['train']))
 with table.open() as f:vals=[float(r['magnitude_muB']) for r in csv.DictReader(f) if r['material']=='NiBr2' and r['structure_id'] in train and int(r['atomic_number'])==znum]
 lower=min(vals);assert len(vals)==(2700 if znum==28 else 5400)
 with zipfile.ZipFile(GRAPHS['NiBr2']) as z:
  lookup={str(s):i for i,s in enumerate(rd(z,'__info__:all_structure_id'))};idx=lookup[sid];rec=p.record(z,idx)
 original=np.asarray(rec['magmom'],np.float64);assert int(rec['x'][atom])==znum and original[atom,1]<lower
 records=[(idx,sid+'__original',None)]
 for j,mag in enumerate(np.linspace(lower-.002,lower+.002,21)):
  repl=original.copy();repl[atom,1]=mag;records.append((idx,f'{sid}__mag{j:02d}',repl))
 cache=OLD/'pair-energy-cache'/m['id']/(sid+'.json');previous=None
 if cache.exists():prot.add(cache);previous=json.loads(cache.read_text())['full_energy_eV']
 else:
  candidates=[OLD/phase/m['id']/sid/'statistics.json' for phase in ['pilot','full','full-recovery','pilot-recovery']]
  source=next(q for q in candidates if q.exists());prot.add(source);previous=json.loads(source.read_text())['zero']['original_energy_eV']
 task=p.LocalTask('moment-scan-'+sid+'-'+m['id'],root/'run',peak_bytes=8*2**30,model_id=m['id']);mon=p.Monitor(task.scratch);passed=False
 try:
  with task:
   predictions=infer_task(task,m,records);assert set(predictions)=={r[1] for r in records}
   readback=[]
   with zipfile.ZipFile(Path(task.receipt['graph']['path'])) as z:
    for j,(_,state,repl) in enumerate(records):
     expected=original if repl is None else repl;actual=rd(z,f'{j}:magmom');assert actual.dtype==np.float64 and np.array_equal(actual,expected)
     mask=np.ones(original.shape,bool);mask[atom,1]=False;assert np.array_equal(actual[mask],original[mask])
     for key in ['x','pos','lattice','edge_key','edge_index','edge_attr','overlap']:assert np.array_equal(rd(z,f'{j}:{key}'),rec[key])
     readback.append(dict(state=state,magnitude_muB=float(actual[atom,1]),only_target_magnitude_changed=True))
   save(root/'input-readback.json',dict(atom_index=atom,atomic_number=znum,training_lower_muB=lower,rows=readback))
   counts,S=p.sb_for(rec,'NiBr2',prot);sites=p.onsite(rec,S);category='Ni_d' if znum==28 else 'Br_p';target=next(s for s in sites if s['atom']==atom and s['category']==category)
   rows=[]
   with threadpool_limits(limits=int(os.environ['SLURM_CPUS_PER_TASK'])):
    band=Bands(rec,counts,S,288,8)
    for j,(_,state,repl) in enumerate(records):
     path=predictions[state]
     with p.h5py.File(path) as hf:assert hf['entries'].dtype==np.complex128
     H=p.pc.read_hdf5_blocks(path,rec['edge_key'],counts);energy,gap,_=band.evaluate(H);scalars={}
     for s in sites:
      h=H[s['edge']];n=len(h)//2;h0=(h[:n,:n]+h[n:,n:])/2;ss=s['S'];d=h0[np.ix_(s['ix'],s['ix'])];scalars[str(s['atom'])+'/'+s['category']]=float(np.vdot(ss,d).real/np.vdot(ss,ss).real)
     c=scalars[str(atom)+'/'+category]
     if j==0:assert abs(energy-previous)<=1e-8,('original mismatch',energy,previous)
     row=dict(state=state,kind='original' if j==0 else 'grid',grid_index=None if j==0 else j-1,magnitude_muB=float(original[atom,1] if repl is None else repl[atom,1]),target_scalar_eV=c,band_energy_eV=energy,gap_eV=gap,energy_minus_original_eV=energy-rows[0]['band_energy_eV'] if rows else 0.,scalar_minus_original_eV=c-rows[0]['target_scalar_eV'] if rows else 0.,onsite_scalars_eV=scalars)
     rows.append(row);save(root/'progress.json',dict(points_done=len(rows),points_total=22,last=row));print('POINT',sid,m['id'],len(rows),energy,flush=True)
   clipped=rows[11];assert abs(clipped['magnitude_muB']-lower)<1e-15
   grid=rows[1:];steps=np.diff([r['band_energy_eV'] for r in grid]);csteps=np.diff([r['target_scalar_eV'] for r in grid]);k=int(np.argmax(abs(steps)))
   stats=dict(model=m['id'],structure=sid,atom_index=atom,atomic_number=znum,magnetic_flag=int(original[atom,0]),category=category,training_lower_muB=lower,original_magnitude_muB=float(original[atom,1]),cpu=True,float_type='fp64',batch_size=1,original_control_difference_eV=rows[0]['band_energy_eV']-previous,clipped_energy_change_eV=clipped['energy_minus_original_eV'],clipped_scalar_change_eV=clipped['scalar_minus_original_eV'],scan_energy_range_eV=float(np.ptp([r['band_energy_eV'] for r in grid])),max_adjacent_energy_change_eV=float(max(abs(steps))),max_adjacent_scalar_change_eV=float(max(abs(csteps))),max_step_bracket_muB=[grid[k]['magnitude_muB'],grid[k+1]['magnitude_muB']],rows=rows)
   save(root/'statistics.json',stats);save(task.dest/'statistics.json',stats);task.receipt['manifest']=dict(records=[dict(state_id=state,source_id=sid,kind='magnitude_scan') for _,state,_ in records]);task.hashes.update(prot.hashes);task.finish();prot.finish();passed=True
   save(root/'completion.json',dict(done=True,grid_points=21,original_control=True,source_hashes_unchanged=True))
 finally:mon.close(root/'resources.json',passed)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
