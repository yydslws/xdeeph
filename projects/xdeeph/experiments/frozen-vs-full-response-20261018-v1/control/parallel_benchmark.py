"""Read-only timing/numerical equivalence; no new scientific settings."""
from response_core import *
assert os.environ.get('SLURM_JOB_ID')
results=[]
for mi,si in [(0,0),(8,0)]:
 m=MS[mi];sel=SEL[m['material']]['selected'][si];root=E/'pilot'/m['id']/sel['id'];receipt=json.loads((root/'run/receipt.json').read_text());scratch=Path(receipt['scratch'])
 assert receipt['hostname']==__import__('socket').gethostname()
 with zipfile.ZipFile(GRAPHS[m['material']]) as z:rec=p.record(z,sel['index'])
 hf=next((scratch/'outputs').rglob(sel['id']+'__r000/hamiltonian_pred.h5'))
 import tempfile
 with tempfile.TemporaryDirectory(prefix='fvf-parallel-check-') as td:
  prot=p.Protection(Path(td)/'protection');counts,S=p.sb_for(rec,m['material'],prot);H=p.pc.read_hdf5_blocks(hf,rec['edge_key'],counts)
  baseline=None
  for threads in [1,2,8]:
   with threadpool_limits(limits=threads):
    band=Bands(rec,counts,S,288 if m['material']=='NiBr2' else 280,8);start=time.monotonic();values=[band.evaluate(H)[0] for _ in range(2)];elapsed=(time.monotonic()-start)/2
   if baseline is None:baseline=values[0]
   assert max(abs(x-baseline) for x in values)<=1e-10
   results.append(dict(model=m['id'],threads=threads,seconds_per_energy=elapsed,max_energy_difference_eV=max(abs(x-baseline) for x in values)))
  prot.finish()
save(C/'parallel-benchmark.json',dict(passed=True,rows=results));print(results,flush=True)
