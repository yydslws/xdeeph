"""Recover saved numerical checks after np.bool_ JSON serialization failure."""
from response_core import *
import runpy,itertools
root=Path(sys.argv[1]);data=json.loads((root/'statistics.json').read_text());receipt=json.loads((root/'run/receipt.json').read_text());assert receipt.get('reason')=="TypeError('Object of type bool is not JSON serializable')";assert len(data['rows'])==104
m=next(m for m in MS if m['id']==data['model']);sel=next(s for s in SEL[m['material']]['selected'] if s['id']==data['structure'])
with zipfile.ZipFile(GRAPHS[m['material']]) as z:rec=p.record(z,sel['index'])
prot=p.Protection(root/'k-check-recovery-protection');counts,S=p.sb_for(rec,m['material'],prot);H0=p.pc.read_hdf5_blocks(next((Path(receipt['scratch'])/'outputs').rglob(data['structure']+'__r000/hamiltonian_pred.h5')),rec['edge_key'],counts)
# Actual inference output may include a dataset directory above the state.
with threadpool_limits(limits=int(os.environ['SLURM_CPUS_PER_TASK'])):
 fine=Bands(rec,counts,S,288 if m['material']=='NiBr2' else 280,12);f0,_,_=fine.evaluate(H0)
rows=[]
for a,b in itertools.product(range(2),repeat=2):
 group=[r for r in data['k_checks'] if r['kind']=='pair' and r['a']==a and r['b']==b];assert len(group)==4
 for source in ['frozen','full']:
  x=float(sum(r['si']*r['sj']*r[source+'_8_eV'] for r in group)/4*1000/np.deg2rad(20)**2);y=float(sum(r['si']*r['sj']*r[source+'_12_eV'] for r in group)/4*1000/np.deg2rad(20)**2);change=abs(x-y)/max(abs(y),.01);rows.append(dict(kind='pair_K',a=a,b=b,source=source,k8_meV=x,k12_meV=y,relative_change=change,passed=bool(change<.01)))
for r in data['k_checks']:
 if r['kind']!='global':continue
 for source in ['frozen','full']:
  x=(r[source+'_8_eV']-data['zero']['original_energy_eV'])*1000;y=(r[source+'_12_eV']-f0)*1000;change=abs(x-y)/max(abs(y),.01);rows.append(dict(kind='global_delta',source=source,k8_meV=x,k12_meV=y,relative_change=change,passed=bool(change<.01)))
prot.finish();save(root/'k-check.json',dict(passed=all(r['passed'] for r in rows),rows=rows,reconstructed_from_saved_eigenenergies=True,baseline_k12_recomputed_once=True));save(root/'k-check-serialization-recovery.json',dict(original_error=receipt['reason'],saved_statistics_sha256=sha(root/'statistics.json'),changed_numerical_settings=False))
sys.argv=[str(C/'finalize_saved_task.py'),str(root)];runpy.run_path(str(C/'finalize_saved_task.py'),run_name='__main__')
