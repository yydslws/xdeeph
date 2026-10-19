"""Read-only H MAE checkpoint from this task's existing node-local inference."""
import sys,json,zipfile,hashlib,os
from pathlib import Path
import full_worker as w
E=w.E;root=E/'tasks'/sys.argv[1]/sys.argv[2];receipt=json.loads((root/'run/receipt.json').read_text());scratch=Path(receipt['scratch']);assert (scratch/'.owned-task').is_file();graph=next((scratch/'graphs').glob('*.npz'));predfile=next((scratch/'outputs').rglob('hamiltonian_pred.h5'))
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
hashes={str(q):sha(q) for q in [graph,predfile]}
with zipfile.ZipFile(graph) as z:rec=w.p.record(z,0)
np=w.np;counts=np.where(rec['x']==24,14,19);pred=w.p.pc.read_hdf5_blocks(predfile,rec['edge_key'],counts);dft=w.p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19)
mae={}
for name,mask in [('all',[True]*len(pred)),('Cr_onsite',[not np.any(k[:3]) and k[3]==k[4] and rec['x'][k[3]]==24 for k in rec['edge_key']]),('I_onsite',[not np.any(k[:3]) and k[3]==k[4] and rec['x'][k[3]]==53 for k in rec['edge_key']])]:mae[name]=float(np.mean(np.concatenate([abs(a-b).ravel() for a,b,yes in zip(pred,dft,mask) if yes])))*1000
assert all(sha(Path(q))==v for q,v in hashes.items());out=dict(model=sys.argv[1],structure=sys.argv[2],H_MAE_meV=mae,ephemeral_inputs_sha256=hashes,ephemeral_inputs_unchanged=True,note='Read-only checkpoint from already completed task inference; final worker independently recomputes H MAE; node-local inputs are owned derived intermediates, scheduled for task cleanup')
w.save(root/'H-MAE-early.json',out);print(json.dumps(out))
