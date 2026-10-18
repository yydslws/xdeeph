"""Export identifiable periodic-image tangent blocks and their spectra from v1.
Only runs after reproduction gate; no claimed new tensor reconstruction.
"""
import json,csv
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];R=E.parents[1];O=R/'experiments/lkag-exchange-20261017-v1';C=E/'control'
assert json.loads((C/'reproduction-gate.json').read_text())['passed']
rows=[]
for m in json.loads((C/'models.json').read_text()):
 for s in json.loads((C/'selection.json').read_text())[m['material']]['selected']:
  for name in ['DFT','model']:
   candidates=[O/'noncollinear'/phase/m['id']/s['id']/name/'result.json' for phase in ['full','pilot']];p=next(p for p in candidates if p.exists());v=json.loads(p.read_text())
   for b,k in zip(v['bonds'],v['bond_K_meV']):
    k=np.array(k);ev=np.linalg.eigvals(k);sv=np.linalg.svd(k,compute_uv=False)
    rows.append(dict(material=m['material'],model=m['id'],structure=s['id'],variant=name,i=b['i'],j=b['j'],R_x=b['R'][0],R_y=b['R'][1],R_z=b['R'][2],shell=b['shell'],K_aa=k[0,0],K_ab=k[0,1],K_ba=k[1,0],K_bb=k[1,1],eig1_real=ev[0].real,eig1_imag=ev[0].imag,eig2_real=ev[1].real,eig2_imag=ev[1].imag,singular1=sv[0],singular2=sv[1],source=str(p)))
with (E/'periodic-bond-blocks-v1.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(E/'symmetry-zeros.json').write_text(json.dumps(dict(status='not_identifiable',reason='All references are noncollinear. No verified magnetic symmetry establishing D=0 under the frozen field; 2x2 tangent data do not determine the full antisymmetric 3x3 tensor.'),indent=2)+'\n')
