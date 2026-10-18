"""Read only x/magmom/structure-ID archive members; never load H or S."""
import csv,hashlib,io,json,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1]
a=defaultdict(list)
for r in csv.DictReader((E/'atoms.csv').open()):a[r['material'],r['structure_id']].append(r)
files={'NiBr2':R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz','CrI3':Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')}
checks={}
for mat,p in files.items():
 st=p.stat();member_hashes={};count=0
 with zipfile.ZipFile(p) as z:
  def arr(key):
   key+='.npy';b=z.read(key);member_hashes[key]=hashlib.sha256(b).hexdigest();return np.load(io.BytesIO(b),allow_pickle=True)
  ids=list(map(str,arr('__info__:all_structure_id')))
  assert set(ids)=={s for m,s in a if m==mat}
  for i,sid in enumerate(ids):
   mag=arr(f'{i}:magmom');x=arr(f'{i}:x');rs=a[mat,sid];assert len(rs)==len(x)
   for r in rs:
    j=int(r['atom_index_0based']);assert int(x[j])==int(r['atomic_number'])
    assert float(mag[j,1])==float(r['magnitude_muB']) and int(mag[j,0])==int(r['magnetic_flag'])
    count+=1
  assert all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in member_hashes.items())
 after=p.stat();assert (st.st_size,st.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
 checks[mat]=dict(graph=str(p),size_bytes=st.st_size,mtime_ns=st.st_mtime_ns,structures=len(ids),atoms_verified=count,exact_match=True,member_sha256_start_and_end=member_hashes)
(E/'graph-moments-verification.json').write_text(json.dumps(checks,indent=2)+'\n')
print({m:dict(structures=c['structures'],atoms=c['atoms_verified'],exact_match=c['exact_match']) for m,c in checks.items()})
