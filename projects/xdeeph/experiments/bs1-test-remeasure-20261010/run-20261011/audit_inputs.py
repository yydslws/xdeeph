from pathlib import Path
import json,zipfile,hashlib
OUT=Path(__file__).resolve().parent
manifest=json.loads((OUT.parent/'manifest.json').read_text());rows=[]
for name,p in manifest['profiles'].items():
 with zipfile.ZipFile(p['source']) as a,zipfile.ZipFile(p['graph']) as b:
  checked=0
  for i,r in enumerate(p['records']):
   for field in ['label','shape_mask','mask','edge_key','x','magmom']:
    key=f"{r['source_index']}:{field}.npy";key2=f'{i}:{field}.npy'
    if key not in a.namelist():continue
    assert hashlib.sha256(a.read(key)).digest()==hashlib.sha256(b.read(key2)).digest(),(name,i,field)
    checked+=1
  rows.append({'profile':name,'structures':len(p['records']),'checked_arrays':checked,'all_equal':True,'source':p['source'],'graph':p['graph']})
(OUT/'input-audit.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)
