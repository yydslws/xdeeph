from pathlib import Path
import time,json,zipfile
O=Path(__file__).resolve().parent
old=json.loads((O/'transfer.json').read_text());t=time.time()
exec((O/'network.py').read_text().split('\ntry:\n records=')[0])
stats=old
f=next(f for f in json.loads((O/'record.json').read_text())['files'] if 'NiBr2' in f['key']);r=Remote(f['links']['self'])
with zipfile.ZipFile(r) as z:
 selected=[e for e in z.infolist() if not e.is_dir() and str(Path(e.filename).parent)=='1']
 p=O/'sample/NiBr2/1';p.mkdir(parents=True)
 for e in selected:
  with z.open(e) as src,(p/Path(e.filename).name).open('xb') as out:
   while b:=src.read(1024*1024):out.write(b)
stats['refetch_reason']='First direct comparison required orbital convention audit after initial NiBr2 sample cleanup; fetched only the same single structure again.'
stats['refetch_seconds']=time.time()-t;stats['seconds']+=time.time()-t
(O/'transfer.json').write_text(json.dumps(stats,indent=2))
print('NiBr2 sample restored',stats['range_bytes'],flush=True)
