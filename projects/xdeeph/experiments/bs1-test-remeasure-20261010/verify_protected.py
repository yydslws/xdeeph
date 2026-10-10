import hashlib,json,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
before=json.loads((OUT/'sha256-before.json').read_text());after={};changed=[]
for path,expected in before.items():
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 after[path]=h.hexdigest()
 if after[path]!=expected:changed.append(path)
(OUT/'sha256-after.json').write_text(json.dumps(after,indent=2)+'\n')
(OUT/'sha256-verification.json').write_text(json.dumps({'checked_files':len(before),'changed_files':changed,'all_unchanged':not changed},indent=2)+'\n')
print({'checked_files':len(before),'changed_files':changed})
sys.exit(bool(changed))
