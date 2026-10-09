import sys,json
from pathlib import Path
from types import SimpleNamespace
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');sys.path.insert(0,str(C/'runtime-deps'))
import jax._src.lru_cache as lru
lru.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
p=json.loads((C/'energy-plan.json').read_text());records=[]
for m in p['models']:
    group=m['label'].rsplit('-',1)[0];dest=Path(p['root'])/'shared-jax-cache/circle'/group
    cache=lru.LRUCache(str(dest),max_size=1099511627776)
    src=Path('/share/lws/projects/xdeeph/results/NiBr2/se-taylor-v1-fp64')/m['run_id']/'jax-cache';count=0
    for f in src.glob('*-cache'):
        key=f.name.removesuffix('-cache')
        if cache.get(key) is None:cache.put(key,f.read_bytes());count+=1
    records.append({'run':m['run_id'],'source':str(src),'new_entries':count});print(m['label'],count,flush=True)
(C/'inference-cache-seeding.json').write_text(json.dumps(records,indent=2)+'\n')
