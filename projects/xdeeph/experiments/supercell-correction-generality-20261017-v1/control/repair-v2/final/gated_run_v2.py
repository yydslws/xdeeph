import sys,json,importlib.util
from pathlib import Path
F=Path(__file__).resolve().parents[1];E=F.parents[1]
spec=importlib.util.spec_from_file_location('repair',F/'run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
cert=json.loads((F/'pilot-certificates.json').read_text());assert len(cert)==2 and all(v['passed'] for v in cert.values())
for mid,v in cert.items():
 assert all(c['passed'] for c in v['checks']) and v['original_completion']['peak_process_tree_RSS_bytes']<100*2**30
 before=json.loads((E/'memory-pilot'/mid/'repair-sha256-before.json').read_text());assert all(r.old.sha(p)==digest for p,digest in before.items())
index=int(sys.argv[1]);r.run(index,'repaired-full')
assert json.loads((E/'repaired-full'/r.old.MODELS[index]['id']/'completion.json').read_text())['passed']
