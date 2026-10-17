"""Run a missing-work continuation only after both bounded-memory pilots pass."""
import sys,json,importlib.util
from pathlib import Path
F=Path(__file__).resolve().parents[1];E=F.parents[1]
spec=importlib.util.spec_from_file_location('repair',F/'run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
for index in [0,5]:
 p=E/'memory-pilot'/r.old.MODELS[index]['id'];state=json.loads((p/'completion.json').read_text());checks=json.loads((p/'equivalence.json').read_text())
 assert state['passed'] and state['repair_sha256_unchanged'] and checks and all(c['passed'] for c in checks),(p,state)
 assert state['peak_process_tree_RSS_bytes']<100*2**30,state
index=int(sys.argv[1]);r.run(index,'repaired-full')
assert json.loads((E/'repaired-full'/r.old.MODELS[index]['id']/'completion.json').read_text())['passed']
