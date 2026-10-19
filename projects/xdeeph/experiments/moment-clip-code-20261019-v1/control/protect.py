import hashlib,json,shutil,sys
from pathlib import Path
R=Path('/share/lws/projects/xdeeph'); E=R/'experiments/moment-clip-code-20261019-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
if sys.argv[1]=='start':
 paths={R/'HANDOFF.md',R/'AGENTS.md',Path('/share/lws/AGENTS.md')}
 paths.update(p for p in (R/'code').rglob('*.py'))
 paths.update(p for p in (R/'experiments/moment-range-audit-20261018-v1').rglob('*') if p.is_file())
 paths.update(p for p in (R/'experiments/frozen-vs-full-response-20261018-v1/control').glob('*') if p.is_file())
 paths.add(R/'experiments/frozen-vs-full-response-20261018-v1/supplementary/magnitude264-scan/NiBr2-G96-long/statistics.json')
 models=json.loads((R/'experiments/frozen-vs-full-response-20261018-v1/control/models.json').read_text())
 for m in models:
  paths.add(Path(m['split']))
 m=models[0];paths.update(p for p in Path(m['source_model']).rglob('*') if p.is_file())
 paths.update([R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz',Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')])
 (E/'AGENTS.before.txt').write_bytes((R/'AGENTS.md').read_bytes())
 data={'files':{str(p):sha(p) for p in sorted(paths)},'share_free_bytes':shutil.disk_usage('/share').free}
else:
 start=json.loads((E/'sha256-start.json').read_text());data={'files':{p:sha(Path(p)) for p in start['files']},'share_free_bytes':shutil.disk_usage('/share').free}
 data['changed']=[p for p,h in data['files'].items() if h!=start['files'][p]]
(E/f'sha256-{sys.argv[1]}.json').write_text(json.dumps(data,indent=2)+'\n')
print(sys.argv[1],len(data['files']),data.get('changed'))
