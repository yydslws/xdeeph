from pathlib import Path
import json,hashlib,tomllib,shutil
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/accuracy-vs-paper-20261016-v1';C=E/'control'
def load(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
paths={R/'HANDOFF.md',R/'AGENTS.md',Path('/share/lws/AGENTS.md')}
old=['experiments/supercell-size-test-20261015-v1/control/models.json','experiments/smoothness-hopping-bands-20261014-v1/control/models.json','experiments/smoothness-hopping-bands-20261014-v1/control/scan-definition.json','experiments/smoothness-hopping-bands-20261014-v1/control/workflow.py','experiments/supercell-size-test-20261015-v1/control/workflow.py','experiments/supercell-size-test-20261015-v1/control/infer_runner.py','experiments/supercell-size-test-20261015-v1/control/pilot.sbatch','experiments/bs4-model-fix-check-20261016-v1/control/pilot.sbatch','experiments/bs4-model-fix-check-20261016-v1/control/workflow.py','experiments/bs4-model-fix-check-20261016-v1/control/infer_runner.py','experiments/bs4-model-fix-check-20261016-v1/control/prepare.py','experiments/bs4-model-fix-check-20261016-v1/control/merge.py','experiments/bs4-model-fix-check-20261016-v1/control/reservation.py','experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py','code/evaluation/physical_consistency.py','control/se-taylor-wide-v1/infer_compressed.py','results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml']
paths.update(R/x for x in old)
models=load(R/old[0])+load(R/old[1])[:4]
for m in models:
 p=Path(m['source']);cfgp=p/'train.toml';paths.update([cfgp,p/'variables.json']);cfg=tomllib.loads(cfgp.read_text());v=load(p/'variables.json');m['train_config']=cfg;m['params_size']=v['params_size']
 split=Path(m.get('split',cfg['data']['_dataset_split_json']));assert split.is_file(),split;m['split']=str(split);paths.add(split);s=load(split);m['split_counts']={k:len(x) for k,x in s.items() if isinstance(x,list)};m['test_ids']=sorted(map(str,s['test']));assert len(m['test_ids'])==({'NiBr2':100,'CrI3':196}[m['material']]);assert set(s['test']).isdisjoint(s['train']) and set(s['test']).isdisjoint(s['validate'])
 graph=R/'datasets'/f"{m['material']}-graph"/f"{m['material']}-mag.train-{'HSwithM' if m['material']=='NiBr2' else 'HwithM'}.memory.npz";m['graph']=str(graph);paths.add(graph)
 for kind in ['params','states']:
  q=p/kind/'best.pytree'/f"epoch_{m['epoch']}";assert q.is_dir(),q;paths.update(x for x in q.rglob('*') if x.is_file())
 run=p.name.removesuffix('-model') if m['material']=='NiBr2' else p.parent.name
 rec=R/'control/runs'/m['material']/(run+'.json');assert rec.is_file();paths.add(rec);m['run_record']=load(rec)
 log=Path(cfg['data']['_log_path']);
 if log.exists():paths.add(log);m['train_log']=str(log)
save(C/'models.json',models)
for name in ['merge.py','reservation.py']:
 shutil.copyfile(R/'experiments/bs4-model-fix-check-20261016-v1/control'/name,C/name)
save(C/'sha256-before.json',{str(p):sha(p) for p in sorted(paths)})
print('Prepared',len(models),'models;',len(paths),'protected files',flush=True)
