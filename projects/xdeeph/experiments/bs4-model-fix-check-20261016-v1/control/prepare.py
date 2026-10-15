from pathlib import Path
import json,tomllib,hashlib,sys,ast
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/bs4-model-fix-check-20261016-v1';C=E/'control'
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
manifest=R/'experiments/bs1-test-remeasure-20261010/manifest.json';batch=R/'experiments/batch-dependence-20261010/manifest.json'
m=load(manifest);b=load(batch);paths={manifest,batch,R/'AGENTS.md',R/'HANDOFF.md',Path('/share/lws/AGENTS.md')};models=[]
for model in m['models']:
 if model['name'] not in ['batch-4','wide-batch-4','wide-batch-4-long']:continue
 model=dict(model);mp=Path(model['model_path']);split=mp.parent/'dataset_split.json';paths.add(split);paths.update([mp/'train.toml',mp/'variables.json'])
 for kind in ['params','states']:
  p=mp/kind/'best.pytree'/f'epoch_{model["checkpoint_epoch"]}';assert p.is_dir(),p;paths.update(q for q in p.rglob('*') if q.is_file())
 train=tomllib.loads((mp/'train.toml').read_text());model['train_loader']=train['data']['dataloader'];model['split']=str(split);model['validation_ids']=sorted(load(split)['validate'])[:64];assert len(model['validation_ids'])==64
 model['jobs']={}
 for bs in [1,4]:
  job=next(j for j in m['jobs'] if j['model_key']==model['key'] and j['bs']==bs);cfg=Path(job['directory'])/'config.toml';paths.add(cfg);profile=m['profiles'][job['profile']];paths.add(Path(profile['graph']));model['jobs'][str(bs)]={'job':job,'config':str(cfg),'profile':profile}
 ids=[r['source_id'] for r in model['jobs']['4']['profile']['records']];assert len(ids)==196 and len(set(ids))==196 and set(ids)==set(load(split)['test'])
 assert model['train_loader']['batch_size']==4 and model['train_loader']['sampler_type']=='by_structure'
 old=tomllib.loads(Path(model['jobs']['4']['config']).read_text())['data']['dataloader'];model['loader_differences']={k:dict(train=v,old_test=old.get(k)) for k,v in model['train_loader'].items() if old.get(k)!=v};models.append(model)
paths.add(Path(b['source_graph']))
for rel in ['experiments/deps-cuda12-stable-20261011-v1/run.py','experiments/deps-cuda12-stable-20261011-v1/bs4-retest.csv','experiments/supercell-residual-source-20261015-v1/control/runner.py','experiments/batch-dependence-20261010/prepare.py','experiments/bs1-test-remeasure-20261010/infer.py','experiments/supercell-size-test-20261015-v1/control/infer_runner.py','experiments/supercell-size-test-20261015-v1/control/workflow.py','experiments/smoothness-hopping-bands-20261014-v1/control/workflow.py','experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py','control/storage-slim-20261011/v2/storage_slim.py','code/evaluation/fp64_noise_validation.py','code/evaluation/physical_consistency.py']:paths.add(R/rel)
assert not (C/'sha256-before.json').exists()
save(C/'sha256-before.json',{str(p):sha(p) for p in sorted(paths)})
# Extract only established helper definitions, with no old experiment initialization.
for src,names,out in [(R/'code/evaluation/fp64_noise_validation.py',['merge_graph'],'merge.py'),(R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py',['tree_bytes','Reservation'],'reservation.py')]:
 text=src.read_text();nodes=[ast.get_source_segment(text,n) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names];(C/out).write_text('\n\n'.join(nodes)+'\n')
save(C/'definition.json',dict(models=models,source_graph=b['source_graph'],selected=b['selected'],space_estimate=dict(share_additional_bytes=256*2**20,limit_bytes=20*2**30,raw_storage='node-local only',audit_structures_max=1),rules=dict(mean_relative_tolerance=.05,identity_relative_tolerance=1e-12,equivalence_relative_tolerance=1e-10,T1_relative_tolerance=1e-8,T1_expected_eV=9.944345090388449e-05)))
(E/'report.md').write_text('结论：检查尚未完成，目前不能判断修正后能否单独用。\n\n本实验仅 CPU、fp64、无训练。所有推理及数值分析在 Slurm 中执行，排除 qdd10nb24a01g1。\n\n开跑前判读规则：c1 或 c2 的 test 结构平均 MAE 与 a 相差 <5%，认定“修好了，可以单独用”。另比较误差变化及预测相对差与 a/a2 自然分组波动；如不超过自然波动，则标为自然波动以内。两种修正按接近 a 的实际程度报告。任一第 1 步检查失败，停止后续计算并如实报告。\n\n全部 MAE 按正式厄米后处理后的 H，与图中 DFT 标签在有效监督元素上取绝对差平均，乘 10^6 得 μeV；先逐结构平均再平均为结构平均，按有效元素数加权为元素合并平均。onsite 指平移向量为零且两原子相同的块，其余为 hopping。预测相对差为 ||H方法−Ha||F/||Ha||F，同一有效元素口径。校准相对波动记录标准差/均值及(最大−最小)/均值。\n\n/share 新增空间预算 256 MiB，小于 20 GiB；不保留全量原始 H。\n\n训练与旧测试 dataloader 差异（正式分组采用训练设置）：\n'+ '\n'.join('- '+x['name']+'：'+json.dumps(x['loader_differences'],ensure_ascii=False) for x in models)+'\n')
print('Prepared',len(models),'models;',len(paths),'protected files')
