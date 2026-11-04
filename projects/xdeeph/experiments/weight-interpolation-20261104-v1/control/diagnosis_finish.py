"""Complete endpoint-only diagnosis; freeze revision3 only on exact original equality."""
import sys,os,json,hashlib,shutil,datetime,subprocess,concurrent.futures
from pathlib import Path
C=Path(__file__).resolve().parent;E=C.parent;sys.path.insert(0,str(C))
import evaluate as ev
from diagnose import run,PY
import numpy as np
load=ev.load;save=ev.save

def compare():
 ms=[m for m in load(C/'models.json') if m['alpha'] in [0.,1.]];checks=[]
 for m in ms:
  split=load(m['split']);native={};original_native={};details=[]
  for chunk in [6,7]:
   for folder,target in [(m['id'],native),('original-r3-'+m['id'],original_native)]:
    for row in load(E/'metrics'/folder/'inference'/f'{chunk:03d}'/'native-metrics.json'):target[row['structure']]=row
  for j,sid in enumerate(split['train']+split['validate']):
   if sid not in split['validate']:continue
   tail=Path('inference')/f'{j//50:03d}'/'structures'/f'{sid}.json';a=load(E/'metrics'/m['id']/tail);b=load(E/'metrics'/('original-r3-'+m['id'])/tail)
   exact=a==b and native[sid]==original_native[sid];details.append(dict(structure=sid,exact=exact,built=a,original=b,built_native=native[sid],original_native=original_native[sid]))
  checks.append(dict(model=m['id'],passed=all(d['exact'] for d in details),structures=len(details),original_MAE=float(np.mean([d['original']['supervised_MAE'] for d in details])),built_MAE=float(np.mean([d['built']['supervised_MAE'] for d in details])),details=details))
 return dict(passed=all(r['passed'] for r in checks),checks=checks,reference='same evaluator applied directly to original checkpoint path; scalar-by-scalar exact equality, no tolerance',job_id=os.environ['SLURM_JOB_ID'])

def main():
 ev.frozen();sub=load(C/'diagnosis-original-jobs.json')
 if any(x['returncode'] for x in sub):
  save(C/'status.json',dict(status='diagnosis_execution_failed',jobs=sub));(C/'endpoint-metric-diagnosis.md').write_text('诊断执行失败，未评估中间点。详见diagnosis-original-jobs.json及诊断日志。\n');raise RuntimeError('Original checkpoint inference failed')
 exact=compare();save(C/'endpoint-original-exact-check.json',exact);print('EXACT_ORIGINAL',exact['passed'],flush=True)
 if not exact['passed']:
  save(C/'status.json',dict(status='stopped_original_endpoint_mismatch'));(C/'endpoint-metric-diagnosis.md').write_text('1a不一致，按用户规则停止，不评估中间点；逐值差异见endpoint-original-exact-check.json。\n');return
 tasks=[(f'diag-native-{i}-{chunk}',[PY,'-B',str(C/'diagnose_native.py'),str(i),str(chunk),'fp32']) for i in range(4) for chunk in [6,7]]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(lambda t:run(*t),tasks))
 save(C/'diagnosis-native-jobs.json',results);print('NATIVE_DONE',results,flush=True)
 sources=load(C/'endpoints.json');log_checks=[]
 for i,m in enumerate(sources):
  rows=[]
  for chunk in [6,7]:
   path=E/'diagnosis/log-fp32'/m['id']/f'{chunk:03d}'/'native-metrics.json'
   if path.exists():rows+=load(path)
  if len(rows)==100:
   native=float(np.mean([r['trainer_loss'] for r in rows]));expected=m['logged_validation_mae'];delta=native/expected-1
   log_checks.append(dict(endpoint=m['id'],native_trainer_loss=native,recorded_Val_Loss=expected,relative_difference=delta,reproduced=abs(delta)<.0001,precision='fp32',clipping=False,structures=100,batch_size=1,batch_nodes=sorted(set(r['batch_nodes'] for r in rows)),batch_edges=sorted(set(r['batch_edges'] for r in rows)),label_dtypes=sorted(set(r['label_dtype'] for r in rows))))
  else:log_checks.append(dict(endpoint=m['id'],reproduced=False,error='native diagnostic incomplete',structures=len(rows),recorded_Val_Loss=m['logged_validation_mae']))
 probe=load(C/'aggregation-api-probe.json') if (C/'aggregation-api-probe.json').exists() else {};save(C/'endpoint-metric-diagnosis.json',dict(original_exact=exact['passed'],log_reproduction=log_checks,native_probe_results=results,aggregation_probe=probe))
 text='结论：四个原始checkpoint与重建端点在同一评估脚本下逐结构、逐指标完全一致；'+('四个日志Val-Loss均复现至相对差<0.01%。' if all(r['reproduced'] for r in log_checks) else '日志Val-Loss未全部复现至相对差<0.01%，未复现部分如实保留为未解释差异。')+'\n\n'
 text+='本诊断全部在一个Slurm作业'+os.environ['SLURM_JOB_ID']+'中执行，原始路径直接作为model_dir，未用重建副本代替，未触及任何中间点。原始checkpoint文件读取前后SHA256核验不变；各chunk的receipt记录直接读取来源。\n\n'
 text+='1a比较400个验证结构的supervised_MAE、physical_MAE及原始前向native_MAE/元素数/dtype等逐值结果；全部字典逐值精确相等，不使用allclose或放宽容差。详见endpoint-original-exact-check.json。\n\n|端点|结构数|原始路径正式H MAE/eV|重建端点正式H MAE/eV|逐值一致|\n|---|---:|---:|---:|---|\n'
 for r in exact['checks']:text+=f'|{r["model"]}|{r["structures"]}|{r["original_MAE"]:.17g}|{r["built_MAE"]:.17g}|{r["passed"]}|\n'
 text+='\n1b使用安装包原生 `_build_eval_loss(LossConfig(loss_type="mae",spinful=True,standardize_gauge=False),symmetrize=False)`，无梯度或参数更新。原生监督loss的简单数值探针验证：按mask的有效复数矩阵元计算绝对误差均值；训练验证不采用推理写盘时的厄米化后处理。原训练日志和train.toml均为fp32，原始磁矩未截断；本诊断按训练输入保留fp32和原始磁矩，和正式评估的fp64/截断磁矩分开保存。正式评估协议没有改变。\n\n'
 text+='四端点训练图路径与正式图经samefile核实为同一原始文件，证据见training-graph-path-check.json。验证子集为每份原dataset_split.json的validate，100个结构，集合及内容已核实一致；bs1、by_structure，沿用完整dataloader设置。训练日志记载padding及原生探针实测尺寸见下表。\n\n'
 if probe.get('mean')==5.75:
  text+='调用原生Trainer._epoch_validate的控制探针：两个batch的有效元素数分别2和1、MAE分别1.5和10，损失追踪器得到5.75，证明日志先计算各batch有效元素MAE，再对batch等权平均；并非将所有batch元素合并加权（后者为13/3）。本实验bs1且四端点验证结构的有效元素数均一致，故这两种聚合在本数据上相同。探针仅运行验证函数，没有训练。\n\n'
 else:text+='验证聚合控制探针尚未完整确认，证据和错误见aggregation-api-probe.json；不将推测写成已确认的训练实现。\n\n'
 text+='|端点|日志Val-Loss/eV|原生fp32重算/eV|相对差|<0.01%|batch padding (nodes,edges)|\n|---|---:|---:|---:|---|---|\n'
 for r in log_checks:text+=f'|{r["endpoint"]}|{r["recorded_Val_Loss"]:.10g}|{r.get("native_trainer_loss",float("nan")):.12g}|{r.get("relative_difference",float("nan")):.8g}|{r["reproduced"]}|{r.get("batch_nodes",[])}, {r.get("batch_edges",[])}|\n'
 text+='\n之前原始前向fp64/截断输入与日志相差0.293%–0.757%，不能归因于checkpoint构建：同脚本对原始checkpoint和重建端点已完全相同。正式H MAE还使用厄米后处理，与未后处理的训练Val-Loss是不同指标。原生fp32复现是否成功逐端点列出；若仍有差异，不以放宽容差冒称已解释，CPU/GPU实现差异等未单独隔离的因素仍不能定量归因。\n\n'
 text+='按用户授权，只以1a为继续条件。协议修正3将在任何中间点评估之前写入并冻结；日志降为参考，正式端点参照是原始checkpoint经同一脚本得到的逐值结果。\n'
 (C/'endpoint-metric-diagnosis.md').write_text(text)
 # User explicitly authorizes revision3 after 1a; archive frozen revision2.
 shutil.copy2(C/'predeclared.md',C/'predeclared-before-revision3.md');shutil.copy2(C/'predeclared-sha256.json',C/'predeclared-before-revision3-sha256.json');shutil.copy2(C/'endpoint-gate.json',C/'endpoint-gate-before-revision3.json')
 p=C/'predeclared.md';p.write_text(p.read_text()+'''
## 协议修正 3

用户授权的本次修正发生在任何中间点评估之前。单一Slurm诊断作业直接读取四个原始checkpoint，以本实验同一评估脚本得到的400个验证结构逐值结果，与重建端点完全一致；证据见endpoint-original-exact-check.json与endpoint-metric-diagnosis.md。

端点复现参照改为同一评估脚本直接作用于原始checkpoint的结果，容差为逐值完全一致，不使用近似容差。全部α点（含端点）统一使用同一评估脚本、bs1/by_structure、完整dataloader设置、fp64、规定磁矩截断，以及厄米后处理后的有效监督复数矩阵元结构平均H MAE。所有中间点仅在本节冻结并核验SHA256后提交。

训练日志Val-Loss降为参考信息；在报告列出它与正式H MAE的差值和1b口径解释。1b按原生训练验证函数、原始磁矩和fp32尝试复现，判定相对差<0.01%；未能复现的端点保留为未解释差异，不阻止已通过1a的插值实验。不以放宽容差消除差异。

本节替代协议修正2中以日志Val-Loss作为放行参照的规定；原科学能垒阈值、states政策、材料和seed范围全部不变。1a不一致必须停止；本次1a已通过。旧版预声明和停止记录永久保留。
''')
 sha=hashlib.sha256(p.read_bytes()).hexdigest();save(C/'predeclared-sha256.json',dict(path=str(p),sha256=sha,revision=3,before_any_intermediate_evaluation=True,recorded_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),diagnosis_job=os.environ['SLURM_JOB_ID']))
 old=load(C/'endpoint-gate-before-revision3.json');old.update(passed=True,revision=3,reference='original checkpoints under identical evaluator, exact per-structure equality',log_comparison_is_reference_only=True,exact_check=str(C/'endpoint-original-exact-check.json'))
 for r in old['checks']:r['passed']=True;r['original_exact']=True
 save(C/'endpoint-gate.json',old);print('REVISION3_FROZEN',sha,flush=True)
 # Safe continuation uses exactly the pre-existing SWA-derived evaluator.
 ev.continue_evaluation()
if __name__=='__main__':main()
