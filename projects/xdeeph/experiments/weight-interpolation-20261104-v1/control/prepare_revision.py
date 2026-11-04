import json,hashlib,shutil,datetime
from pathlib import Path
C=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text())
ms=load(C/'endpoints.json');diff=load(C/'seed-training-config-diff.json')
allowed={'.system.random_seed':'seed','.system._random_stream':'seed-derived random stream','.process.train.checkpoint.latest':'checkpoint saving','.process.train.checkpoint.latest_interval':'checkpoint saving','.data._log_path':'log path','.data._model_dir':'output path','.data._outputs_dir':'output path','.data.outputs_dir':'output path'}
# Compare split content, not just the names of the run-local split files.
splits=[load(Path(m['split'])) for m in ms]
assert all(s==splits[0] for s in splits),'Dataset split content mismatch'
allowed.update({'.data._dataset_split_json':'same split content at run-local output path','.data.split.dataset_split_json':'same split content, recorded run-local location'})
checks=[dict(d,allowed=d['path'] in allowed,reason=allowed.get(d['path'])) for d in diff]
assert all(d['allowed'] for d in checks),'Non-whitelisted train config difference'
for pair in [ms[:2],ms[2:]]:
 assert pair[0]['kind']==pair[1]['kind']
 for m in pair:
  for typ in ['params','states']:assert (Path(m['source_model'])/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}"/'default').is_dir()
# Verify selected best epochs against every logged validation epoch.
import re
for m in ms[2:]:
 hist={int(ep):float(v) for ep,v in re.findall(r'\[train\] Epoch\s+(\d+).*?Val-Loss\s+([\d.eE+-]+)',Path(m['training_log']).read_text())}
 assert hist[m['epoch']]==min(hist.values()),('Selected best is not logged best',m['id'],m['epoch'])
(C/'config-whitelist-check.json').write_text(json.dumps(dict(passed=True,differences=checks,split_contents_identical=True,checkpoint_kinds=['latest/latest','best/best'],epochs=[[712,1246],[661,658]],best_epochs_verified_against_log=True),indent=2)+'\n')
shutil.copy2(C/'predeclared.md',C/'predeclared-before-revision2.md');shutil.copy2(C/'predeclared-sha256.json',C/'predeclared-before-revision2-sha256.json')
p=C/'predeclared.md';s=p.read_text();s+='''
## 协议修正 2

本节依据用户2026-11-04最新授权，在评估开始前修订并重新冻结；此前版本及SHA256保留为 predeclared-before-revision2.*。本节覆盖前节“不得豁免checkpoint保存配置”的旧停止规则，科学能垒判据不变。

允许差异白名单：seed及其派生随机流、checkpoint保存相关字段（latest、latest_interval等）、日志与输出路径。白名单以外的任何训练配置差异立即停止。run-local split路径只在实际split内容完全相同时视为位置差异；split内容不得不同。检查证据见config-whitelist-check.json，未改写任何原始train.toml。

两端必须同类checkpoint：路径A均为latest周期点epoch712/1246；路径B均为best，seed42 epoch661、seed43 epoch658。逐一确认params和states目录存在，并核实所选best是训练日志全程最低Val-Loss对应epoch；任何缺失立即停止。

补充整体和逐顶层模块的norm_A、norm_B及cosine_similarity=<θ_A,θ_B>/(norm_A*norm_B)。所有参数实数；使用float64累加，不对齐、置零或改变参数树。

端点复现分清两种指标：训练日志为前向原始（未厄米后处理）验证MAE，SWA主指标为厄米后处理后有效监督复数矩阵元的结构平均H MAE。端点推理同时观察原始model(batch)输出并按实际batch的label/mask计算native验证MAE，前向不做参数更新；与已记录Val-Loss逐端点比较，容许fp32训练到fp64推理的数值误差为rtol=0.001、atol=1e-9 eV（在任何新推理前声明）。已有同口径后处理验证MAE（SWA epoch1246=2.8064154358110557e-5 eV）另用同一容差交叉检查。不以新测原模型值替代已有记录，不用后处理改善量放宽门槛。若原始前向指标不能匹配则停止全部中间点评估并报告。

两路径均bs1、by_structure；推理配置复制各自train.toml的完整data.dataloader设置，不改变归一化。复用SWA infer指标与带能量求解；在端点门槛阶段仅提交4端点的完整验证集（两个50结构chunk），通过后才提交其它chunk、中间点与冻结J评估。冻结J只复用既有DFT参考及SWA冻结场求解/收敛检查，不运行DFT计算；不评估任务范围外的转矩/tangent响应。J1、J2、J3及J13的模型/DFT四结构均值之比均单独报告；J13用于主曲线，J1/J2/J3为辅助曲线。
'''
p.write_text(s);sha=hashlib.sha256(p.read_bytes()).hexdigest();(C/'predeclared-sha256.json').write_text(json.dumps(dict(path=str(p),sha256=sha,revision=2,before_inference=True,recorded_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()),indent=2)+'\n');print('FROZEN',sha)
