"""Suggestions only; no unlink, no raw scientific deletion authorization."""
import json,csv
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[1];agg=json.loads((B/'inventory-all-v2.json').read_text());rows=[]
def add(p,reason,status):
 a=agg.get(str(p))
 if a:rows.append(dict(path=str(p),size_GiB=round(a['allocated']/2**30,4),files=a['files'],reason=reason,dependency_status=status,action='仅建议；未删除；用户决定；仍需逐模型检查分析与审计'))
# Non-overlapping subdirectories, all checkpoints copies stay protected until explicit authorization.
for p in (R/'results/summaries/checkpoint-learning-20261010-v1/points').iterdir():
 if p.is_dir():
  add(p/'model','推理时复制的 params/states；是 checkpoint 副本，仍属保护数据','未见当前 point 作业；哈希/再生成来源需核对')
  add(p/'inputs/.jax_jit_cache','每 point 的编译缓存副本','未见直接活动引用；依赖需核对')
add(R/'results/summaries/checkpoint-learning-20261010-v1/tmp','历史运行临时环境；先逐文件确认可再生成','不按 tmp 名称直接清理')
for p in (R/'results/summaries/basis-seeds-followup-20261010-v1/NiBr2/models').glob('*/runtime-model'):
 add(p,'每 epoch 推理参数副本；受 checkpoint 保护','运行/排队 wide 会读取；当前不得清理')
add(R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/jobs','旧 wide 大量原始 HDF5；先导出精简版并逐模型保留完整审计结构','旧结果为后续比较输入；未逐模型确认，不认定可删')
add(R/'experiments/bs1-test-remeasure-20261010/jobs','已完成重测原始 HDF5；要核验每个任务 MAE 和 actual-batches 回执','任务/协议含 fp32 与非 bs1；不能套 fp64 DTR 简化流程')
with (B/'cleanup-candidates.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary={}
for r in rows:
 key='checkpoint point模型副本' if '/checkpoint-learning' in r['path'] and r['path'].endswith('/model') else 'checkpoint point缓存副本' if r['path'].endswith('.jax_jit_cache') else 'basis runtime-model副本' if r['path'].endswith('/runtime-model') else r['path'];summary[key]=summary.get(key,0)+r['size_GiB']
(B/'cleanup-candidates-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(summary)
