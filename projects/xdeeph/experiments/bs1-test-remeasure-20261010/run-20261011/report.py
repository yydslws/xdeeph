"""Write the final Chinese report after analysis and protection verification."""
from pathlib import Path
import json,csv
OUT=Path(__file__).resolve().parent
m=json.loads((OUT/'manifest.json').read_text());cal=json.loads((OUT/'calibration.json').read_text());assert cal['passed']
rows=list(csv.DictReader((OUT/'summary.csv').open()));targets=[r for r in rows if int(r['train_bs'])!=1];done=[r for r in targets if r['status']=='done'];failed=[r for r in targets if r['status']!='done']
assert len(targets)==16
ratios=[float(r['bs1_over_train_bs']) for r in done]
if len(done)==3 and (OUT/'user-scope-update.json').exists():
 conclusion=f'这 3 个能直接测的 bs=4 训练模型，改用 bs=1 推理后 test MAE 是 bs=4 推理的 {min(ratios):.3f}–{max(ratios):.3f} 倍；13 个历史模型因配置不兼容，按用户要求跳过。'
elif len(done)==16:
 conclusion=f'推理 bs 确实影响结果：这 16 个模型改用 bs=1 后，test MAE 是训练 bs 推理的 {min(ratios):.3f}–{max(ratios):.3f} 倍；逐模型结果如下。'
else:conclusion=f'测得有效结果的 {len(done)} 个目标模型，bs=1 的 test MAE 是训练 bs 的 {min(ratios):.3f}–{max(ratios):.3f} 倍；其余 {len(failed)} 个历史模型因新版推理架构与 checkpoint 不兼容而实际运行失败，不能判断它们的 bs 效应。'
text=conclusion+'\n\n主表采用 pooled（所有有效复数 Hamiltonian 元素误差模长的均值），原始单位，不作单位换算。\n\n'
fields=[('model','模型'),('material','材料'),('train_bs','训练 bs'),('test_structures','test 结构数'),('deepx_test_mae','日志 test MAE'),('train_bs_inference_mae','训练 bs 推理 MAE'),('bs1_inference_mae','bs=1 推理 MAE'),('bs1_over_train_bs','bs=1 / 训练 bs'),('bs1_over_deepx','bs=1 / 日志')]
text+='| '+' | '.join(label for _,label in fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'
for r in rows:
 vals=[]
 for k,_ in fields:
  v=r[k]
  if v and k not in ['model','material','train_bs','test_structures']:v=f'{float(v):.8g}'
  vals.append(v or ('推理失败' if r['status'].startswith('failed') else '未完成'))
 text+='| '+' | '.join(vals)+' |\n'
text+='\n逐结构均值（先算每个结构的 MAE 再作算术平均）也保留在 summary.csv 中，完整逐结构结果为 per-structure.csv。两个材料内所有 test 结构的有效元素数相同，因此 pooled 和逐结构均值相同（仅浮点汇总末位差异）；本次校验不能从数值上区分两种汇总，后续以 pooled 为主。\n\n校验：\n\n| 模型 | 实测 pooled | 逐结构均值 | 日志 test MAE | 相对差异 |\n| --- | --- | --- | --- | --- |\n'
for c in cal['models']:
 text+=f"| {c['model']} | {c['pooled']:.10e} | {c['structure_mean']:.10e} | {c['log_test_mae']:.10e} | {c['pooled_relative_error']*100:.6f}% |\n"
text+='\n方法与核对：\n\n'
text+='- models.json 的非 bs=1 条目实际为 16 个，另加 2 个 bs=1 训练的校验 backbone。注册表与所有 checkpoint 的 train.toml 的 bs 一致。3 个正式非 bs=1 模型及两个校验有 control/runs JSON，bs 一致；13 个历史模型缺对应 control/runs JSON，无法完成三方核对，明确记在 inventory.json，未拿其他同名正式模型冒充。训练 bs 以各自 train.toml 为准。\n'
text+='- 每个模型使用 checkpoint 目录下 dataset_split.json 的原始 test 列表。CrI3 为 196 个，NiBr2 为 100 个；所有 ID 在各自训练图中找到。所有 best epoch 与 checkpoint_binding 和日志测试 epoch 一致。\n'
text+='- 图复用原实验由 merge_graph 生成的 test 图；本次逐项比对源图的标签、掩码、边键、原子和磁矩数组，全部相同（input-audit.json），配置使用现有 config_text；使用 deeph-xlafix、fp32、by_structure、独立 JAX cache 和参考实验 XLA_FLAGS。历史配置在本次私有副本内把 gaussian_basis_rmax 映射为 basis_rmax，使用 Gaussian 默认 basis_num=0（128）；缺 vr_focus_size 的 NiBr2 配置补兼容值 256。源 checkpoint 不改，副本参数逐文件 hash 相同，完整映射见 inventory.json。\n'
text+='- by_structure 默认打乱顺序，复用 batch-dependence 的 get_indices 入口固定 test 顺序，每 N 个结构一批。实际 _predict 入口使用 global_batch 的非负结构 ID 排除 padding，同时核对每批索引、节点数、真实结构数、输入精度；失败检查直接拒绝作业。最后不足一批按实际数量运行并记录。\n'
text+='- MAE 复用 decode_graph_labels、read_hdf5_blocks，只算 shape_mask 与 mask 都有效的复数元素。HDF5 为 complex64；target_symmetrize=true，和参考实验一致。全部原始 Hamiltonian 输出保留。原始未写盘前预测的诊断值未作为本次 MAE。\n'
text+='\n失败和跳过：\n\n'
if (OUT/'user-scope-update.json').exists():text+='用户后续明确要求不做历史兼容，只测能直接运行的模型。已停止兼容准备，没有提交兼容重跑作业；新目录内尚未完成的私有副本保留，不删除。\n\n'
a=json.loads((OUT/'attempt-failures.json').read_text())
for x in a:text+=f"- 作业 {x['job_id']}：{x['reason']}。该尝试未用于 MAE。\n"
for r in failed:text+=f"- {r['material']}/{r['model']}：{r['status']}。\n"
if failed:text+='- 所有历史模型的两种 bs 均实际尝试。配置字段补齐后，恢复检查发现旧磁性模块参数树与新版 nn_joint_blocks 不一致（例如 7811083 对 7811305）。仅改配置不能恢复原模型，未绕过检查、未改参数。详见 historical-architecture-audit.json 和各作业 inference.log；这些失败没有任何 MAE，也没有混入正式结果。\n'
if not failed:text+='- 最终 16/16 个目标模型均完成，没有最终失败或跳过的模型。\n'
verification=json.loads((OUT/'sha256-verification.json').read_text());assert verification['all_unchanged']
text+=f"\n数据保护：开始前与结束后对 {verification['checked_files']} 个源 checkpoint 文件（含 params/states）、train.toml、dataset_split.json、deepx.log 作 SHA256，全部一致。明细为 sha256-before.json、sha256-after.json、sha256-verification.json。未提交训练、未修改 HANDOFF、未删除文件。\n"
text+='\n历史失败作业的实际提交 ID、错误、0 次前向调用和 0 个 Hamiltonian 输出详见 failed-inference-jobs.json。需与历史磁性模块匹配的推理实现才能补齐，当前 deeph-xlafix 不能直接加载这 13 个 checkpoint。\n'
text+='\n本次所有新文件保存于 run-20261011 子目录；已有父目录文件不改。开始前与结束后 SHA256 还覆盖 HANDOFF、AGENTS 和模型注册表。\n'
(OUT/'results.md').write_text(text)
print(conclusion)
