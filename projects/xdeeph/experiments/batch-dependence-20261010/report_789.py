from pathlib import Path
import json,csv,h5py
O=Path(__file__).resolve().parent
from norm_supercell_scaling import measure
T7=json.loads((O/'T7-complete.json').read_text());T8=json.loads((O/'T8-complete-sym.json').read_text());T9=json.loads((O/'T9-complete-sym.json').read_text());protection=json.loads((O/'T789-protected-verification.json').read_text());assert not protection['changed'] and not protection['missing']
norms=measure('2x1x1')+measure('2x2x1')
with (O/'T8-layer-scaling.json').open('x') as f:json.dump(norms,f,indent=2)
for task in ['T7','T8','T9']:
 for h in (O/task).rglob('hamiltonian_pred.h5'):
  with h5py.File(h) as f:assert str(f['entries'].dtype)=='complex128',h
maxima=T7['max_relative_errors'];realmax={mode:max(r['max_real_edge_pointwise_relative_error'] for r in T7['rows'] if r['formula']==mode) for mode in 'abcd'};base=T8['rows'][0];supercells=T8['rows'][1:];t9=T9['baseline'];scales=[r for r in norms if r['layer']==0]
rows=[{'test':'T7','result':'; '.join(f'{k}: {maxima[k]:.6e}' for k in 'abcd')+'; only b <1e-10','status':'complete'}, {'test':'T8','result':'; '.join(f"{r['cell']} rel_delta={r['relative_prediction_difference']:.6e}, MAE={r['DFT_MAE']:.6e}, H_scalar={r['best_H_scalar']:.9f}" for r in supercells),'status':'complete'}, {'test':'T9','result':f"baseline remote_RMS={t9['remote_response_rms']:.6e}, DTR={t9['DTR']:.6e}; Linen callback=0, fixed-statistic intervention skipped",'status':'baseline complete / fixed skipped'}]
with (O/'T7-T9-summary.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
conclusion='TRLayerNorm 按整个 batch 的边求和，模型的预测因此依赖体系大小且不满足超胞复制不变性；T9 因 Linen 无法拦截 NNX 层，固定统计量的因果检验未完成。'
report=f'''T7–T9（2026-10-10）新增实验结果。正式模型 A：CrI3 G160-long，best epoch 338；推理 fp64，T8/T9 bs=1；分析在 CPU 上进行。未训练、未修改旧结果、HANDOFF 或原 checkpoint，未解密或反编译任何源码。

| 检验 | 结果 | 判断 |
|---|---|---|
| T7 归一化公式 | a 最大相对误差 {maxima['a']:.6e}；b {maxima['b']:.6e}；c {maxima['c']:.6e}；d {maxima['d']:.6e} | 只有 b < 1e-10；已检验 bs=1/2/4/8 × 3 层 |
| T8 超胞 | 原胞 MAE {base['DFT_MAE']:.6e}；2×1×1 相对差 {supercells[0]['relative_prediction_difference']:.6e}、MAE {supercells[0]['DFT_MAE']:.6e}；2×2×1 相对差 {supercells[1]['relative_prediction_difference']:.6e}、MAE {supercells[1]['DFT_MAE']:.6e} | 第一层 TR 输出缩放 {scales[0]['norm_output_best_scalar']:.9f}/{scales[1]['norm_output_best_scalar']:.9f}，接近 1/√2、1/2；完整 H 不遵循统一缩放 |
| T9 非局域响应 | 分母相对中心最大变化 {t9['max_relative_denominator_change']:.6e}；远端响应 RMS {t9['remote_response_rms']:.6e}；DTR {t9['DTR']:.6e} | nn.intercept_methods 实际回调 0 次，Linen 阳性对照正常；固定统计量前后差异未测，按要求跳过 |

T7 的精确公式按时间反演 E/O 分组。对组 p 的 K_p 个 irrep 块，q(e,p) = (1/K_p) Σ_(mul,l in p) Σ_channel Σ_component |X(e,channel,component)|²/(2l+1)，Y_p = X_p / √(Σ_e q(e,p))。这里 K_p=6，边求和包括进入该层的填充行，分母不除以边数。候选 a 使用标准逐边通道 RMS：X(e,:)/sqrt(mean_channel X(e,:)²)；b/c/d 保留层的 E/O 与 irrep 权重，依次使用全 batch 边求和、求和后除以固定 edge_budget=8192、按结构分组求和（填充单独分组）。这些捕获的幅度无需 epsilon 即能重现至 1e-10 以下，未检验零输入行为。

最大相对误差定义为 max |Y_candidate−Y_actual|/|Y_actual|，在非零项上计算，零项需与实际一致；包含真实和填充行。仅真实边对应 a/b/c/d 的最大误差分别为 {realmax['a']:.6e}、{realmax['b']:.6e}、{realmax['c']:.6e}、{realmax['d']:.6e}。完整逐层、逐 batch 数据见 T7.csv；捕获的未对称化分量与正式 _predict 输出可不同，因此使用同一厄米对称化后交叉核对，最终物理 Hamiltonian 的相对差均 <1e-10。

T8 复制原子位置、磁矩和晶格，以新周期几何枚举邻居，再按原胞 DFT 非零块支持筛选，重新生成 edge_index/edge_key/edge_attr。每条原胞边恰好映射 2/4 次；位移误差最大 4.44e-15；标签、shape_mask、mask 均按对应边映射。2×1×1/2×2×1 分别有 64/128 原子、2032/4064 边。MAE 使用所有有效有向 spinful 条目，与 T1 口径一致，单位为原标签 H 单位，不生成新 DFT。

原始 model 捕获绕过了 _predict 的最终厄米对称化，故全部最终评价在 CPU 上先施加 (H_ij(R)+H_ji(-R)^†)/2；派生文件命名为 hamiltonian_symmetrized.h5，原始捕获仍保留。T8-complete.json/T8.csv/T8-edges.csv/T9-complete.json 是未对称化的诊断，正式本次结论只使用带 -sym 的文件。

逐边相对差为 ||H_super,e−H_primitive,map(e)||_F / ||H_primitive,map(e)||_F，见 T8-edges-sym.csv；汇总相对差为拼接有效条目的相对 L2 差。完整 Hamiltonian 的最佳统一缩放分别为 {supercells[0]['best_H_scalar']:.9f}/{supercells[1]['best_H_scalar']:.9f}，与 1/√2、1/2 明显不同；强行按预期缩放的相对误差分别为 {supercells[0]['prediction_relative_error_to_expected_scaling']:.6e}/{supercells[1]['prediction_relative_error_to_expected_scaling']:.6e}。第一层 TR 输入的真实 hopping 边相对差为 {scales[0]['input_relative_difference']:.6e}/{scales[1]['input_relative_difference']:.6e}；第一层缩放拟合的相对残差为 {scales[0]['norm_output_scalar_fit_relative_residual']:.6e}/{scales[1]['norm_output_scalar_fit_relative_residual']:.6e}。后续层存在变化的输入、非线性与残差支路，不能把整个 H 视为单一缩放。超胞最终预测与 T1 中对应 2/4 个原胞放入同一 batch 的预测分别仅差 6.94e-16/9.52e-16（T8-vs-duplicate-batch.json），说明体系复制与 batch 复制在此实验中产生同样的全局归一化效应。

T9 复用 20_7 的正式 tangent_1 路径六个既有扰动点和 zero-a 中心点；步骤和输入来源见 T9-path.json，统计量随转动的逐点记录见 T9-statistics.csv。远端边定义为 canonical 边中两个端点都不等于被转动原子 0，共 {t9['remote_canonical_edges']} 条（此定义不保证超出多层消息传递作用范围）。响应 RMS = sqrt(mean_s ||H_remote(s)−H_remote(0)||²_F)。DTR 使用 full-canonical 有效条目，以中心为固定截距拟合 s/s²/s³，遵循 se-taylor-v1。nn.intercept_methods 在实际 7 次 NNX 前向中没有触发，故未声称得到固定前后对照或因果贡献；未改用未经请求的源码修改。

保护校验：{protection['checked_protected_files']} 个既有受保护文件的 SHA-256 一致，无缺失；编译缓存不作为科研结果校验。新增 Slurm 推理任务为 17543–17546，未修改其他任务。

结论：{conclusion}
'''
with (O/'results-T7-T9.md').open('x') as f:f.write(report)
with (O/'T789-summary.json').open('x') as f:json.dump({'T7':T7,'T8':T8,'T8_norm_scaling':norms,'T9':T9,'protection':protection,'conclusion':conclusion},f,indent=2,ensure_ascii=False)
print(report)
