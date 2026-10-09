import json,csv,sys
from pathlib import Path
import numpy as np
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');sys.path.insert(0,str(C));import analyze_energy as x
p=x.plan();out=Path(p['root']);dest=out/'validation-summary';dest.mkdir();rows=[];bands=[];masks=[];summaries=[]
for m in p['models']:
 s=x.a.read(out/'validation'/m['run_id']/'summary.json');rows+=s['results'];bands+=x.a.rows(out/'validation'/m['run_id']/'per-band-near-fermi.csv');masks+=[dict(label=m['label'],**r) for r in s['mask_audit']]
 for sample in ['Gamma','grid4x4']:
  v=[r for r in s['results'] if r['sampling']==sample];n=sum(r['near_fermi_selected_band_k_count'] for r in v)
  summaries.append({'label':m['label'],'sampling':sample,'validation_mae':float(m['formal_row']['validation_mae']),'delta_E_mean':float(np.mean([r['delta_E'] for r in v])),'delta_E_min':min(r['delta_E'] for r in v),'delta_E_max':max(r['delta_E'] for r in v),'delta_gap_min':min(r['delta_gap'] for r in v),'delta_gap_max':max(r['delta_gap'] for r in v),'near_max':max(r['near_fermi_max_abs_deviation'] for r in v),'near_RMS':float(np.sqrt(sum(r['near_fermi_RMS_deviation']**2*r['near_fermi_selected_band_k_count'] for r in v)/n))})
assert len(rows)==96 and len(masks)==48 and all(r['excluded_prediction_zero_count']==20736 and r['excluded_dft_max_abs']==0 for r in masks)
x.write(dest/'energy-vs-dft.csv',rows);x.write(dest/'per-band-near-fermi.csv',bands);x.write(dest/'loss-mask-audit.csv',masks);x.write(dest/'model-summary.csv',summaries)
lines=['# NiBr2 CPU 能量验证：12 模型 × 4 个正式 validation 结构','','单位：**原始单位（推断为 eV）**。新预测为 N3 fp64、batch_size=1、float64 磁矩，所有推理和谱计算均为 CPU。使用 181、256、265、294，均核对属于每个模型原 split 的 validation。预测与 DFT 标签共用原始 overlap S，固定占据最低 288 条 spinor 能带；4×4 网格等权平均，不乘额外自旋简并因子。E 是占据态能带之和，不是 DFT 总能量。','','全部 Δ 为预测−DFT。未提供独立 DFT 费米能，使用 DFT 标签 288 能隙中点作为 EF 参考，并按 DFT 本征值选择 EF±3 窗口；按相同排序能带编号对比，不平移预测谱。每条能带的最大绝对偏差和 RMS 见 [per-band-near-fermi.csv](per-band-near-fermi.csv)，完整谱保存在逐模型 eigenvalues.npz。','','| 模型 | 采样 | validation MAE | ΔE 均值 | ΔE 范围 | Δgap 范围 | EF 窗口最大偏差 | EF 窗口 RMS |','|---|---|---:|---:|---|---|---:|---:|']
for r in summaries:lines.append(f"| {r['label']} | {r['sampling']} | {r['validation_mae']:.7g} | {r['delta_E_mean']:.7g} | {r['delta_E_min']:.7g}–{r['delta_E_max']:.7g} | {r['delta_gap_min']:.7g}–{r['delta_gap_max']:.7g} | {r['near_max']:.7g} | {r['near_RMS']:.7g} |")
lines+=['','RMS 对 4 个结构窗口内所有 band×k 点等权，最大偏差取全部点的最大值。逐结构 DFT、预测与差值见 [energy-vs-dft.csv](energy-vs-dft.csv)。','','每个结构 shape_mask 包含 1,314,792 个真实矩阵元，其中 1,294,056 个计入 loss/MAE，20,736 个被 loss mask 排除。全部 48 个原生 hamiltonian_pred.h5 输出在排除位置均为零，DFT 标签对应位置也均为零。谱计算按真实轨道数裁去 padding，保留完整 H 中的所有真实矩阵元；不乘 loss mask，不用 DFT 填补预测。详见 [loss-mask-audit.csv](loss-mask-audit.csv)。','','long 六个模型的近 EF 谱 RMS 均低于对应 short，但占据態能量误差没有逐模型一致改善。正式 validation MAE 覆盖保存的全 validation 集；这里的谱诊断只覆盖 4 个正式采样结构。']
(dest/'results.md').write_text('\n'.join(lines)+'\n');print('validation report',dest,'band rows',len(bands))
