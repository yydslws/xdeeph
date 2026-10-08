#!/usr/bin/env python3
"""Write reviewable documents and retained-artifact verification after analysis."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from evaluation.fp64_noise_validation import ROOT,EXP,SUMMARY
from evaluation.smoothness import noise_source as ns

def report():
 plan=ns.read(EXP/'manifest.json');models=ns.csv_read(SUMMARY/'models.csv');sp=ns.csv_read(SUMMARY/'spectral-comparison.csv');bc=ns.csv_read(SUMMARY/'batch-comparison.csv')
 raw=[];runtime=[]
 for m in plan['models']:
  for job in m['jobs']:
   d=Path(job['directory']);rows=ns.read(d/'raw-predictions.json');r=ns.read(d/'runtime.json')
   if job['x64']:assert r['jax_enable_x64'] is True
   for x in rows:
    assert ns.file_hash(x['path'])==x['sha256'];assert x['dtype']==('complex128' if job['x64'] else 'complex64')
    raw.append(dict(x,material=m['material'],run_id=m['run_id'],setting=job['name'],checkpoint_epoch=m['checkpoint']['checkpoint_epoch'],checkpoint_sha256=m['checkpoint']['checkpoint_sha256']))
   runtime.append(dict(r,material=m['material'],run_id=m['run_id'],setting=job['name']))
 assert len(raw)==679
 ns.save(SUMMARY/'raw-retention-inventory.json',raw);ns.save(SUMMARY/'runtime-verification.json',runtime)
 inputs=dict(plan['source_sha256'])
 for m in plan['models']:
  for j in m['jobs']:
   assert ns.file_hash(j['config'])==j['sha256'];assert ns.file_hash(j['profile']['graph_path'])==j['profile']['sha256']
   inputs[j['config']]=j['sha256'];inputs[j['profile']['graph_path']]=j['profile']['sha256']
 for f in [EXP/'manifest.json',ROOT/'code/evaluation/fp64_noise_validation.py',ROOT/'code/evaluation/fp64_noise_validation_analysis.py',Path(__file__)]:inputs[str(f)]=ns.file_hash(f)
 ns.save(SUMMARY/'provenance.json',{'protocol_id':plan['protocol_id'],'input_and_source_sha256':inputs,'seed':20261008,'monte_carlo_repeats':10000,'runtime_records':15,'raw_prediction_count':679,'unknown_fields':'No missing historical fields inferred; inherited checkpoint provenance preserved in manifest.json; actual sampler batch member order uninstrumented/unknown.'})
 names={('CrI3','capacity-scan-gaussian-n160-long'):'CrI3 G160',('CrI3','capacity-scan-bessel-n12-long'):'CrI3 B12',('NiBr2','capacity-scan-gaussian-n96-long'):'NiBr2 G96',('NiBr2','retrain-20261002-basis-gaussian-default128-long'):'NiBr2 G128',('NiBr2','capacity-scan-gaussian-n160-long'):'NiBr2 G160'}
 lines=['# fp64 后续验证结果','', '| 模型 | fp32近似 / N0实测σ中位比值 | fp64 σ范围 | fp64 R/R_noise中位数 | fp64 >3点数 | 两结构 batch2/batch1 MAE倍数 |','|---|---:|---:|---:|---:|---:|']
 for m in models:
  key=m['material'],m['run_id'];med=float(m['R_over_R_noise_fp64_median']) if m['R_over_R_noise_fp64_median'] else None
  lines.append(f'| {names[key]} | {float(m["fp32_proxy_median"]):.4g} / {float(m["fp32_N0_median"]):.4g} | {float(m["sigma_fp64_min"]):.3e}–{float(m["sigma_fp64_max"]):.3e} | {med:.4g} | {m["fp64_gt3"]}/8 | {float(m["batch_MAE_ratio_min"]):.4g}–{float(m["batch_MAE_ratio_max"]):.4g} |' if med is not None else f'| {names[key]} | — | — | σ=0，未定义 | — | — |')
 lines+=['','## 全圈对照证据','','单次fp64曲线与S2 fp32两次平均P对照，四分区均保留；高阶比较固定使用20–35阶，不含Nyquist，不用于挑选正式K。','', '| 模型/结构 | 分区 | 高阶P64/P32 | log10 P64每阶斜率（20–35） | fp32首次 P<3N 阶数 | fp64首次 P<3N参考 阶数 |','|---|---|---:|---:|---:|---:|']
 lines.insert(11,'一句话结论：40/40个fp64方向点超出本批重复噪声基线，三个全圈对象的hopping/near-target高阶平台均未消失而onsite衰减延伸到更高阶，五模型的batch_size=2真实validation MAE为batch_size=1的82–139倍且无ID覆盖或简单输出交换证据；物理正确性及内部batch机制尚未验证。\n')
 for r in sp:
  lines.append(f'| {names[r["material"],r["run_id"]]} / {r["structure_id"]} | {r["partition"]} | {float(r["high_fp64_over_fp32"]):.4g} | {float(r["fp64_log10_power_slope_20_35"]):.4g} | {r["fp32_first_order_below_3noise"] or "未到达"} | {r["fp64_first_order_below_3conditional_noise"] or "未到达"} |')
 lines+=['','![四分区全圈对照](../../results/summaries/fp64-noise-validation/fp32-fp64-spectra-overview.png)','','## 批处理与暂停记录','','33个尚未运行的S3b推理作业及1个汇总作业已挂起，已运行的16403未取消；文件完整保留。A1两份results.md追加了N2/N4重复性与准确性区别、N3噪声量级及fp32确定性误差说明，原表保持不变。','','五模型的训练train.toml与原训练日志都记录by_structure/batch_size=1，日志明确给出val单结构节点/边数。N6各设置十个物理重复均有十个不同的实际structure_id，输出按该ID各写一份，输入/输出数一致，未发现ID覆盖或缺失；physical source_id重复不是路由ID重复。不同真实validation结构的批处理MAE详表及单纯交换预测的诊断见batch-comparison.csv；未追踪加密内核，内部batch组装/运算机制未定位。','','## 方法、证据强度与限制','','40个唯一方向点、5个完整模型、3条73点曲线、200中心重复、240扰动预测和20个batch预测（共679份HDF5）全部保留，hash、checkpoint绑定、实际x64及complex128输出见acceptance.json、provenance.json和runtime-verification.json；原始HDF5hash已逐文件复核。','','R_noise=σ√[tr(P)+1ᵀP1]，σ由同一fp64批的十中心逐元素ddof=1方差计算；使用第一中心预测、原正式六步排序、NiBr2弦长、原taylor_residual与SVD投影。Monte Carlo使用seed=20261008和10000次特征值/卡方采样，RMS、MC均值与分位数分列。历史fp32近似和N0实测校准仅为并列参照，不将其R除以fp64噪声。','','fp64全圈仅一次推理；图上的fp64噪声线是十中心σ在独立同方差复高斯假设下的参考，不能当作全圈实测噪声谱或真实噪声置信区间。输入本身保留原有限精度序列化，且有限步长三次拟合存在截断残差；超出重复噪声基线仍不证明物理高阶响应正确。每模型仅四结构，batch对照仅两结构，不外推普适规律。','','MAE通过既有函数把图标签四个自旋块转为普通矩阵顺序，应用有效mask并平均所有边有效复数元素的绝对模长，另列实/虚分量平均绝对误差；分析MAE不自动等同供应商训练loss的内部归一化。','','新协议与所有旧正式结果、checkpoint、split和HANDOFF隔离；只完成本次授权范围，未启动其他研究任务。']
 lines=[line.replace('../../results/summaries/fp64-noise-validation/fp32-fp64-spectra-overview.png',str(SUMMARY/'fp32-fp64-spectra-overview.png')) for line in lines]
 lines+=['','补充验算：20个结构的fp64 σ通过45个原始重复对的独立恒等式复核，最大相对差2.22×10⁻¹⁶；40个Monte Carlo二阶矩与解析预测最大相对偏差6.79×10⁻⁶；29项针对性测试通过。N6的200份HDF5还逐份核对了输出ID和atom_pairs/输入edge_key。','','谱图目视及逐阶数据表明：CrI3 G160、NiBr2 G96/G160的onsite从fp32约|k|=8后的噪声限制延伸到fp64约|k|=11–17，但随后仍有约10⁻¹⁵/阶的低平台，远高于中心重复噪声的条件参考；单次曲线不能确定该低平台来自有限精度输入、确定性推理误差还是其他原因。hopping高阶P64/P32=0.840–0.985，near-target=0.922–0.965，故这两分区的平台并未被fp64消除。']
 for dest in [EXP/'results.md',SUMMARY/'results.md']:dest.write_text('\n'.join(lines)+'\n')
 # One overview covers all three model/structure pairs and all four partitions.
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 spectra=ns.csv_read(SUMMARY/'spectra.csv');targets=list(dict.fromkeys((r['material'],r['run_id'],r['structure_id']) for r in spectra))
 fig,axes=plt.subplots(3,4,figsize=(18,11))
 for i,key in enumerate(targets):
  for j,part in enumerate(('full','onsite','hopping','near-target')):
   rr=sorted([r for r in spectra if (r['material'],r['run_id'],r['structure_id'])==key and r['partition']==part],key=lambda r:int(r['abs_k']));ax=axes[i,j]
   for field,label,color,style in [('P_fp32_S2_ab','fp32 P','tab:blue','-'),('P_fp64','fp64 P','tab:orange','-'),('N_fp32_mean_three_pairs','fp32 repeat N','tab:blue',':'),('N_fp64_independent_white_from_zero_sigma','fp64 zero reference','tab:orange',':')]:
    ax.semilogy(range(1,37),[float(r[field]) for r in rr[1:]],label=label,color=color,linestyle=style)
   ax.set_title(f'{names[key[:2]]} / {key[2]} / {part}');ax.set_xlabel('|k|');ax.set_ylabel('P(|k|)');ax.grid(alpha=.25);ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(SUMMARY/'fp32-fp64-spectra-overview.png',dpi=180);fig.savefig(SUMMARY/'fp32-fp64-spectra-overview.svg');plt.close(fig)
 ns.save(SUMMARY/'independent-retention-verification.json',{'status':'passed','raw_hashes_verified':len(raw),'runtime_x64_verified_models':5,'actual_complex128_predictions':659,'float32_batch_predictions':20,'source_and_input_hashes_verified':len(inputs),'finished':ns.stamp()})
if __name__=='__main__':report()
