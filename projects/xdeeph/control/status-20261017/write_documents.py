from pathlib import Path
import json,hashlib,csv,subprocess,datetime,re
R=Path('/share/lws/projects/xdeeph'); C=R/'control/status-20261017'
D=R/'results/summaries/dtr-conclusion-20261017';D.mkdir(parents=True,exist_ok=True)
(D/'conclusion.md').write_text('''# DTR 结论收口（2026-10-17）

DTR 作为次要质量指标，不作为物理精度的替代。

本次仅汇总既有结果，没有新计算作业。下列数值保留各来源的定义，原 24 点 se-taylor-v1 的四结构×两方向算术平均、wide20 几何汇总与 360 点 Fourier 高阶指标不混用。

| 证据 | 关键数字与结论 | 来源 |
|---|---|---|
| CrI3 扰动窗口 | 旧小角度 long/short 为 66.39–348.2；5–20° 为 1.649–2.586。Gaussian/Bessel short=0.8428 [0.7706,0.8916]，long=1.076 [0.9861,1.183]；Gaussian 更光滑仅 short 有支持。窗口敏感不能单独归因浮点噪声。 | experiments/cri3-wide-degrees-20261012-v1/results.md |
| 三 seed 平均 | CrI3 long DTR 比值0.7714–0.8779，高于独立噪声预期1/√3≈0.577；残差仍有共享成分或幅度不均，不能量化成“多数共享”的比例。NiBr2 long DTR比0.6919、short 0.6487；平均H的J13比值0.651078，对比各seed J均值0.649624，差+0.001454。平均未明显伤害本轮J，但不是等价性检验。 | experiments/seed-ensemble-20261011-v1/results.md |
| stage 内物理相关 | 44模型/checkpoint；DTR与J13误差 short rho=0.079 [-0.469,0.926]，long=0.111 [-0.556,0.406]，stage调整=0.106 [-0.306,0.366]；没有稳定关联证据。 | experiments/dtr-physics-20261011-v1/results.md |
| hopping 与能量 | 第9阶及以上 hopping典型起伏/验证MAE：CrI3最大0.05522，NiBr2最大0.03849；NiBr2能量第3阶以上/低阶为0.50%–6.07%，不能都说成仅含一二阶。 | experiments/smoothness-hopping-bands-20261014-v1/figure-notes.md |
| 换结构/原子/平面 | 五位置 onsite高阶/MAE=1.298e-05–0.006009；hopping最大组=0.01164–0.05522。因此“约5%量级”成立，5%不是严格上界；新扫描最高5.228%。 | experiments/smoothness-robustness-20261014-v1/figure-notes.md |
| 求导排名 | 52模型、360点，k=0–4均无底噪主导；基函数间/seed内离散比最大为CrI3 short/long 0.72/0.19、NiBr2 short/long 0.38/0.60，均低于预定2倍门槛，不能作可靠基函数排名。 | experiments/smoothness-derivative-ranking-20261014-v1/figure-notes.md |
| 原24点基线 | 24/24完成；long对12/12配对改善MAE，但DTR仅7改善、5变差。最佳MAE：CrI3 short/long 8.049959e-5/4.743669e-5；NiBr2 short/long 5.942060e-5/2.967590e-5。没有普遍单调basis-size规律。 | experiments/basis-size-comparison-20260929/results.md |

这些证据支持继续分别报告预测误差、方向响应质量和J；DTR较小不保证J更准。样本、结构和seed覆盖有限，上述结论不推广为所有材料/物理量的定律。源文件全部保留。
''')
(C/'weighted-double-long-status.md').write_text('''# 加权与两倍长训练状态补遗（2026-10-17）

两项既有训练及其评估均已完成；加权实验 results.md 中“两倍长训练尚未完成或没有最终结果”属于旧汇总时间点的缺失，现用独立已完成实验补齐。

| 实验 | 完成证据 | 已有物理评估 |
|---|---|---|
| onsite-weighted-retrain-20261013-v1 | control/train-completion.json done=true；训练终止661 epoch；control/final-completion.json done=true，11加权点及27基线点 | best J13/DFT=0.773766 [0.746197,0.804575]；整体MAE/原long=0.982391，未达J≥0.9门槛 |
| nibr2-double-long-20261011-v1 | control/summary-completion.json done=true，实际1322 epoch，15 checkpoint | results.md：末周期1246 J13/DFT=0.633887，MAE=2.91645e-5，DTR=0.000261131，末三点斜率0.000110993/epoch；仍停原long附近 |

“两倍长”是独立未加权实验，不应误称加权训练本身跑到了1322 epoch。末周期1246与实际训练结束1322是不同概念，best另有保留。直接复用各自既有评估链产物，不运行推理、本征值重解或新评估。不改两个实验的旧原文件。历史Slurm退出码因sacct数据库不可连接无法补证；科研完成判断依据上述持久完成记录及结果，而非队列中消失。
''')
# One-line, source-linked inventory of every dated experiment.
custom={
'basis-seeds-followup':'seed后续实验的计划目录；完成结果分别见seed一致性、wide和ensemble实验，不单凭计划认定全部完成。',
'batch-dependence':'batch组成会改变预测，已确认共享归一化依赖；非训练更新导致。',
'bs1-test-remeasure':'三个可测bs4模型改bs1推理后test MAE恶化85.318–193.942倍，13个配置不兼容模型跳过。',
'bs4-model-fix-check':'三个模型均有修正方案使误差距训练分组口径小于5%，可单结构使用。',
'cri3-exchange-j':'全部占据带J1/DFT约4.832–6.735；K随模型差异很大，应按能带/结构口径分别报告。',
'cri3-j-error-decomposition':'J1高估主要来自I onsite p/s标量；G160-long主要为I p与Cr d。',
'cri3-nanotube-bands-paper':'四模型、两磁结构的Γ–Z能带及论文DFT数字对照已完成，逐模型误差见主表。',
'ni3d-onsite-shift':'Ni d逐结构/原子平移是J偏小主因，G96-long42替DFT平移使比值0.724→0.968，联合Br p约0.983–0.990。',
'nibr2-depth5-short':'五层短训练没有通过预设J门槛。',
'nibr2-spiral-energy':'long螺旋态比铁磁低约370–430 meV/Ni；3×3数据J1/J3混叠，属于不可信外推。',
'nibr2-spiral-bands-paper':'论文DFT带隙1.291052 eV；B20-short中点对齐MAE=1.781881 meV，单结构short优于long。',
'smoothness-figure':'原子自身onsite高阶远小于验证误差；单路径观察不替代物理精度。',
'magnetic-coverage':'磁构型覆盖及外推诊断已完成，结论与适用范围见来源。',
}
lines=['# xDeepH 当前工作','','## 2026-10-17 当前状态','','当前主线：外部 onsite 标量平移残差校正，见 `experiments/onsite-shift-correction-20261017-v1/`；先pilot核对、按结构隔离选择校正器，再评估held-out J及oracle。','','状态核对时 `squeue -u lws -r` 无RUNNING/PENDING；`sacct` 数据库不可连接，历史作业未据队列空白推定完成。该快照不代表之后并行主线提交的状态。详见 `control/status-20261017/report.md`。','','加权训练与独立两倍长训练均有完成产物，旧文字补遗见 `control/status-20261017/weighted-double-long-status.md`。DTR收口见 `results/summaries/dtr-conclusion-20261017/conclusion.md`。','','### 10-10 至 10-16 实验索引（每项一句话）','']
for e in sorted((R/'experiments').iterdir()):
 if not any('202610'+str(i) in e.name for i in range(10,17)):continue
 docs=[e/n for n in ['results.md','report.md','figure-notes.md','PLAN.md'] if (e/n).is_file()]
 if not docs:continue
 p=docs[0];text=p.read_text(); conclusion=next((v for k,v in custom.items() if e.name.startswith(k+'-')),None)
 if conclusion is None:
  paragraphs=[s.strip().replace('\n',' ') for s in text.split('\n\n') if s.strip() and not s.strip().startswith(('#','|','!','```'))]
  para=paragraphs[0] if paragraphs else '已有文档，结论与限制见来源。'
  # Preserve a complete first sentence, capped at source paragraph if absent.
  conclusion=re.split(r'(?<=[。！？])',para)[0]
  if len(conclusion)>220:conclusion=conclusion[:220]+'（完整定义见来源）。'
 lines.append(f'- `{e.name}`：{conclusion} 来源：`{p.relative_to(R)}`。')
old=(R/'HANDOFF.md').read_text();(C/'HANDOFF-before-20261017.md').write_text(old)
lines += ['','## 历史：2026-10-06（原文保留）','',old]
(R/'HANDOFF.md').write_text('\n'.join(lines))
print('wrote conclusion, weighted supplement, HANDOFF; inventory',sum(s.startswith('- `') for s in lines))
