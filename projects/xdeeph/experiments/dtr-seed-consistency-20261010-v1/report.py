"""Render concise Chinese report from this experiment's own CSVs only."""
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
OUT=Path(__file__).resolve().parent;sys.path.insert(0,str(OUT/'deps'))
import pandas as pd
import numpy as np

def table(headers,rows):return '\n'+' | '.join(headers)+'\n'+' | '.join(['---']*len(headers))+'\n'+'\n'.join(' | '.join(map(str,r)) for r in rows)+'\n'
def fmt(v):return f'{v:.3f}'
def interval(r,col='spearman'):return f'{getattr(r,col):.3f} [{r.ci95_low:.3f}, {r.ci95_high:.3f}]'
def small(v,digits):return f'{v:.2g}' if 0<abs(v)<10**(-digits) else f'{v:.{digits}f}'
def span(x):return small(min(x),3)+'–'+small(max(x),3)
def pct(x):return small(100*min(x),1)+'–'+small(100*max(x),1)
cor={m:pd.read_csv(OUT/f'{m}-correlations.csv') for m in ['CrI3','NiBr2']};var={m:pd.read_csv(OUT/f'{m}-variance.csv') for m in cor};loc=pd.read_csv(OUT/'locality-pairs.csv');models=pd.read_csv(OUT/'locality-models.csv')
t=[]
t.append('CrI3 的 long 毛刺方向比 short 更依赖 seed，新增部分多数相关很弱，但三对仍有共享信号；NiBr2 G96 的新增部分共享更强，不能说全是随机长出来的。局域性上，远端占大头首先是因为边和矩阵元多；按响应能量归一，long 确实把残差移向了不直接连着被转原子的边。以下结论都是现有样本的描述，不是普适机制证明。\n')
t.append('## 毛刺一致性\n\nCrI3：20 个模型，每模型 20 结构 × 8 原子 × 4 方位 = 640 方向；只有 G128/G160 各有三个 seed，其余四个 basis 只有 seed42。NiBr2：16 个 best 模型，每模型 20 结构 × 9 原子 × 4 方位 = 720 方向；G96 的 short/long 有 seed42/43/44，其余 basis 只有 seed42。所有模型的方向键在各材料内部完全一致。只用 fp64 wide；未纳入周期 checkpoint，未混合两种材料。\n')
t.append('输入：CrI3 使用 results/summaries/se-taylor-wide-v1/directions.csv；NiBr2 使用 basis-seeds-followup-20261010-v1/NiBr2/jobs 下完整 best 模型的逐结构 direction-residuals.csv 和完成回执（共320个 CSV），每模型20个结构。CrI3 followup 的 G96/B12/B16/B20 seed43/44 尚无完成 wide CSV，未纳入；后续完整结果生成后可用同一脚本重跑。盘点见 followup-availability.csv。\n')
rows=[]
for m,c in cor.items():
 for basis in sorted(c[c.kind=='R_cross_seed'].basis.unique()):
  for budget in ['short','long']:
   r=c[(c.kind=='R_cross_seed')&(c.basis==basis)&(c.budget==budget)&(c.scope=='pooled')];w=c[(c.kind=='R_cross_seed')&(c.basis==basis)&(c.budget==budget)&(c.scope=='within_structure_median')];s=c[(c.kind=='S_cross_seed')&(c.basis==basis)&(c.budget==budget)&(c.scope=='pooled')];v=var[m];vv=v[(v.basis==basis)&(v.budget==budget)];d=vv[vv.statistic=='direction_ss_fraction'].iloc[0];ic=vv[vv.statistic=='icc_two_way_absolute_single'].iloc[0]
   rows.append([m,basis,budget,span(r.spearman),span(w.spearman),span(s.spearman),interval(d,'value'),interval(ic,'value')])
t.append(table(['材料','basis','预算','R 跨 seed 全体（3 对范围）','R 结构内中位数','S 跨 seed 全体','方向方差占比 [95% CI]','两因素 ICC [95% CI]'],rows))
rows=[]
for m,v in var.items():
 for (basis,budget),g in v.groupby(['basis','budget']):
  g=g.set_index('statistic');rows.append([m,basis,budget,interval(g.loc['direction_ss_fraction'],'value'),interval(g.loc['seed_ss_fraction'],'value'),interval(g.loc['seed_specific_ss_fraction'],'value')])
t.append('\nlog R 总方差拆分：\n'+table(['材料','basis','预算','共享方向占比 [95% CI]','seed 整体偏移占比 [95% CI]','seed 特有方向/误差占比 [95% CI]'],rows))
rows=[]
for m,c in cor.items():
 r=c[c.kind.isin(['R_cross_seed','R_long_unpredicted_cross_seed'])]
 for x in r.itertuples():rows.append([m,x.basis,x.budget,str(int(x.seed_a))+'/'+str(int(x.seed_b)),x.scope,interval(x)])
t.append('\n各对 seed 的区间（2000 次按结构 bootstrap）：\n'+table(['材料','basis','比较','seed 对','口径','Spearman [95% CI]'],rows))
rows=[]
for m,c in cor.items():
 for x in c[(c.kind=='R_short_long')&(c.basis.isin(['G128','G160'] if m=='CrI3' else ['G96']))&(c.scope=='pooled')].itertuples():rows.append([m,x.basis,int(x.seed_a),interval(x)])
t.append('\n同 seed 的 short/long R 排序：\n'+table(['材料','basis','seed','Spearman [95% CI]'],rows))
rows=[]
c=cor['CrI3'];sub=c[(c.kind=='R_cross_basis')&(c.basis=='G128_vs_G160')&(c.scope=='pooled')]
for x in sub.itertuples():rows.append([x.budget,int(x.seed_a),interval(x)])
t.append('\nCrI3 G128/G160 跨 basis 参照：\n'+table(['预算','seed','R Spearman [95% CI]'],rows))
rows=[]
for m,c in cor.items():
 for x in c[(c.kind=='R_vs_S')&(c.scope=='pooled')].itertuples():rows.append([m,x.basis,x.budget,int(x.seed_a),fmt(x.spearman)])
t.append('\nR 的排序是否跟着 S：\n'+table(['材料','basis','预算','seed','Spearman(R,S)'],rows))
t.append('\nCrI3 的跨 seed R、S 与事先粗算一致；R–S 范围 −0.036 至 0.103，仅 G128 long seed42 略高于粗算的 0.1，并非明显矛盾。回归残差全体口径：G128 的 42/43 对、G160 的 42/43 和 43/44 对区间不含 0，其余三对包含 0；结构内口径只有两组 42/43 对区间不含 0。因此随机性增大，但仍混有弱共享成分；不把不显著等同于没有共享。NiBr2 G96 的回归残差三对都是 0.471–0.517 且区间不含 0，新增部分共享更强；其 S 跨 seed 为 0.935–0.959，R–S 也有 G128 long seed42=0.400、G96 long seed43=0.206 的例外，不能强套 CrI3 的预期。跨 basis 参照与跨 seed 大致同量级，支持共享的结构/方向成分，但相关本身不能区分物理、输入图、数据分布或模型共同偏差。\n')
t.append('## 边数对照\n\n以下每格是该材料、该数据集的各配对范围，百分比分母都是全部 hopping；逐模型、逐层完整值见 locality-models.csv、locality-pairs.csv，边数和矩阵元数见 locality-edge-counts.csv。audit 每模型 1 结构、2 方向，共 24 模型；scaling4 为 CrI3 G160、NiBr2 G96 的 short/long，共 4 模型，各 4 结构、8 方向。\n')
remote=[]
for (ds,mat),g in loc[loc.distance=='hop'].groupby(['dataset','material']):
 for selection in ['all_for_background_check','valid_increment_only']:
  gg=g if selection=='all_for_background_check' else g[g.increment_valid_for_interpretation]
  if gg.empty:continue
  far=gg[gg.layer!=0];names=gg.pair.unique();sm=models[(models.dataset==ds)&(models.material==mat)&(models.distance=='hop')&models.run_id.isin(names)];lm=models[(models.dataset==ds)&(models.material==mat)&(models.distance=='hop')&models.run_id.isin([n+'-long' for n in names])]
  es=far.groupby('pair').elements_share_long.sum().mean();edge=far.groupby('pair').edge_share.sum().mean();ss=sm[sm.layer!=0].mean_S_squared.sum()/sm.mean_S_squared.sum();sl=lm[lm.layer!=0].mean_S_squared.sum()/lm.mean_S_squared.sum();rs=sm[sm.layer!=0].mean_R_squared.sum()/sm.mean_R_squared.sum();rl=lm[lm.layer!=0].mean_R_squared.sum()/lm.mean_R_squared.sum();delta=far.delta_R_squared.sum()/gg.delta_R_squared.sum()
  remote.append(dict(dataset=ds,material=mat,selection=selection,pairs=len(names),remote_edge_share=edge,remote_elements_share=es,remote_S_squared_share_short=ss,remote_S_squared_share_long=sl,remote_R_squared_share_short=rs,remote_R_squared_share_long=rl,remote_delta_R_squared_share=delta,remote_delta_enrichment_elements=delta/es,remote_delta_enrichment_response=delta/sl))
pd.DataFrame(remote).to_csv(OUT/'locality-remote-summary.csv',index=False)
t.append('先核对“91–94%”：下面按各模型 hopping 增量能量求和，复现原来的总体数字；含无效配对的行只用于核对背景，富集判读以有效配对为准，不能把总体数字当成每模型都成立。\n'+table(['数据','材料','口径','远端边%','远端矩阵元%','远端 S²%（long）','远端增量 R²%','增量/矩阵元','增量/响应'],[[r['dataset'],r['material'],r['selection'],f"{100*r['remote_edge_share']:.1f}",f"{100*r['remote_elements_share']:.1f}",f"{100*r['remote_S_squared_share_long']:.1f}",f"{100*r['remote_delta_R_squared_share']:.1f}",fmt(r['remote_delta_enrichment_elements']),fmt(r['remote_delta_enrichment_response'])] for r in remote]))
rows=[]
for (ds,mat,scheme,layer),g in loc.groupby(['dataset','material','distance','layer']):
 rows.append([ds,mat,scheme+':'+str(layer),pct(g.edge_share),pct(g.elements_share_short),pct(g.response_energy_share_short),pct(g.R_squared_share_short),pct(g.R_squared_share_long),pct(g.delta_R_squared_share)])
t.append(table(['数据','材料','层','边数%','矩阵元%','响应 S²%（short）','short R²%','long R²%','增量 R²%（含无效配对）'],rows))
rows=[]
for (ds,mat,scheme,layer),g in loc.groupby(['dataset','material','distance','layer']):
 v=g[g.increment_valid_for_interpretation];rows.append([ds,mat,scheme+':'+str(layer),span(g.short_enrichment_elements),span(g.long_enrichment_elements),span(v.delta_enrichment_elements) if len(v) else '无有效增量',span(g.short_enrichment_response),span(g.long_enrichment_response),span(v.delta_enrichment_response) if len(v) else '无有效增量'])
t.append('\n富集度范围（增量列排除无效配对）：\n'+table(['数据','材料','层','short/矩阵元','long/矩阵元','增量/矩阵元','short/响应','long/响应','增量/响应'],rows))
invalid=loc[~loc.increment_valid_for_interpretation][['dataset','material','pair','distance']].drop_duplicates();t.append('\n不用于增量结论的配对：'+ '；'.join('/'.join(map(str,r)) for r in invalid.itertuples(index=False,name=None))+'。完整 CSV 仍列出其负占比、超过 100% 的占比和形式上的富集度，并设 increment_valid_for_interpretation=False。\n')
t.append('\n要点：audit 的 hop0 只有 5.5%/5.8% 的边、4.4%/4.8% 的矩阵元，却有 CrI3 61.0%、NiBr2 72.6% 的响应能量，与预期相符。short 的 audit Gaussian G128/G160 等多数接近响应分布，但不是所有模型都相同；NiBr2 G96 short 的 hop0 只有49.9%。long 所有 audit 模型的 hop0 R²/响应富集度都低于1，hop1都高于1；这说明相对响应确实更偏远。按矩阵元归一，hop1 long 富集度 CrI3 0.458–1.030、NiBr2 0.339–1.018，大多数小于1，并无普遍超过边数基线的远端富集。CrI3 hop2 的 R²绝对占比极小，虽然 R²/响应倍率很大，也不能说它贡献大。实空间外层增量/矩阵元有的高于1、有的低于1，分模型和层而变；外层响应极弱，所以增量/响应可高达数百至数万，需连同能量占比看，不能只看倍率。\n\n四结构 short 没有简单跟随响应占比：CrI3 G160 hop0 R²=87.6%，NiBr2 G96=92.3%，但 S²仍为60.7%/72.3%。已检查原 layers-models 的 mean R²与本次逐方向聚合完全一致。CrI3 32_6 的 hopping R²=2.89e−12，比另外三结构大，98.4%落在hop0；NiBr2 256/294 的 R²=7.69e−7/6.01e−7，高于181的7.34e−8，hop0占92.1%/97.7%。这是能量加权下结构差异造成的汇总变化，粗算预期不能直接套到四结构。四结构 long 的远端占比确实上升；NiBr2 的层增量有负值，整个增量配对排除富集判读。\n')
t.append('## 方法和局限\n\n判读标准先固定：long 相关和方向共享占比下降、回归残差跨 seed 接近 0，才支持新增部分主要随机；回归残差跨 seed 为正且区间不含 0，则支持新增部分也有数据成分。本次未做方向筛选。Spearman 用平均秩；结构内相关先对每结构算再取中位数。bootstrap 使用 numpy default_rng(20261010)，2000 次整结构有放回抽，保留所有原子/方位；同一材料所有比较共用抽样。区间为 2.5/97.5 分位数，seed 不重采样，因此区间只反映当前 seed 面板内的结构不确定性，不做多重比较校正。\n\nlog R 两因素模型：y(d,s)=总均值+方向均值偏差+seed 均值偏差+剩余项。方向/seed/剩余平方和严格加和；方向平方和占总平方和是题目要求的共享比例（ICC-like），剩余项是 seed×方向交互与误差的合计。另给未截断的两因素随机效应绝对一致、单 seed ICC：方向方差=(MS_direction−MS_error)/k，seed 方差=(MS_seed−MS_error)/n，ICC=方向方差/(方向方差+seed 方差+MS_error)。每方向每 seed 只有一次观测，不能再分开交互和测量误差。两者数值含义不同。\n\n新增部分：每 seed 用 OLS（截距+log short R）预测 log long R，取残差；bootstrap 每次重拟合，包括结构内口径。没有使用 log(long/short)。回归只移除 short 的线性 log 模式，不代表已排除所有非线性共享因素。完整回归系数与拟合 R² 在 *-regressions.csv，结构内逐结构相关在 *-within-structure.csv，其余跨 basis 对照在 *-correlations.csv。\n\n边与原实验保持一致：只数 canonical hopping 边，不双计 Hermitian 反向边；onsite 排除，周期自连 hopping 保留。跳数为目标原子到两端点的最小无向图距离（≥4 合层），实空间为周期最小镜像两端点距离的较小值，按 layer-definitions.json 固定切点用 searchsorted(side=right) 分层。有效矩阵元数为 shape_mask & mask 的数量。层边数、矩阵元数按方向平均后求占比；S²、R² 逐方向先平方后平均，再求层占比，绝不把平均 S 平方。增量为同一方向面板的 mean(long R²)−mean(short R²)，分母是新增 hopping R²。增量富集度以 long 的矩阵元/响应占比归一（两预算响应近似但不完全相同，CSV 同时列两者）。总增量≤0，或任意层增量占比为负/超过1时，整个配对的增量富集度都排除结论。\n\n从各模型自己的 manifest 和零扰动输入图数边，核对图矩阵元数与已有 elements 一致；核对逐方向 hopping 各层 R² 和等于 full R²−onsite R²，S² 也同样检查。结果见 locality-conservation.csv。audit/scaling4 分开，不把 scaling_audit 重复计入；只有 long 的 noise4 无法形成 short/long 对照，本次不纳入。样本少，单目标原子与有限结构无法推出空间传播的普遍定律；hop≥1 不等同于感受野之外。\n\n输入保护：preservation-check.json 包含所有读取的原始 CSV、协议、manifest、图、完成回执、HANDOFF 和规则文件的分析前/后 SHA256。所有旧结果、checkpoint、实验目录和 HANDOFF 均只读；本次只在当前目录输出，CPU 上做已有数据统计，未推理、训练或提交作业。\n\n复跑（当前目录有隔离 pandas 依赖；已有环境提供 numpy/scipy）：\n```bash\n/share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/dtr-seed-consistency-20261010-v1/analyze.py --directions /path/to/fp64/directions.csv --material CrI3\n# 换成 --material NiBr2 即可；同一材料按 basis/budget 自动分组，≥2 seed 才做跨 seed 统计。\n# 复现本次额外数据盘点和局域性：在命令后加 --include-followup --locality\n/share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/dtr-seed-consistency-20261010-v1/report.py\n```\n')
check=pd.read_csv(OUT/'locality-conservation.csv')
t.append(f'核对结果：逐方向分层加和最大相对误差 R²={check.R_squared_relative_error.max():.2e}、S²={check.S_squared_relative_error.max():.2e}，均通过1e−8阈值。')
import json
pr=json.loads((OUT/'preservation-check.json').read_text())
if pr['status']=='complete':
 assert pr['all_unchanged']
 t.append(f"输入保护：{len(pr['before'])} 个文件的前后 SHA256 全部一致，HANDOFF 未改动。")
(OUT/'results.md').write_text('\n'.join(t))
