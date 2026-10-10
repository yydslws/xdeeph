"""Render concise Chinese report from this experiment's own CSVs only."""
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
OUT=Path(__file__).resolve().parent;sys.path.insert(0,str(OUT/'deps'))
import pandas as pd
import numpy as np

def table(headers,rows):return '\n'+' | '.join(headers)+'\n'+' | '.join(['---']*len(headers))+'\n'+'\n'.join(' | '.join(map(str,r)) for r in rows)+'\n'
def fmt(v):return f'{v:.3f}'
def interval(r,col='spearman'):return f'{r[col]:.3f} [{r.ci95_low:.3f}, {r.ci95_high:.3f}]'
def span(x):return f'{min(x):.3f}–{max(x):.3f}'
def pct(x):return f'{100*min(x):.1f}–{100*max(x):.1f}'
cor={m:pd.read_csv(OUT/f'{m}-correlations.csv') for m in ['CrI3','NiBr2']};var={m:pd.read_csv(OUT/f'{m}-variance.csv') for m in cor};loc=pd.read_csv(OUT/'locality-pairs.csv');models=pd.read_csv(OUT/'locality-models.csv')
t=[]
t.append('long 的毛刺方向比 short 更依赖 seed，但新增部分仍有共享成分，不能说全是随机长出来的。局域性上，远端占大头首先是因为边和矩阵元多；按矩阵元数归一后，多数层没有远端富集，但按响应能量归一，long 确实把残差移向了不直接连着被转原子的边。NiBr2 的 G96 三个 seed 的 wide 结果现已完整，本次一并纳入；以下结论都是现有样本的描述，不是普适机制证明。\n')
t.append('## 毛刺一致性\n\nCrI3：20 个模型，每模型 20 结构 × 8 原子 × 4 方位 = 640 方向；只有 G128/G160 各有三个 seed，其余四个 basis 只有 seed42。NiBr2：16 个 best 模型，每模型 20 结构 × 9 原子 × 4 方位 = 720 方向；G96 的 short/long 有 seed42/43/44，其余 basis 只有 seed42。所有模型的方向键在各材料内部完全一致。只用 fp64 wide；未纳入周期 checkpoint，未混合两种材料。\n')
rows=[]
for m,c in cor.items():
 for basis in sorted(c[c.kind=='R_cross_seed'].basis.unique()):
  for budget in ['short','long']:
   r=c[(c.kind=='R_cross_seed')&(c.basis==basis)&(c.budget==budget)&(c.scope=='pooled')];w=c[(c.kind=='R_cross_seed')&(c.basis==basis)&(c.budget==budget)&(c.scope=='within_structure_median')];s=c[(c.kind=='S_cross_seed')&(c.basis==basis)&(c.budget==budget)&(c.scope=='pooled')];v=var[m];vv=v[(v.basis==basis)&(v.budget==budget)];d=vv[vv.statistic=='direction_ss_fraction'].iloc[0];ic=vv[vv.statistic=='icc_two_way_absolute_single'].iloc[0]
   rows.append([m,basis,budget,span(r.spearman),span(w.spearman),span(s.spearman),interval(d,'value'),interval(ic,'value')])
t.append(table(['材料','basis','预算','R 跨 seed 全体（3 对范围）','R 结构内中位数','S 跨 seed 全体','方向方差占比 [95% CI]','两因素 ICC [95% CI]'],rows))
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
t.append('\nCrI3 的跨 seed R、S、R–S 与事先粗算一致；NiBr2 是新纳入的对照，不能强套 CrI3 的 ±0.1 预期。回归残差仍有正相关，按事先标准，新增部分也有跟着数据走的成分。跨 basis 参照支持共享的结构/方向成分，但相关本身不能区分物理、输入图、数据分布或模型共同偏差。\n')
t.append('## 边数对照\n\n以下每格是该材料、该数据集的各配对范围，百分比分母都是全部 hopping；逐模型、逐层完整值见 locality-models.csv、locality-pairs.csv，边数和矩阵元数见 locality-edge-counts.csv。audit 每模型 1 结构、2 方向，共 24 模型；scaling4 为 CrI3 G160、NiBr2 G96 的 short/long，共 4 模型，各 4 结构、8 方向。\n')
rows=[]
for (ds,mat,scheme,layer),g in loc.groupby(['dataset','material','distance','layer']):
 rows.append([ds,mat,scheme+':'+str(layer),pct(g.edge_share),pct(g.elements_share_short),pct(g.response_energy_share_short),pct(g.R_squared_share_short),pct(g.R_squared_share_long),pct(g.delta_R_squared_share)])
t.append(table(['数据','材料','层','边数%','矩阵元%','响应 S²%（short）','short R²%','long R²%','增量 R²%（含无效配对）'],rows))
rows=[]
for (ds,mat,scheme,layer),g in loc.groupby(['dataset','material','distance','layer']):
 v=g[g.increment_valid_for_interpretation];rows.append([ds,mat,scheme+':'+str(layer),span(g.short_enrichment_elements),span(g.long_enrichment_elements),span(v.delta_enrichment_elements) if len(v) else '无有效增量',span(g.short_enrichment_response),span(g.long_enrichment_response),span(v.delta_enrichment_response) if len(v) else '无有效增量'])
t.append('\n富集度范围（增量列排除无效配对）：\n'+table(['数据','材料','层','short/矩阵元','long/矩阵元','增量/矩阵元','short/响应','long/响应','增量/响应'],rows))
invalid=loc[~loc.increment_valid_for_interpretation][['dataset','material','pair','distance']].drop_duplicates();t.append('\n不用于增量结论的配对：'+ '；'.join('/'.join(map(str,r)) for r in invalid.itertuples(index=False,name=None))+'。完整 CSV 仍列出其负占比、超过 100% 的占比和形式上的富集度，并设 increment_valid_for_interpretation=False。\n')
t.append('## 方法和局限\n\n判读标准先固定：long 相关和方向共享占比下降、回归残差跨 seed 接近 0，才支持新增部分主要随机；回归残差跨 seed 为正且区间不含 0，则支持新增部分也有数据成分。本次未做方向筛选。Spearman 用平均秩；结构内相关先对每结构算再取中位数。bootstrap 使用 numpy default_rng(20261010)，2000 次整结构有放回抽，保留所有原子/方位；同一材料所有比较共用抽样。区间为 2.5/97.5 分位数，seed 不重采样，因此区间只反映当前 seed 面板内的结构不确定性，不做多重比较校正。\n\nlog R 两因素模型：y(d,s)=总均值+方向均值偏差+seed 均值偏差+剩余项。方向/seed/剩余平方和严格加和；方向平方和占总平方和是题目要求的共享比例（ICC-like），剩余项是 seed×方向交互与误差的合计。另给未截断的两因素随机效应绝对一致、单 seed ICC：方向方差=(MS_direction−MS_error)/k，seed 方差=(MS_seed−MS_error)/n，ICC=方向方差/(方向方差+seed 方差+MS_error)。每方向每 seed 只有一次观测，不能再分开交互和测量误差。两者数值含义不同。\n\n新增部分：每 seed 用 OLS（截距+log short R）预测 log long R，取残差；bootstrap 每次重拟合，包括结构内口径。没有使用 log(long/short)。回归只移除 short 的线性 log 模式，不代表已排除所有非线性共享因素。完整回归系数与拟合 R² 在 *-regressions.csv，结构内逐结构相关在 *-within-structure.csv，其余跨 basis 对照在 *-correlations.csv。\n\n边与原实验保持一致：只数 canonical hopping 边，不双计 Hermitian 反向边；onsite 排除，周期自连 hopping 保留。跳数为目标原子到两端点的最小无向图距离（≥4 合层），实空间为周期最小镜像两端点距离的较小值，按 layer-definitions.json 固定切点用 searchsorted(side=right) 分层。有效矩阵元数为 shape_mask & mask 的数量。层边数、矩阵元数按方向平均后求占比；S²、R² 逐方向先平方后平均，再求层占比，绝不把平均 S 平方。增量为同一方向面板的 mean(long R²)−mean(short R²)，分母是新增 hopping R²。增量富集度以 long 的矩阵元/响应占比归一（两预算响应近似但不完全相同，CSV 同时列两者）。总增量≤0，或任意层增量占比为负/超过1时，整个配对的增量富集度都排除结论。\n\n从各模型自己的 manifest 和零扰动输入图数边，核对图矩阵元数与已有 elements 一致；核对逐方向 hopping 各层 R² 和等于 full R²−onsite R²，S² 也同样检查。结果见 locality-conservation.csv。audit/scaling4 分开，不把 scaling_audit 重复计入；只有 long 的 noise4 无法形成 short/long 对照，本次不纳入。样本少，单目标原子与有限结构无法推出空间传播的普遍定律；hop≥1 不等同于感受野之外。\n\n输入保护：preservation-check.json 包含所有读取的原始 CSV、协议、manifest、图、完成回执、HANDOFF 和规则文件的分析前/后 SHA256。所有旧结果、checkpoint、实验目录和 HANDOFF 均只读；本次只在当前目录输出，CPU 上做已有数据统计，未推理、训练或提交作业。\n\n复跑（当前目录有隔离 pandas 依赖；已有环境提供 numpy/scipy）：\n```bash\n/share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/dtr-seed-consistency-20261010-v1/analyze.py --directions /path/to/fp64/directions.csv --material CrI3\n# 换成 --material NiBr2 即可；同一材料按 basis/budget 自动分组，≥2 seed 才做跨 seed 统计。\n# 复现本次额外数据盘点和局域性：在命令后加 --include-followup --locality\n/share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/dtr-seed-consistency-20261010-v1/report.py\n```\n')
(OUT/'results.md').write_text('\n'.join(t))
