"""Generate Chinese report from frozen CSV outputs, without reading source datasets."""
import os
from pathlib import Path
O=Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(O/'mpl'))
import sys
sys.path.insert(0,str(O/'deps'))
import numpy as np,pandas as pd,json
read=lambda f:pd.read_csv(O/f,dtype={'structure_id':str})
t=read('training-distribution.csv');c=read('correlation-summary.csv');g=read('groups.csv');pairs=read('correlation.csv');cent=read('validation-centers.csv');d=read('coverage-directions.csv');noise=read('NiBr2-input-floor.csv');floor=read('NiBr2-floor-fractions.csv');sib=read('validation-siblings.csv');resp=read('response-pair-check.csv')
def fmt(v):return '未定义' if pd.isna(v) else f'{v:.3f}'
def ci(row):return f'{fmt(row.median_rho)} [{fmt(row.CI95_low)}, {fmt(row.CI95_high)}]'
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'
def get(mat,metric,scope):return c[(c.material==mat)&(c.protocol=='wide')&(c.metric==metric)&(c.target=='R_ratio')&(c.scope==scope)].iloc[0]
# Preserve all numeric evidence. Interpretation is deliberately not selected by p-value.
lines=[]
lines.append('训练集磁矩方向铺满球面：CrI3 和 NiBr2 在 288 个等面积格子中的占用率都是 100%，并没有基本只围绕 ±z。')
for mat in ['CrI3','NiBr2']:
 row=get(mat,'absolute_path_max','all');within=get(mat,'absolute_path_max','within');lines.append(f'{mat} 的局部绝对构型路径距离与 long/short R 比值的跨模型中位相关为 {ci(row)}，结构内为 {ci(within)}。')
lines.append('这些是描述性证据。是否支持假设 B，要一起看结构内关系、方向覆盖及 seed 一致性；不能用单个正相关认定机制。\n')
lines.append('## 训练集和验证中心\n')
lines.append(table(['材料','训练结构 / 磁性原子','模长中位数 [5%,95%] μB','球面格占用','±z 10° / 30° 内比例'],[[r.material,f'{r.train_structures} / {r.magnetic_atoms}',f'{r.magnitude_median:.5f} [{r.magnitude_q05:.5f}, {r.magnitude_q95:.5f}]',f'{r.occupied_fraction:.1%}',f'{r.fraction_within_10deg_pmz:.2%} / {r.fraction_within_30deg_pmz:.2%}'] for r in t.itertuples()]))
lines.append('球面格是 12 段均匀 cos(theta) × 24 段均匀 phi，每格面积相同。均匀球面的 ±z 10°、30° 理论比例为 1.52%、13.40%。占满格子只说明单原子绝对方向广泛覆盖，不代表所有多原子组合都覆盖。')
for mat in ['CrI3','NiBr2']:lines.append(f'![{mat} 训练方向]({mat}-training-directions.png)')
rows=[]
for (mat,kind),h in cent[cent.protocol=='wide'].groupby(['material','kind']):rows.append([mat,kind,f'{h.training_loo_percentile.min():.1f} / {h.training_loo_percentile.median():.1f} / {h.training_loo_percentile.max():.1f}',f'{int((h.training_loo_percentile>95).sum())} / {len(h)}'])
lines.append(table(['材料','距离口径','验证中心所在训练 LOO 百分位：最小 / 中位 / 最大','高于95百分位的结构'],rows))
lines.append('中心距离是各磁性原子的最近训练局部构型距离的结构平均。训练基准逐结构留一：整份结构内所有原子都从参照库排除，再取最近邻。百分位不是概率或异常检验。逐结构值见 validation-centers.csv。')
h=sib[sib.material=='CrI3'];lines.append(f'CrI3 验证结构在训练集中有 {h.train_siblings.min()}–{h.train_siblings.max()} 个同前缀兄弟；这些兄弟与验证结构的晶格和原子位置相同。下划线前的 ID 因而至少标记同一几何母构型，变化来自磁矩等标签。不能仅凭 ID 断言采样过程完全独立。NiBr2 ID 无下划线，按此定义兄弟数为 0。')
lines.append('## 主分组表\n')
lines.append('主指标固定为绝对局部构型的路径最大距离。按方向的距离分四分位，保留并列值。下表对各完整 short/long 配对等权汇总；同一方向的模型重复值不是独立样本。R 的绝对值不跨材料比较。')
for mat in ['CrI3','NiBr2']:
 lines.append(f'### {mat}\n');h=g[(g.material==mat)&(g.protocol=='wide')&(g.metric=='absolute_path_max')];rr=[]
 for group,v in h.groupby('group'):
  raw=d[(d.material==mat)&(d.protocol=='wide')&(d.stage=='long')];low=v.distance_min.min();high=v.distance_max.max();sel=raw[(raw.absolute_path_max>=low-1e-13)&(raw.absolute_path_max<=high+1e-13)]
  rr.append([int(group),len(sel[['structure_id','atom','direction']].drop_duplicates()),len(sel),f'{low:.4f}–{high:.4f}',f'{np.exp(np.log(sel.R).mean()):.4g}',f'{np.exp(np.log(sel.R_ratio).mean()):.3f}',f'{sel.R_ratio.median():.3f}'])
 lines.append(table(['距离组(低→高)','独立几何方向数','方向×配对数','距离范围','long R 几何均值','R 比值几何均值','R 比值中位数'],rr))
lines.append('所有单模型、全部口径和 k=10/30/100 分组见 groups.csv。\n')
lines.append('## 相关：long/short R 比值\n')
lines.append('数值为各配对 Spearman 系数的中位数，方括号是按结构联合重采样后该中位数的 95% 描述性区间。绝对和相对构型是两种局部描述符；single 是单原子。路径距离越大代表覆盖越差；fraction 越大代表训练位移更沿着扰动方向。支持假设 B 时，前者应正相关，后者应负相关。')
rows=[]
for mat in ['CrI3','NiBr2']:
 for kind in ['single','absolute','relative']:
  for suffix in ['path_max','k30_fraction']:
   metric=kind+'_'+suffix;row=get(mat,metric,'all');rows.append([mat,metric,ci(row),ci(get(mat,metric,'within')),ci(get(mat,metric,'structure')),ci(get(mat,metric,'partial')),f'{row.positive} / {row.negative}'])
lines.append(table(['材料','指标','全体','结构内','结构均值','控制兄弟数/中心距离','全体正 / 负配对数'],rows))
lines.append('全体以全部方向计算。结构内先在每个结构的 32 或 36 个方向计算系数，再取结构中位数。结构层面先对方向取算术均值，再用 20 个点计算。偏相关对秩变换后的距离和目标，去掉兄弟数量、同口径中心距离的线性效应。常量协变量以伪逆处理。区间不是独立方向 bootstrap；同一结构的所有方向和所有模型始终一起抽取。')
lines.append('long R、short R、long DTR、DTR 比值，以及全部 k 档结果见 correlation.csv；跨模型汇总见 correlation-summary.csv。这里没有多重比较后的显著性宣称。\n')
lines.append('### seed 稳健性\n')
rows=[]
for mat,bases in [('CrI3',['G128','G160']),('NiBr2',['G96'])]:
 for basis in bases:
  for seed in [42,43,44]:
   q=pairs[(pairs.material==mat)&(pairs.protocol=='wide')&(pairs.basis==basis)&(pairs.seed==seed)&(pairs.target=='R_ratio')]
   rows.append([mat,basis,seed]+[fmt(q[(q.metric==metric)&(q.scope==scope)].rho.iloc[0]) for metric,scope in [('absolute_path_max','all'),('absolute_path_max','within'),('absolute_path_max','structure'),('absolute_k30_fraction','within')]])
lines.append(table(['材料','basis','seed','路径：全体','路径：结构内','路径：结构层面','方向 fraction：结构内'],rows))
lines.append('seed 不同仍使用同一组验证结构。它检验模型初始化/训练的稳健性，不增加独立结构样本量。完整区间见 correlation.csv。\n')
lines.append('### 原 4 结构 × 2 方向协议：只能看趋势\n')
rows=[]
for (mat,proto,basis),q in pairs[(pairs.protocol!='wide')&(pairs.target=='R_ratio')&(pairs.scope=='all')].groupby(['material','protocol','basis']):
 rows.append([mat,proto,basis,fmt(q[q.metric=='single_path_max'].rho.iloc[0]),fmt(q[q.metric=='absolute_path_max'].rho.iloc[0]),fmt(q[q.metric=='relative_path_max'].rho.iloc[0])])
lines.append(table(['材料','协议','basis','单原子路径','局部绝对路径','局部相对路径'],rows))
lines.append('每个配对只有 8 点，不报告显著性或置信区间。结构内只有两方向时 Spearman 只能是 ±1 或未定义，不据此判断机制。CrI3 采用 x64in；原 fp64 输入量化结果不混入主分析。')
lines.append('## 输入量化底与响应核对\n')
lines.append(f'NiBr2 原 fp64 协议 onsite DTR 的跨模型相对极差：中位 {noise.relative_DTR_spread.median():.3g}，最大 {noise.relative_DTR_spread.max():.3g}。各模型并不相同，未发现 CrI3 那种“所有模型 onsite DTR 几乎一致”的共同量化底。')
fshort=floor[floor.stage=='short'];lines.append(f'短模型 onsite 残差平方占全体系 R² 的 {fshort.onsite_R_energy_fraction.min():.1%}–{fshort.onsite_R_energy_fraction.max():.1%}，中位 {fshort.onsite_R_energy_fraction.median():.1%}。这只是分区占比，不能当作噪声比例；从现有结果不能可靠估计 NiBr2 的量化噪声占比。未看到相同底也不证明 fp32 输入没有任何量化误差。NiBr2 wide 使用 float64 磁矩输入，故以 wide 作补充验证。')
lines.append(table(['材料','协议','S long/short 最小 / 中位 / 最大'],[[r.material,r.protocol,f'{r.S_ratio_min:.6f} / {r.S_ratio_median:.6f} / {r.S_ratio_max:.6f}'] for r in resp.itertuples()]))
lines.append(f'DTR 比值 / R 比值与 S 比值倒数的一致性最大相对误差为 {resp.max_ratio_identity_relative_error.max():.3g}。是否“响应不变”以这张表的实际范围为准；R 是主要分析对象。\n')
lines.append('## 方法与适用范围\n')
lines.append((O/'decision-rule.md').read_text())
lines.append('主口径用局部绝对磁矩方向。绝对版保留实验中的晶格坐标轴；若 DFT 包含 SOC，绝对自旋方向有物理意义。本任务没有重新追溯原始 DFT 的 SOC 开关，因此不把 SOC 当作已经核实的新结论。相对版消去整体自旋转动，用来检查结论是否只来自绝对朝向。单原子版本单独报告，不能替代多原子磁构型覆盖。')
lines.append('每个训练结构的所有同元素活跃磁性原子都进入参照库。活跃条件是 flag=1 且模长>1e-12。球坐标按项目 to_cartesian 转换后归一化。描述符不包含模长；这检验的是固定模长的方向覆盖假设。')
lines.append('最近邻壳层按周期实空间距离定义。枚举 [-2,2]^3 晶格平移，排除零距离；取距离≤1.20×第一最近距离的磁性邻居。CrI3 有3邻居，NiBr2 有6邻居。原子坐标按全局 xy 方位角排序；枚举保持邻居位移单位向量 Gram 矩阵的几何对称排列，容差0.15。CrI3有6种，NiBr2有12种。逐结构确认几何 Gram 偏差小于该阈值。绝对版在这些排列上取最小距离，不旋转自旋坐标轴。相对版也对相同排列取最小值。距离和下一壳层范围见 *-local-bank-method.json。')
lines.append('single 距离是单位向量间夹角，单位度。局部 absolute 距离是中心+邻居单位磁矩的 RMS 欧氏弦长。relative 描述符包含所有两两 cos，包括中心–邻居及邻居–邻居；距离是 cos 差的 RMS。不同口径的数值尺度不能直接比较。每个训练中心的全部等价排列只算一个近邻样本。')
lines.append('路径包含未扰动中心及六个正负端点，报告最近训练距离的最大值和平均值。k近邻平均距离也报告，k=10/30/100。每个扰动方向的切向量来自项目 tangent_basis 和 manifest 的方位角，曲线端点从保留输入图读取或按原 Rodrigues 构造逐位复算。CrI3 wide 和原8点图均核对 magmom_sha256；NiBr2 wide 的图没有实体文件，直接复算全部状态并与 manifest 的逐状态 SHA256 核对。未创建新推理输入，未推理。')
lines.append('方向覆盖以中心的 k 个最近训练局部样本为邻域，先按最小描述符距离对齐排列。设训练位移 Δ=x_train−x_center，切向单位向量 t 是沿评估磁转动的描述符导数归一化（中央差分±1e-5 rad）。projection=sqrt(mean((Δ·t)^2))；fraction=mean(|Δ·t|/||Δ||)。零位移贡献0；导数退化时方向量为0。两者越大表示该方向的训练变化越多；另保存 scarcity=−fraction。single 的 projection 是单位向量欧氏弦长投影，不是角度。使用绝对投影同时保留正负两侧，不要求训练点只在扰动的正向。')
lines.append('方向覆盖衡量近邻位移的幅度与比例。它不是密度的唯一估计：近邻本身越远，projection 也可能变大。所以同时报告距离、fraction、projection 和三个k值，不事后挑选最有利结果。相对描述符上的切线是相对夹角变化方向，不是原始三维自旋的投影。')
lines.append('CrI3 wide 的扰动路径很短，路径距离可能主要反映中心。中心距离作为协变量，结构内相关作为主要分辨手段。NiBr2 旋转5/10/20°，不能和CrI3的绝对残差混合。')
lines.append('bootstrap=2000次，RNG20261012，按结构有放回重采样；重复抽中的结构完整重复，Spearman 秩按该次样本重新计算，ties用平均秩。加权实现已与显式重复采样核对至浮点误差，见 statistics-validation.json。')
lines.append('数据缺口：CrI3 wide 20结构×32方向，20模型/10配对；原x64in仅4结构×2方向。NiBr2原fp64仅4结构×2方向，但本次核实 followup 已有16个best模型的完整wide结果，共20结构×36方向/模型、8配对，故已一并纳入。未完成的epoch轨迹不等待、不用于该问题。basis对比主体只有seed42；CrI3 G128/G160与NiBr2 G96各有三个seed。所有证据均为有限验证样本上的描述性关联，不能证明或完全排除因果机制。')
preserve=json.loads((O/'preservation-check.json').read_text());lines.append(f'保护校验：{preserve.get("protected_files",len(preserve["before"]))} 个已使用源文件开始/结束 SHA256；all_unchanged={preserve.get("all_unchanged",False)}。新文件全部位于本目录。未更新 HANDOFF，未训练、未运行推理、未提交GPU或其他作业。')
(O/'results.md').write_text('\n\n'.join(lines)+'\n')
print('report written')
