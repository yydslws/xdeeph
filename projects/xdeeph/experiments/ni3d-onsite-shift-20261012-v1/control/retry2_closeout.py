from onsite_lib import *
import shutil
assert load(E/'final-completion.json')['done'] and load(E/'supplement-completion.json')['done']
assert load(E/'preservation-check.json')['all_unchanged']
def readrows(name):return list(csv.DictReader((E/name).open()))
def tbl(rows,fields):
 return '|'+ '|'.join(k[0] for k in fields)+'|\n|'+'|'.join(['---']*len(fields))+'|\n'+'\n'.join('|'+ '|'.join(fn(r) for _,fn in fields)+'|' for r in rows)+'\n'
def alias(r):return r['model'].removeprefix('NiBr2-').replace('G96-long','G96-long42' if r['model']=='NiBr2-G96-long' else 'G96-long')
def cell(r,key):return f"{float(r[key]):.3f} [{float(r['CI95_low']):.3f}, {float(r['CI95_high']):.3f}]"
shift=readrows('shift-summary.csv');parts=readrows('first-order-contributions.csv');corr=readrows('correlations.csv');j=readrows('corrected-J-ratios.csv');mae=readrows('matrix-MAE-sensitivity.csv');gauge=readrows('global-gauge.csv');judge=readrows('predefined-judgment.csv')
# Clarify that the point gap is absolute but the existing paired CI was signed.
newjudge=[]
for r in judge:
 r['signed_constant_minus_Ni_CI95_low']=r.pop('difference_CI95_low');r['signed_constant_minus_Ni_CI95_high']=r.pop('difference_CI95_high');r['absolute_constant_vs_Ni_difference']=r.pop('constant_vs_Ni_difference')
 jj={t['correction']:float(t['ratio']) for t in j if t['model']==r['model']};r['signed_constant_minus_Ni_difference']=jj['constant_crossfit']-jj['Ni_d_replace'];newjudge.append(r)
csvout(E/'predefined-judgment.csv',newjudge)
text='Ni 3d 误差不是所有结构整体偏同一个常数，主要是每个结构、每个原子的平移量在变。G96 long seed42 常数交叉修正后的 J/DFT 为 0.724 [0.703, 0.746]，只换 Ni 3d 整块可到 0.977 [0.972, 0.983]；逐结构平移就能到 0.968 [0.961, 0.975]。所有 long 模型同时换 Ni 3d 和 Br p 可到 0.983–0.990，但仍没有完全回到 1。\n\n'
text+='全部 H、平移、MAE 和 J 使用 v2 原生单位。以下区间均为 95% 结构 bootstrap，2000 次，seed=20261012；同一结构的原子一起抽样。DFT J13 约为 −0.094166845，比值小于1表示 |J| 偏小。\n\n'
text+='先拟合每模型一个全局常数 cS，再做 Ni 分解。该项只解释矩阵误差平方的约0.0003%–0.049%，不是主要问题；所有结构共用这个 c，不扣逐结构不同的全局常数。\n\n'
text+=tbl(gauge,[('模型',alias),('全局 c',lambda r:f"{float(r['c']):.6g}"),('解释误差平方比例',lambda r:f"{float(r['error_squared_norm_explained_fraction']):.6g}")])
text+='\nNi h0=(H↑↑+H↓↓)/2。a 是 trace(h0)/5 乘 I，b 是去掉a后的对角，c 是非对角。实现用 Sdd 的拟合与修正，Sdd 与 I 最大差4.96e-14，数值上等同上述定义。六个模型的平移均值为正、seed44 为负；均值远小于标准差，不能靠共同偏置解释。\n\n'
text+=tbl(shift,[('模型',alias),('a 均值',lambda r:f"{float(r['mean']):.6g}"),('a 标准差',lambda r:f"{float(r['std']):.6g}"),('均值/标准差',lambda r:f"{float(r['mean_over_std']):.4f}")])
text+='\na/b/c 的一阶 J13 贡献如下，三项共用 v2 总一阶误差的 Huber 权重。a 占这三项的绝大多数；a 的均值小，仍可通过构型间的能量差造成很大的 J 误差。\n\n'
pr=[]
for m in load(E/'models.json'):
 r={'model':m['id']}
 for t in parts:
  if t['model']==m['id']:r[t['component']]=f"{float(t['J13_contribution']):.5g} [{float(t['CI95_low']):.5g}, {float(t['CI95_high']):.5g}]"
 pr.append(r)
text+=tbl(pr,[('模型',alias),('a 整体平移',lambda r:r['a_shift']),('b 相对能级',lambda r:r['b_relative_diagonal']),('c 非对角',lambda r:r['c_offdiagonal'])])
text+='\n平移与最近一壳 Ni 磁矩夹角余弦均值的 Spearman 相关很弱（|ρ|≤0.063）。short、seed43、B20 的区间排除0，相关强度仍小；这个简单指标解释不了大部分变化，不能据此说变化与磁构型无关。Ni–Br 平均键长固定为2.571599 Å，只有约4e-14 Å的浮点差，所有模型的键长相关及区间都无法定义。\n\n'
text+=tbl([r for r in corr if r['feature']=='magnetic_cosine'],[('模型',alias),('磁构型 Spearman [95%区间]',lambda r:cell(r,'Spearman'))])
text+='\n五种修正都实际重解广义本征值后拟合 J13，结果如下（DFT=1）。常数按150/150结构交叉拟合，评估半组只用另一半的平均平移；bootstrap 条件于这次得到的交叉拟合常数，不包含重新拟合常数或重新训练的不确定性。\n\n'
jr=[]
for m in load(E/'models.json'):
 r={'model':m['id']}
 for t in j:
  if t['model']==m['id']:r[t['correction']]=cell(t,'ratio')
 jr.append(r)
text+=tbl(jr,[('模型',alias),('1 常数',lambda r:r['constant_crossfit']),('2 逐结构平移',lambda r:r['per_structure_shift']),('3 换 Ni d',lambda r:r['Ni_d_replace']),('4 换 Br p',lambda r:r['Br_p_replace']),('5 两块都换',lambda r:r['Ni_d_and_Br_p_replace'])])
text+='\n按预设0.05判读：没有模型的常数修正接近 Ni 整块替换，两者差0.200–0.288。G96 long seed42 和 G160 long 换 Ni 整块后距1小于0.05，常数修正无效，支持处理结构/磁构型相关误差。seed43/44、B16/B20 单换 Ni 仍剩明显差距；同时换 Br 后都到约0.983–0.989，说明不能只归因 Ni。G96 long 三个 seed 同时换两块后为0.990、0.983、0.988，seed 间差距明显缩小，Br p 是其中重要来源。short 单换 Ni 只有0.249，两块都换为0.962；还剩其他因素，不把所有误差硬归到 Ni 或宣称完全修好。\n\n'
text+='\n误差大小比较用未经全局平移处理的原始预测，全部矩阵元指全部存储的有向物理元素，不含 padding。\n\n'
text+=tbl(mae,[('模型',alias),('Ni d 对角 MAE',lambda r:f"{float(r['Ni_d_diagonal_MAE']):.6g}"),('Ni d 全块 MAE',lambda r:f"{float(r['Ni_d_all_MAE']):.6g}"),('Br p MAE',lambda r:f"{float(r['Br_p_MAE']):.6g}"),('全矩阵 MAE',lambda r:f"{float(r['all_matrix_MAE']):.6g}")])
text+='\nNi d 局部误差本身偏大：long 的 Ni 对角 MAE 约为全矩阵 MAE 的96–103倍、Br p 全块 MAE 的5.2–5.7倍。同时，v2 平均绝对能量敏感度 Ni d=0.12946、Br p=0.04138、全部=0.001011，Ni 分别高约3.13和128倍。它既有较大的局部误差，也很敏感；上述能量敏感度不直接等于 J 敏感度，a/b/c 的回归贡献才说明对 J 的实际影响。\n\n'
text+='口径：7个模型与 v2 相同 checkpoint，N3 fp64、bs=1、float64 磁矩、complex128、diffusion_iterations=2，300训练结构、价带109–288、16 k点、纯方向 Huber。每个 Slurm 任务只申请CPU 4核，无 %N、无 ArrayTaskThrottle；复用本实验已完成且逐文件校验 SHA256 的节点本地推理输出。未修正基线与 v2 的逐结构能量差最多1.37e-12，一阶统计完全一致。\n\n'
small=0
for m in load(E/'models.json'):
 dest=E/'retry2/models'/m['id'];receipt=load(dest/'receipt.json');assert receipt['status']=='done' and receipt['scratch_deleted'];assert len(list((dest/'onsite').glob('*.npz')))==300 and len(list((dest/'structures').glob('*.npz')))==300
 small+=receipt['small_blocks']['actual_npz_bytes']
text+=f'小块位于 retry2/models/<模型>/onsite/：Ni完整10×10，Br两套p各6×6，并另存完整12×12交叉块；模型与DFT各一份，另带敏感度和局部构型。2100份小块实际占 {small/2**30:.3f} GiB，提交前小块及辅助数组估算0.400 GiB、全实验新增估算2.895 GiB，低于20 GiB。回执均在对应模型目录；原始输出已由 stats-only 入口在统计验证后清理。\n\n'
text+='分布图为 shift-distributions.png 和 shift-by-atom.png，修正图为 corrected-J-ratios.png。逐原子完整数值见 shift-by-structure-atom.csv 和 onsite-decomposition-by-structure-atom.csv；Br两套p各自6×6 MAE见 Br-p-radial-MAE.csv，完整精度和区间见各CSV。\n\n'
text+=f'preservation-check.json 中650个文件开始/结束 SHA256 全部一致，包括 HANDOFF、7个 checkpoint、输入图及v2敏感度和结果；checkpoint 与v2一致。没有修改HANDOFF、旧实验或原有运行/排队作业。结束 /share 可用 {shutil.disk_usage("/share").free/2**30:.2f} GiB。\n'
(E/'results.md').write_text(text)
save(E/'closeout-completion.json',dict(done=True,models=7,structures_per_model=300,onsite_npz=2100,Ni_atom_rows=18900,small_blocks_bytes=small,protected_files=650,all_unchanged=True,share_free_GiB=shutil.disk_usage('/share').free/2**30,cpus_per_task=4,array_throttle=None))
print('CLOSEOUT COMPLETE',flush=True)
