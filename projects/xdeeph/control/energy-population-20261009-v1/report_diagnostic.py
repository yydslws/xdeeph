import csv,json
from pathlib import Path
ROOT=Path('/share/lws/projects/xdeeph');OUT=ROOT/'results/NiBr2/energy-population-20261009-v1/diagnostic'
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(headers,rows):
    def fmt(x):return f'{x:.7g}' if isinstance(x,float) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rows]
mag=json.loads((OUT/'magnetic-summary.json').read_text());matrix=json.loads((OUT/'matrix-summary.json').read_text())
lines=['# 181 与低误差结构265的CPU诊断','','所有能量和矩阵元误差单位：**原始单位（推断为 eV）**。复用此前相同CPU N3 fp64、batch_size=1、float64磁矩输入的181/265预测及DFT标签。矩阵恢复与求谱只在内存和新诊断结果中执行，原预测H、标签和能谱不修改。','','## 磁矩相对全部300个训练结构','','按原子编号对齐，逐原子模长分位数使用训练样本；方向角用Cartesian atan2(cross,dot)，不先对整个构型作全局自旋旋转。最大角度是与300个训练结构中某个磁矩的最大差，而不是“超出训练分布”的直接判据；另给最近完整Ni构型的平均及minimax角度。','']
lines+=table(['结构','模长超出训练min/max的原子数','最近Ni构型','最小Ni平均夹角°','最小Ni最大夹角°','所有原子最大差°'],[[r['structure_id'],r['atoms_magnitude_outside_training_minmax'],r['Ni_mean_angle_nearest_training_structure'],r['Ni_mean_angle_min'],r['minimax_Ni_angle_deg'],r['maximum_angle_all_atoms_deg']] for r in mag['summary']])
lines+=['','181只有Ni原子6（0起编号）的模长低于训练最小值：1.37908995，对比训练min=1.37942004，差−0.00033009；该原子方向距最近训练磁矩仅7.17033°。265全部27原子的模长在训练min/max内。181的最近Ni构型平均角度比265更小，因此不能仅用方向偏离程度解释181的高能量误差。每个原子的模长p05/p25/p50/p75/p95、百分位排名、最近/最大角度和对应训练ID见 magnetic-atom-comparison.csv。','','## 最大矩阵元与原子/轨道块','','在1,314,792个有效物理复数矩阵元（排除padding，保留有向边及全部自旋块）上按 |H预测−H标签| 排序，取 ceil(0.001N)=1315个；再添加其厄米伙伴，得到1315或1316个。数值相同的对称元素保留原索引，不只挑对角线、不按loss mask筛掉物理元素。完整逐元素表包含平移R、原子、自旋、空间轨道和预测/DFT复数值。','']
rows=[]
for r in matrix:
    elements=readcsv(OUT/(r['label']+'-'+r['structure_id']+'-top-elements.csv'))
    sumsq=sum(float(x['error_abs'])**2 for x in elements);semisq=sum(float(x['error_abs'])**2 for x in elements if x['Ni_semicore_onsite_touched']=='True')
    rows.append([r['label'],r['structure_id'],r['maximum_matrix_error'],r['Hermitian_closed_count'],r['top_concentration']['onsite'],r['top_concentration']['Ni_semicore_onsite_touched'],100*semisq/sumsq])
lines+=table(['模型','结构','最大矩阵元误差','选中数','onsite数','触及Ni半芯态onsite数','半芯态占选中矩阵误差平方和%'],rows)
lines+=['','181中，两模型最大的元素都集中在Ni原子2和6的s1 onsite对角线：G160-short最大0.417084（原子6），G128-long最大0.223061（原子2）。265的最大元素分别为0.0344734和0.00922453，主要是Ni d1 onsite。上表的矩阵误差平方和占比不等于能量占比。','','轨道元数据只给l和径向通道顺序：Ni s1/s2/s3、p1/p2、d1。s1空间索引0、p1索引3–5，标签onsite约−110/−70，故推断为Ni3s/3p半芯态；未获得独立主量子数标签。所有“半芯态”AO统计采用这些索引，其与能带1–72的对应为物理推断。','','## 最大0.1%元素的能量影响','','为了量化能量影响，将所选元素及厄米伙伴恢复为DFT值（其余H与S保持预测/原始值），重新解16个4×4 k点的广义本征值。报告恢复前ΔE、恢复后ΔE及有符号影响比例 (ΔE前−ΔE后)/ΔE前。能量对矩阵非线性、不同误差可抵消，所以该比例不是可加分解，可超过100%；同时报告绝对误差减少比例。','']
effectrows=[]
for r in matrix:
    for v in r['energy_effects']:
        effectrows.append([r['label'],r['structure_id'],v['variant'],v['restored_entry_count'],v['original_delta_E'],v['remaining_delta_E'],100*v['signed_fraction_of_original_error'],100*v['absolute_error_reduction_fraction']])
lines+=table(['模型','结构','恢复范围','元素数','原ΔE','恢复后ΔE','有符号影响%','绝对误差减少%'],effectrows)
lines+=['','在181，恢复最大0.1%元素使G160-short绝对能量误差减少97.16%，G128-long减少99.953%；有符号影响分别为102.84%和99.953%。265的G160-short原误差很小且存在抵消，恢复同样比例元素反而把|ΔE|从0.012025增至0.016274，不应将235.34%的有符号影响解读成独立贡献份额。','','补充恢复全部Ni半芯态参与的onsite行/列（3456个矩阵元）结果见表，它与最大0.1%恢复实验有重叠，不相加。只从Ni半芯态去纠错也会破坏原来的抵消；需要结合恢复前后的绝对误差解读。','','## 逐元素及块明细','']
for r in matrix:
    stem=r['label']+'-'+r['structure_id'];lines += [f'### {stem}','']
    elements=readcsv(OUT/(stem+'-top-elements.csv'))
    lines+=table(['排名','原子i/j','R','自旋i/j','轨道i/j','误差绝对值'],[[i+1,f"{e['atom_row']}/{e['atom_col']}",f"{e['R0']},{e['R1']},{e['R2']}",f"{e['spin_row']}/{e['spin_col']}",f"{e['orbital_row']}/{e['orbital_col']}",float(e['error_abs'])] for i,e in enumerate(elements[:10])])
    lines+=['','按选中误差绝对值之和最大的原子（跨原子元素在两端各记一次，onsite一次）：','']
    atoms=readcsv(OUT/(stem+'-atom-concentration.csv'));lines+=table(['原子（0起）','Z','涉及元素数','绝对误差之和','误差平方和'],[[e['atom_0based'],e['atomic_number'],e['selected_entries_touching_atom'],float(e['sum_abs_matrix_error']),float(e['sum_squared_matrix_error'])] for e in atoms[:10]])
    lines+=['','按选中误差绝对值之和最大的轨道块：',''];blocks=readcsv(OUT/(stem+'-orbital-block-concentration.csv'))
    lines+=table(['onsite','元素/通道i','元素/通道j','选中数','绝对误差之和','平方和'],[[e['onsite'],e['Z_row']+'/'+e['channel_row'],e['Z_col']+'/'+e['channel_col'],e['selected_count'],float(e['sum_abs_error']),float(e['sum_squared_error'])] for e in blocks[:12]])
    lines+=['',f'完整表：[{stem}-top-elements.csv]({stem}-top-elements.csv)、[{stem}-atom-concentration.csv]({stem}-atom-concentration.csv)、[{stem}-orbital-block-concentration.csv]({stem}-orbital-block-concentration.csv)。','']
(OUT/'results.md').write_text('\n'.join(lines)+'\n');print('diagnostic report complete')
