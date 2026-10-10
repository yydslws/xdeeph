from pathlib import Path
import csv,json
from collections import defaultdict
import numpy as np
O=Path(__file__).resolve().parent
def rows(n):return list(csv.DictReader((O/n).open()))
def f(r,k):return float(r[k])
def mean(rr,k):return float(np.mean([f(r,k) for r in rr]))
def name(r):
 if 'default128' in r:return 'G128'
 return ('G' if 'gaussian' in r else 'B')+r.split('-n')[-1].replace('-long','')
def writecsv(n,rr):
 with (O/n).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
pairs=rows('layers-pairs.csv');models=rows('layers-models.csv');dirs=rows('layers-directions.csv');gm=rows('global-mode.csv');inventory=rows('data-inventory.csv');rf=rows('receptive-fields.csv');shell=json.loads((O/'layer-definitions.json').read_text());validation=json.loads((O/'validation.json').read_text());closure=json.loads((O/'contribution-check.json').read_text())
represent=[]
for r in pairs:
 if r['dataset']!='scaling4':continue
 a=next(x for x in pairs if x['dataset']=='scaling_audit' and all(x[k]==r[k] for k in ('material','pair','distance','layer')))
 formal=next(x for x in pairs if x['dataset']=='audit' and all(x[k]==r[k] for k in ('material','pair','distance','layer')))
 represent.append({k:r[k] for k in ('material','pair','distance','layer')}|{'audit_share_pct':f(a,'share_hopping_delta_pct'),'four_structure_share_pct':f(r,'share_hopping_delta_pct'),'difference_percentage_points':f(r,'share_hopping_delta_pct')-f(a,'share_hopping_delta_pct'),'audit_full_DTR_change':f(a,'full_DTR_change'),'four_structure_full_DTR_change':f(r,'full_DTR_change'),'audit_S_ratio':f(a,'S_long_short_ratio'),'four_structure_S_ratio':f(r,'S_long_short_ratio'),'original_vs_scaling_audit_DTR_change_difference':f(formal,'full_DTR_change')-f(a,'full_DTR_change')})
writecsv('representativeness.csv',represent)
worsen={(r['material'],r['pair']) for r in pairs if r['dataset']=='audit' and f(r,'full_DTR_change')>0}
lead=[]
for mat in ('CrI3','NiBr2'):
 sel=[r for r in pairs if r['dataset']=='audit' and r['material']==mat and (mat,r['pair']) in worsen and r['distance']=='hop' and r['layer']!='onsite']
 den=sum(f(r,'hopping_delta_R_squared') for r in sel if r['layer']=='0');near=sum(f(r,'delta_R_squared') for r in sel if r['layer']=='0');far=sum(f(r,'delta_R_squared') for r in sel if r['layer']!='0')
 realrows=[r for r in pairs if r['dataset']=='audit' and r['material']==mat and (mat,r['pair']) in worsen and r['distance']=='real' and r['layer']!='onsite']
 realshare={l:100*sum(f(r,'delta_R_squared') for r in realrows if r['layer']==l)/den for l in sorted(set(r['layer'] for r in realrows))}
 top=max(realshare,key=realshare.get)
 lead.append(f'{mat} 审计结构的六配对合并新增 hopping R² 有 {100*far/den:.1f}% 在跳数 ≥1，但实空间最大份额仅是壳层 {top} 的 {realshare[top]:.1f}%')
far=[r for r in gm if r['dataset']=='audit' and r['region']=='remote_hop_ge1'];ene=[f(r,'sv1_response_energy_fraction') for r in far];ex=[f(r,'sv1_explained_R_squared_fraction') for r in far]
lines=['；'.join(lead)+'。','远端响应虽近似公共标量（首模式能量 97.5%–100%），该模式在 long 模型平均仅解释 CrI3 0.21%、NiBr2 0.34% 的远端 R²，不支持新增残差主要由单一全局标量驱动，也不能排除多层、多标量归一化影响。','正式目录仅剩 48/192 个方向，借补充数据可恢复 90/192；完整四结构配对只有两组，CrI3 G160 的实空间主导层从单结构近处变成四结构较远处，NiBr2 G96 的层增量有强烈抵消，单结构结论不可靠。','','## 数据还剩多少','', '| 数据组 | 模型数 | 完整结构数 | 可用方向数 | zero+切向完整文件数 |','|---|---:|---:|---:|---:|']
for dataset in ('audit','scaling4','noise4'):
 rr=[r for r in inventory if r['dataset']==dataset];ok=[r for r in rr if r['available_directions']=='tangent_1;tangent_2'];n=len(set((r['material'],r['run_id']) for r in rr));lines.append(f'| {dataset} | {n} | {len(ok)} | {len(ok)*2} | {sum(int(r["readable_complex128_files"]) for r in rr)} |')
unique_structures=set((r['material'],r['run_id'],r['structure_id']) for r in inventory if r['available_directions']=='tangent_1;tangent_2')
lines.append(f'\n按模型和结构去重后总计 {len(unique_structures)} 个结构、{2*len(unique_structures)}/192 个正式方向；7 个模型恢复四结构，17 个模型仍只有审计结构。两个完整 short/long 配对之外，仍缺 102 个正式方向的可分析原始输出。')
lines+=['','audit 每模型总计仍有 21 份原始输出（包含径向和重复零态），本分析只需要第一零态与 12 个切向扰动；三个非审计结构的输出已删除，缺口详见 data-inventory.csv。scaling 的 5 个 λ 共 420 个输出/模型仍在，本次只读取 λ=1 六步作分层；inventory 中的读取校验覆盖 λ=1，scaling-completeness.csv 另逐文件核实全部 5 档共 1680 份输出可读且为 complex128。','noise4 来自明确 manifest 的 N3/fp64/batch1 job，五个 long 都有四结构。其他完整保留目录只按清理清单与命名协议核对；未遍历整个项目，没有发现额外完整 short/long 正式配对。','','## 主表：R² 增量和响应变化','', '开头的材料合并比例按六配对绝对 R² 增量相加后计算，受大增量模型主导，不代表每模型比例相同。\n\n每格写“该层占 hopping R² 增量的百分比 / 该层 S_long÷S_short”。每配对先对两个方向算术平均 R² 与 S；允许负占比和超过 100%。† 表示审计结构上的 full DTR 变差；所有六配对都展示，避免只选变差模型。onsite 占比也以 hopping 增量为参照，但不计入 hopping 100% 总和。距离数字是壳层编号，不是 Å。']
for mat in ('CrI3','NiBr2'):
 lines+=['',f'### {mat}','']
 runs=sorted(set(r['pair'] for r in pairs if r['dataset']=='audit' and r['material']==mat),key=name)
 lines+=['| 距离 / 层 | '+' | '.join(name(run)+('†' if (mat,run) in worsen else '') for run in runs)+' |','|---|'+'---:|'*len(runs)]
 for scheme in ('hop','real'):
  ls=sorted(set(r['layer'] for r in pairs if r['dataset']=='audit' and r['material']==mat and r['distance']==scheme),key=lambda s: (s=='onsite',int(s) if s.isdigit() else 99))
  for layer in ls:
   rr=[next(r for r in pairs if r['dataset']=='audit' and r['material']==mat and r['pair']==run and r['distance']==scheme and r['layer']==layer) for run in runs]
   lines.append('| '+scheme+' / '+layer+' | '+' | '.join(f'{f(r,"share_hopping_delta_pct"):.1f}% / {f(r,"S_long_short_ratio"):.3f}' for r in rr)+' |')
 lines+=['',f'固定实空间分界（Å，保留六位显示，计算使用 layer-definitions.json 的完整精度）：{", ".join(f"{x:.6f}" for x in shell[mat]["real_boundaries_A"])}。左闭右开，最后层包含最远边；跳数存在层：{shell[mat]["hop_nonempty_bins"]}，空层 {shell[mat]["empty_hop_bins_omitted"]} 不单列。']
onsite=[r for r in pairs if r['dataset']=='audit' and r['distance']=='hop' and r['material']=='NiBr2' and r['layer']=='onsite' and ('default128' in r['pair'] or 'bessel-n20' in r['pair'])]
lines.append('\n注意 full DTR 不等于 hopping：NiBr2 审计结构的 '+ '、'.join(name(r['pair'])+' onsite 精确贡献占 full DTR 增量 '+f"{100*f(r,'full_DTR_contribution')/f(r,'full_DTR_change'):.1f}%" for r in onsite)+'，因此 hopping 距离分层不能解释这些配对的全部变差。')
lines+=['','## 公共标量模式：远端与近端对照','', '| 材料 / 配对 | 远端首模式能量 short→long | 远端 R² 解释 short→long | 近端首模式能量 short→long | 近端 R² 解释 short→long |','|---|---:|---:|---:|---:|']
for mat,run in sorted(set((r['material'],r['pair']) for r in pairs if r['dataset']=='audit')):
 vals=[]
 for region,field in [('remote_hop_ge1','sv1_response_energy_fraction'),('remote_hop_ge1','sv1_explained_R_squared_fraction'),('near_hop0','sv1_response_energy_fraction'),('near_hop0','sv1_explained_R_squared_fraction')]:
  a=[r for r in gm if r['dataset']=='audit' and r['material']==mat and r['run_id']==run and r['region']==region];b=[r for r in gm if r['dataset']=='audit' and r['material']==mat and r['run_id']==run+'-long' and r['region']==region];vals.append(f'{100*mean(a,field):.2f}%→{100*mean(b,field):.2f}%')
 lines.append('| '+mat+' '+name(run)+' | '+' | '.join(vals)+' |')
lines+=['','SVD 用六行响应矩阵；把复数元素的实部、虚部并列以限制 α(s) 为真实公共缩放，而非复相位。第一右奇异向量投影得到 α(s)，再复用三次 fit；该一维残差平方 / 全层 R² 就是解释比例。每个跳数层和实空间壳层也都写在 global-mode.csv；α 和名义步长保留在 CSV。另外严格按 6×复数元素数矩阵做复数 SVD，能量占比、复数 α 的三次残差解释率和 α 实虚部保留在 global-mode.csv 的 complex_* 列；实标量版本排除了共同相位旋转这一自由度。高首模式能量并不自动意味着高残差解释率，更不能证明归一化 bug：正常单参数平滑响应也常近似秩一。要特别看远端相对近端、long 相对 short，以及解释的是 R² 还是仅 S²。','','## 感受野之外与噪声','']
if 'complex_sv1_response_energy_fraction' in gm[0]:
 lines+=['严格复数 6×N SVD 的远端方向平均（首模式响应能量 / 残差 R² 解释比例）：']
 for mat in ('CrI3','NiBr2'):
  for stage in ('short','long'):
   aa=[r for r in gm if r['dataset']=='audit' and r['material']==mat and r['region']=='remote_hop_ge1' and r['run_id'].endswith('-long')==(stage=='long')]
   lines.append(f"- {mat} {stage}：{100*mean(aa,'complex_sv1_response_energy_fraction'):.4f}% / {100*mean(aa,'complex_sv1_explained_R_squared_fraction'):.4f}%。")
 lines.append('')
maxhop=max(f(r,'max_edge_min_hops') for r in rf);n_out=sum(int(r['outside_hopping_edges']) for r in rf)
lines += [f'各模型配置的 num_blocks：CrI3 {sorted(set(int(r["num_blocks"]) for r in rf if r["material"]=="CrI3"))}，NiBr2 {sorted(set(int(r["num_blocks"]) for r in rf if r["material"]=="NiBr2"))}；按一个消息块传播一跳的名义范围记录在 receptive-fields.csv。全部可用结构的边最小端点跳数最大值仅 {maxhop:g}，感受野外 hopping 边共 {n_out} 条。这项直接非局域泄漏检验做不了：跳数 ≥1 仅表示不直接连接目标，仍可能有正常局域传播。', '截断相关配置分别保留 basis_rmax=7.5 Å、gaussian_basis_rmax=7.2 Å、latent_edge_cutoff=100（原配置值）、third_center_rcut=6.0 Å；这些字段用途不同，不能把基函数 rmax 直接当作总感受野半径。已有 T5 捕获显示 CrI3 G160-long 的磁性尾部 joint blocks 是 0–2（3 块），不等同于 backbone num_blocks=5；即使用 3 跳仍覆盖这些小图，故感受野外为空的结论不依赖选 3 还是 5。加密实现未做反编译，精确内部传播路径未由本次 CPU 分析证明。', 'fp64-noise-validation 的逐元素中心重复 σ 约 1.3e-13–6.8e-13；这是不同模型/结构的参考而非当前层直接实测噪声。六步响应层范数条件参考 RMS 约 sqrt(12×元素数)×6.8e-13（独立噪声假设，中心共享），这不是置信上界，也不能用逐元素 σ 直接和整个层 S 比。']
rr=[r for r in gm if r['dataset']=='audit' and r['region']=='remote_hop_ge1'];lines.append(f'远端层实际 S 范围 {min(f(r,"S") for r in rr):.3e}–{max(f(r,"S") for r in rr):.3e}，R 范围 {min(f(r,"R") for r in rr):.3e}–{max(f(r,"R") for r in rr):.3e}；明显大于 fp64 随机重复噪声量级，但因为都在感受野内，不能据此单独判为非局域泄漏。')
lines+=['','远端 S 的变化也不是统一增加：CrI3 审计结构实空间壳层 2–4 的 long/short 大致为 1.18–1.52，NiBr2 相应层约为 0.93–1.00。层残差归因看 R²，不能用这些比例或远端 DTR 比值替代。','','## 四结构代表性检查','', '| 配对 / 层 | 审计结构 R² 增量占比 | 四结构占比 | 审计结构 S 比值 | 四结构 S 比值 |','|---|---:|---:|---:|---:|']
for r in represent:
 if r['layer']=='onsite':continue
 lines.append(f'| {r["material"]} {name(r["pair"])} / {r["distance"]} {r["layer"]} | {r["audit_share_pct"]:.1f}% | {r["four_structure_share_pct"]:.1f}% | {r["audit_S_ratio"]:.3f} | {r["four_structure_S_ratio"]:.3f} |')
for mat,run in sorted(set((r['material'],r['pair']) for r in represent)):
 r=next(x for x in represent if x['material']==mat and x['pair']==run);lines.append(f'\n{mat} {name(run)} 的 full DTR 变化：审计结构 {r["audit_full_DTR_change"]:.6e}，四结构 {r["four_structure_full_DTR_change"]:.6e}。')
lines.append('\n代表性判断：CrI3 G160 的图跳数“非直连边为主”方向一致，但占比 56.4%→73.3%，实空间主导层从审计结构近处（层 0+1 共 84.4%）变成四结构的层 3（4.97–6.21 Å，56.3%）；单结构实空间结论会反转。NiBr2 G96 的图跳数 1 仍提供正增量，四结构近端为负且净 hopping 增量较小，所以出现 −502.3%/+602.3%，不能将其当作普通稳定百分比。两个配对的 full DTR 增量符号一致，距离份额却不够稳定。')
lines+=['','noise4 是另外五个 long 的四结构输出，不能构造缺失的四结构 short 配对。以下比较远端 R² 在 hopping R² 中的份额，及远端公共模式的结构稳定性：','', '| long 模型 | 审计 / 四结构远端 R² 份额 | 审计 / 四结构首模式能量 |','|---|---:|---:|']
for mat,run in sorted(set((r['material'],r['run_id']) for r in gm if r['dataset']=='noise4')):
 vals=[]
 for ds in ('audit','noise4'):
  rr=[r for r in models if r['dataset']==ds and r['material']==mat and r['run_id']==run and r['distance']=='hop' and r['layer']!='onsite'];vals.append(sum(f(r,'R_squared') for r in rr if r['layer']!='0')/sum(f(r,'R_squared') for r in rr))
 en=[mean([r for r in gm if r['dataset']==ds and r['material']==mat and r['run_id']==run and r['region']=='remote_hop_ge1'],'sv1_response_energy_fraction') for ds in ('audit','noise4')]
 lines.append(f'| {mat} {name(run)} | {100*vals[0]:.1f}% / {100*vals[1]:.1f}% | {100*en[0]:.2f}% / {100*en[1]:.2f}% |')
lines+=['','## 方法、校验和限制','',f'直接 import fp64-mechanism 的 load/fit。固定 H(0)，无常数三次拟合，以名义 s 和 u=s/max|s| 为自变量；R 为 Frobenius 残差范数，S 为六步响应范数，DTR=R/(S+1e-12)。canonical 分区直接使用 evaluation.smoothness.score.partitions，仅 shape_mask & mask 有效元素。旧值比较 {validation["comparisons"]} 项，最大相对误差 {validation["maximum_relative_error"]:.3e}，全部通过 1e-8 门槛。', '周期像视为同一原子的无向图 BFS，边跳数取两个端点的较小值。实空间对两端点（第二端加 edge_key 晶格平移）各用受晶格最小奇异值距离上界约束的整数像枚举，求相对目标的精确最小镜像距离，再取较小值；这一定义会把目标原子的周期像也归为 0 距离。材料内所有模型共用四个边界，按全部唯一可用结构的有效 hopping 元素加权五等分位设置；分界处采用右壳层，元素离散导致每结构比例不一定恰好 20%。NiBr2 的 2.571550–2.571694 Å 层很窄，但每结构有约 12.8 万元素，这是为平衡元素数切开的近简并距离组，不当作独立物理配位壳。每结构实空间壳层最少 27888 元素，跳数 2 最少 2352 元素。',f'互斥 hopping 层加 onsite 才覆盖 full：逐方向 q=R层²/(Sfull+1e-12)²，贡献=(qlong−qshort)/(DTRfull,long+DTRfull,short)，然后对共同方向算术平均。闭合最大绝对误差 {closure["maximum_absolute_error"]:.3e}。hopping 各层贡献之和本身只等于 hopping 对 full DTR 的贡献；加 onsite 后严格等于 full DTR 变化，不能漏掉 onsite。', '模型级 R、R²、S、DTR 分别取方向算术平均，平均 R² 不等于平均 R 再平方。主表 S 比值是平均 S 的比，CSV 同时保留逐方向比值的平均。每层元素数、绝对 R 与 R² 见 layers-directions.csv / layers-models.csv；远端小响应的 DTR 仅作参考。','训练预算仅已有 short/long 配对，无新训练或新推理，无提交作业。本次只写当前实验目录，未更新 HANDOFF。preservation-check.json 对原始输出、输入图、manifest、旧 CSV 和相关配置做始末 SHA256；最终 all_unchanged=true，3017 个主要保护文件始末 hash 相同；另两份诊断清单/旧 CSV 的补充 hash 也相同，合计 3019 文件。','正式目录的 24 模型只有单结构，四结构成对检查仅 CrI3 G160、NiBr2 G96；其余五个 long 四结构只能查 long 分布，不能恢复配对增量。结构太小导致无法检验感受野外响应；即使远端变化像公共标量，也不能排除局域传播、非线性或其它共模机制。要证明归一化因果需要固定统计量或修复后的对照，本次按要求不运行。']
lines += ['','可复现执行顺序：CPU 环境下运行 analyze.py、check_scaling.py、complex_modes.py、check_results.py、report.py、finalize.py；所有新结果保存在本目录。']
(O/'results.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:3]));print('WORSEN',sorted(worsen));print('REPRESENT',[(r['material'],r['pair'],r['layer'],r['audit_share_pct'],r['four_structure_share_pct']) for r in represent if r['distance']=='hop']);print('MAXHOP',maxhop)
