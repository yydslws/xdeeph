from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
OUT=Path(__file__).parent

def label(run):
    if 'default128' in run:return 'G128'
    return ('G' if 'gaussian' in run else 'B')+run.split('-n')[-1].removesuffix('-long')
def table(headers,data):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(v) for v in r)+' |' for r in data]
def main():
    lines=['# fp64 机制诊断（2026-10-09）','','所有新推理：N3、fp64、batch_size=1、JAX_ENABLE_X64=1；每个状态只推理一次。第 1、2、5 项均为 CPU 分析。原结果与 HANDOFF 只读，验证见 preservation-check.json。所有输出均保留在本独立实验目录。','','## 1. 分区 DTR','','沿用原始四个结构、两个切向方向及六个有符号弦长步长。DTR 是八个 R/(response+1e-12) 的算术平均；R 为固定中心的三次拟合残差 Frobenius 范数。分区只含 canonical、有效矩阵元。near-target 定义为图中任一端连接目标原子的边，含目标 onsite；target-heterobond 仅含连接目标的 Cr–I / Br–Ni。near-target 与 hopping 重叠，不能相加。','','原全分区 DTR 重算相对误差最大 %.3g，互斥分区残差平方可加性相对误差最大 %.3g。'%(read(OUT/'cpu-acceptance.json')['official_full_DTR_max_relative_error'],read(OUT/'cpu-acceptance.json')['R_squared_partition_max_relative_error']),'']
    a=rows(OUT/'partition-models.csv');data=[]
    for mat in ('CrI3','NiBr2'):
        for run in dict.fromkeys(r['run_id'] for r in a if r['material']==mat):
            p={r['partition']:r for r in a if r['run_id']==run and r['material']==mat};data.append([mat,label(run),'long' if run.endswith('-long') else 'short',*[f'{float(p[k]["DTR"]):.7g}' for k in ('full_canonical','onsite','hopping','near-target','target-heterobond')]])
    lines+=table(['材料','模型','budget','full','onsite','hopping','near-target','目标异种边'],data)
    pairs=rows(OUT/'partition-pairs.csv');data=[]
    for mat in ('CrI3','NiBr2'):
        for run in dict.fromkeys(r['pair'] for r in pairs if r['material']==mat):
            p={r['partition']:r for r in pairs if r['pair']==run and r['material']==mat};data.append([mat,label(run),f'{float(p["full_canonical"]["DTR_change_pct"]):+.2f}%',*[f'{100*float(p[k]["share_of_full_delta_R_squared"]):+.2f}%' for k in ('onsite','hopping','target-heterobond')]])
    lines+=['','归因列以八方向平均 R² 的 long−short 增量为分母，允许负贡献和超过 100%；这是原始残差增量的分解，不能解释为 DTR 的线性相加。NiBr2 B16 总残差下降，该行是下降量的分解。','']+table(['材料','配对','full DTR 变化','onsite ΔR² 占比','hopping ΔR² 占比','目标异种边 ΔR² 占比'],data)
    lines+=['','CrI3 六组残差增量均集中在 hopping；目标 Cr–I 边只解释其中部分。NiBr2 上升的五组有四组主要来自 hopping，B20 主要来自 onsite；目标 Br–Ni 边没有一致的上升贡献。完整方向、分区、响应归一化数据见 partition-directions.csv、partition-models.csv、partition-pairs.csv。','','## 2. 输入量化','','实际步长用已保存 float32 球坐标转为 float64 Cartesian 后，计算相对未变 zero 磁矩的有符号弦长；不是直接采用旧 manifest 中由混合精度运算得到的 actual_delta。依然固定 H(0)，分别用名义和实际步长拟合。该一维校正不校正偏离大圆方向的误差。','','光滑合成三次函数取 f(u)=u+0.3u²+0.1u³，u=s/max|s|；在实际量化后的 u 上取值，以名义 u 拟合，得到纯量化 DTR；以实际 u 拟合应回到数值零。另以模型名义三次拟合系数 C 构造光滑 surrogate，计算 ||P(D_actual−D_nominal)C|| / ||D_actual C||。对这个明确指定的 surrogate，上界为 ||P(D_actual−D_nominal)||₂ ||C||_F / ||D_actual C||_F。P 是名义三次设计矩阵的正交残差投影。没有导数限制时，不存在适用于任意光滑函数的有限通用 DTR 上界。','']
    q=rows(OUT/'quantization-models.csv');lines+=table(['模型','budget','名义 DTR','实际 DTR','变化','单位合成三次 DTR','模型校准三次量化 DTR','校准三次上界'],[[label(r['run_id']),'long' if r['run_id'].endswith('-long') else 'short',f'{float(r["DTR_nominal"]):.7g}',f'{float(r["DTR_actual"]):.7g}',f'{100*(float(r["DTR_actual"])/float(r["DTR_nominal"])-1):+.2f}%',f'{float(r["synthetic_unit_cubic_DTR"]):.7g}',f'{float(r["calibrated_cubic_quantization_DTR"]):.7g}',f'{float(r["calibrated_cubic_bound"]):.7g}'] for r in q])
    lines+=['','## 3. A2 步长缩放','','四个模型各五档 λ=0.25/0.5/1/2/4；全部 1,680 个已准备状态单次推理，包括不纳入 DTR 的径向和重复 zero 状态。DTR 和 R 分别为八方向的算术平均；R 是未归一化拟合残差范数。全五档用 log(metric)=p log(λ)+c 拟合；不是有限步长的渐近阶数证明。逐方向和相邻档斜率同时保留。','']
    slopes=rows(OUT/'scaling-slopes.csv');lines+=table(['材料','模型','budget','DTR 斜率','log DTR 拟合 R²','R 斜率','log R 拟合 R²'],[[r['material'],label(r['run_id']),'long' if r['run_id'].endswith('-long') else 'short',*[f'{float(r[k]):.6g}' for k in ('DTR_slope','DTR_log_fit_R_squared','R_slope','R_log_fit_R_squared')]]for r in slopes]);lines+=['','![DTR and R log-log](scaling-loglog.png)','','## 4. 垂直穿越扫描','','沿 NiBr2 G96-long / 256 第一条大圆，m(θ)=|m|(r cosθ+t sinθ)，键向量 b=pos[j]+R@lattice−pos[i]。精确根解 (r·b)cosθ+(t·b)sinθ=0。每条边两个根，各 101 个 ±1°/0.02° 状态和 101 个 ±0.01°/0.0002° 状态，合计 1,616 次单状态预测。输入保留原 float32 磁矩序列化，数学根与实际序列化角度分别记录。','']
    crossing=read(OUT/'crossing/manifest.json');lines+=table(['边','类型','原子 i,j','θ* 1 (deg)','θ* 2 (deg)'],[[r['edge'],r['kind'],f'{r["atom_i"]},{r["atom_j"]}',*[f'{t:.12f}'for t in r['theta_stars_deg']]]for r in crossing['edges']])
    lines+=['','Br–Br 对照为旧坐标诊断中高频 excess 最大的 Br–Br 边；非目标 Br–Ni 对照为按图索引选取的第一条 canonical、两端均非目标的 Br–Ni 边。','','矩阵元曲线选细扫描二阶导数最大四个元素、实部变化最大元素和元素 [0,0]（去重）；全部元素参与范数统计。实部与虚部均画出。差分本身与按实际角度间隔归一化的一、二阶导数分别保留。左右独立三次拟合，在 10/25/50 点半窗上外推到 θ*，记录数值 jump 和斜率 jump，见 crossing/piecewise-fit.csv；结果不能从单个差分尖峰直接判定折点。无重复推理，未估计重复噪声。','']
    for r in crossing['edges']:
        for root in (0,1):lines.append(f'![edge {r["edge"]}, root {root}](crossing/edge-{r["edge"]}-root-{root}.png)')
    lines+=['','## 5. 坐标诊断中的垂直统计','','沿用旧诊断选出的 22 个尖峰和全部 720 个边/角度观测；阈值条件是 |夹角−90°|≤1°/2°/5°。仅描述计数与基线比例。','']
    p=rows(OUT/'perpendicular-counts.csv');lines+=table(['参考方向','阈值','尖峰计数','尖峰比例','全角度计数','基线比例'],[[r['reference'],r['threshold_deg']+'°',f'{r["spike_perpendicular_count"]}/{r["spike_count"]}',f'{100*float(r["spike_proportion"]):.2f}%',f'{r["all_perpendicular_count"]}/{r["all_angle_count"]}',f'{100*float(r["baseline_proportion"]):.2f}%']for r in p])
    (OUT/'results.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
