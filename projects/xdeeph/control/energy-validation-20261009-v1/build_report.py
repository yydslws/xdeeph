import json,sys,csv
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');sys.path.insert(0,str(C))
import analyze_energy as x
p=x.plan();OUT=Path(p['root']);DEST=OUT/'summary'

def fmt(v):return f'{v:.7g}'
def main():
    DEST.mkdir()
    curve=[];val=[];bands=[];masks=[];platforms=[]
    cross=x.a.read(C/'cpu-gpu-zero-comparison.json')
    assert len(cross)==7
    for m in p['models']:
        run=m['run_id']
        c=x.a.read(OUT/'circle'/run/'summary.json')
        curve.extend(c['results'])
        platforms.append({'label':m['label'],'run_id':run,'inference_devices':','.join(c['runtime']['devices']),'precision':'fp64','magmom_dtype':'float64','batch_size':1})
        v=x.a.read(OUT/'validation'/run/'summary.json');val.extend(v['results']);masks.extend([dict(label=m['label'],run_id=run,**r) for r in v['mask_audit']])
        bands.extend(x.a.rows(OUT/'validation'/run/'per-band-near-fermi.csv'))
    assert len(curve)==24 and len(val)==96 and len(masks)==48
    assert all(r['all_angles_gap_positive'] for r in curve)
    x.write(DEST/'curve-metrics.csv',curve);x.write(DEST/'validation-energy-vs-dft.csv',val);x.write(DEST/'validation-per-band-near-fermi.csv',bands);x.write(DEST/'loss-mask-audit.csv',masks);x.write(DEST/'curve-inference-platforms.csv',platforms)
    correlations=[]
    for sampling in ('Gamma','grid4x4'):
        for group in ('all12','short6','long6'):
            subset=[r for r in curve if r['sampling']==sampling and (group=='all12' or r['stage']==group[:-1])]
            mae=np.array([r['validation_mae'] for r in subset]);assert len(subset)==(12 if group=='all12' else 6)
            for order in (1,2):
                amp=np.array([r[f'k{order}_amplitude'] for r in subset]);pr=pearsonr(mae,amp);sr=spearmanr(mae,amp)
                correlations.append({'sampling':sampling,'group':group,'harmonic':order,'n':len(subset),'pearson_r':float(pr.statistic),'pearson_p':float(pr.pvalue),'spearman_rho':float(sr.statistic),'spearman_p':float(sr.pvalue)})
    x.write(DEST/'amplitude-mae-correlations.csv',correlations)
    aggregates=[]
    for m in p['models']:
        for sampling in ('Gamma','grid4x4'):
            subset=[r for r in val if r['run_id']==m['run_id'] and r['sampling']==sampling];assert len(subset)==4
            n=sum(r['near_fermi_selected_band_k_count'] for r in subset)
            aggregates.append({'label':m['label'],'run_id':m['run_id'],'sampling':sampling,'validation_mae':float(m['formal_row']['validation_mae']),'delta_E_mean':float(np.mean([r['delta_E'] for r in subset])),'delta_E_min':min(r['delta_E'] for r in subset),'delta_E_max':max(r['delta_E'] for r in subset),'delta_E_max_abs':max(abs(r['delta_E']) for r in subset),'delta_gap_mean':float(np.mean([r['delta_gap'] for r in subset])),'delta_gap_min':min(r['delta_gap'] for r in subset),'delta_gap_max':max(r['delta_gap'] for r in subset),'near_fermi_max_abs_deviation':max(r['near_fermi_max_abs_deviation'] for r in subset),'near_fermi_RMS_deviation':float(np.sqrt(sum(r['near_fermi_RMS_deviation']**2*r['near_fermi_selected_band_k_count'] for r in subset)/n))})
    x.write(DEST/'validation-model-summary.csv',aggregates)
    protected=x.a.read(C/'protected-energy-sources.json');assert all(x.a.file_sha256(path)==digest for path,digest in protected.items())
    training=x.a.read(C/'second-batch-cachefixed-submission.json')
    summary={'energy_unit':p['energy_unit'],'curve_metrics':curve,'curve_inference_platforms':platforms,'cpu_gpu_zero_comparison':cross,'correlations':correlations,'validation_aggregates':aggregates,'validation_rows':len(val),'per_band_rows':len(bands),'mask_audits':masks,'protected_source_files':len(protected),'protected_sources_unchanged':True,'training':training,'high_order_definition':'Legacy high RMS uses |k|>=10; also report all orders beyond k=2 using |k|>=3. 72 unique samples; closure excluded; RMS=sqrt(sum |c_k|^2), amplitudes=2|c_k|.'}
    x.save(DEST/'summary.json',summary)
    lines=['# NiBr2：12 模型 fixed-filling-288 能量诊断','','所有能量、能隙、振幅和能带误差单位均为 **原始单位（推断为 eV）**。E 为最低 288 条 spinor 本征值之和，4×4 网格使用等权平均；不乘额外自旋简并因子。这是占据态 band-energy 诊断，并非 DFT 总能量。','','新推理均为 N3 fp64、batch_size=1、JAX_ENABLE_X64=1、float64 磁矩输入；四个 validation 结构的推理与所有谱计算均使用 CPU。旧结果、源模型和 HANDOFF 的受保护文件 hash 均未变化。','','## 磁能曲线','','结构 256，第一条大圆，只旋转磁性原子 0 的方向，固定全部磁矩模长。72 个独立角度为 0° 至 355°，间隔 5°，另有完全相同的 360° 闭合输入。每个模型只有一次包含 73 个状态的曲线推理。','','c_k=FFT(E−平均值)/72；k=1、2 振幅=2|c_k|。沿用 fixed-filling-288 的高阶 RMS 定义 √Σ_|k|≥10 |c_k|²；另保存 |k|≥3 RMS 以描述 k=2 以上的全部成分。闭合点不参与均值和 Fourier。每个角度都检查 288 处间接能隙 min_k ε289−max_k ε288。','', '| 模型 | 采样 | validation MAE | k=1 振幅 | k=2 振幅 | 高阶 RMS（\|k\|≥10） | k>2 RMS | 288 能隙范围 |','|---|---|---:|---:|---:|---:|---:|---|']
    for r in curve:lines.append(f"| {r['label']} | {r['sampling']} | {fmt(r['validation_mae'])} | {fmt(r['k1_amplitude'])} | {fmt(r['k2_amplitude'])} | {fmt(r['high_absk_ge10_rms'])} | {fmt(r['higher_absk_ge3_rms'])} | {fmt(r['gap_min'])}–{fmt(r['gap_max'])} |")
    cpu_labels=', '.join(r['label'] for r in platforms if 'cpu' in r['inference_devices'].lower())
    platform_note=f"曲线推理 7 个模型使用 GPU，5 个使用 CPU（{cpu_labels}），均使用相同 N3 fp64 设置和同一份 float64 输入。对已完成的 7 个 GPU 模型，零角度与 CPU validation 256 对照的 H 最大差为 {max(r['H_max_abs_difference'] for r in cross):.5g}，单条本征值最大差为 {max(r['eigenvalue_max_abs_difference'] for r in cross):.5g}，4×4 占据态能量最大差为 {max(abs(r['occupied_E_grid4x4_difference']) for r in cross):.5g}。该检查仅覆盖零角度。见 curve-inference-platforms.csv 和 summary.json。"
    lines+=['',platform_note,'','全部 12×73×2 个模型/角度/采样检查都存在正能隙。4×4 为 (i/4,j/4,0)，i,j=0,1,2,3，Γ 是其中第一个点。','', '![12 个模型曲线](energy-curves.png)','','## 振幅与 validation MAE 的相关性','','同时列出 12 模型整体与 short/long 各 6 模型，以检查训练预算混合的影响。样本数少，p 值仅作描述性参考；不把相关性解释为因果或普适规律。','','| 采样 | 分组 | Fourier k | n | Pearson r | Pearson p | Spearman ρ | Spearman p |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in correlations:lines.append(f"| {r['sampling']} | {r['group']} | {r['harmonic']} | {r['n']} | {fmt(r['pearson_r'])} | {fmt(r['pearson_p'])} | {fmt(r['spearman_rho'])} | {fmt(r['spearman_p'])} |")
    lines+=['','## CPU 能量验证','','四个正式 validation 结构为 181、256、265、294，均验证属于每个模型保存的 validation split。预测 H 与完整 DFT 标签 H 使用同一份 cached overlap S，求解 H(k)v=εS(k)v；shape padding 按真实原子轨道数移除。能隙与占据态能量固定 n=288。','','未提供独立 DFT 费米能，故每种采样分别使用 DFT 标签在 288 处能隙的中点作为 EF 参考。±3 窗口只按 DFT 本征值选择，不随模型改变，不对预测本征值做平移。按排序后的相同能带编号配对，每条能带在窗口内的 k 点上计算最大绝对偏差和 RMS；Γ 单点时两者相等。逐带结果见 [validation-per-band-near-fermi.csv](validation-per-band-near-fermi.csv)。','','下表 RMS 对四个结构窗口内全部 band×k 点等权；最大偏差取四个结构的最大值。所有 Δ 均为预测−DFT；均值给出有符号偏差。','','| 模型 | 采样 | validation MAE | ΔE 均值 | ΔE 范围 | Δgap 均值 | Δgap 范围 | EF 附近最大偏差 | EF 附近 RMS |','|---|---|---:|---:|---|---:|---|---:|---:|']
    for r in aggregates:lines.append(f"| {r['label']} | {r['sampling']} | {fmt(r['validation_mae'])} | {fmt(r['delta_E_mean'])} | {fmt(r['delta_E_min'])}–{fmt(r['delta_E_max'])} | {fmt(r['delta_gap_mean'])} | {fmt(r['delta_gap_min'])}–{fmt(r['delta_gap_max'])} | {fmt(r['near_fermi_max_abs_deviation'])} | {fmt(r['near_fermi_RMS_deviation'])} |")
    lines+=['','### 每个结构的预测−DFT 差异','','| 模型 | 结构 | 采样 | validation MAE | DFT gap | 预测 gap | Δgap | DFT E | 预测 E | ΔE | EF 附近最大偏差 | EF 附近 RMS |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in val:lines.append(f"| {r['label']} | {r['structure_id']} | {r['sampling']} | {fmt(r['validation_mae'])} | {fmt(r['DFT_gap'])} | {fmt(r['prediction_gap'])} | {fmt(r['delta_gap'])} | {fmt(r['DFT_E'])} | {fmt(r['prediction_E'])} | {fmt(r['delta_E'])} | {fmt(r['near_fermi_max_abs_deviation'])} | {fmt(r['near_fermi_RMS_deviation'])} |")
    lines+=['','## loss mask 与完整 H','','loss mask 与 shape_mask 职责不同：shape_mask 表示真实轨道矩阵元，shape_mask & mask 表示用于 Hamiltonian loss/MAE 的矩阵元。本任务直接读取原生推理输出 hamiltonian_pred.h5 中全部真实矩阵块；谱计算不再乘 loss mask，不使用 DFT 标签填补或替换预测值。DFT 标签侧同样使用全部真实矩阵元。','','[loss-mask-audit.csv](loss-mask-audit.csv) 对 12×4 个预测记录排除数量、排除位置的预测零值数量、预测幅度、DFT 幅度、预测−DFT 偏差和保留位置误差。下述处理结论依据实际原生输出核对，避免把 MAE mask 当作谱计算的截断规则。','']
    excluded=[r for r in masks if r['loss_excluded_physical_elements']]
    if not excluded:lines.append('这四个结构没有被 loss mask 排除的真实轨道矩阵元；mask 仅排除了 padding。')
    elif all(r['excluded_prediction_zero_count']==r['loss_excluded_physical_elements'] for r in excluded):lines.append('这四个结构中，被 loss mask 排除的真实矩阵元在全部原生预测输出里均为零。完整 DFT 标签对应位置也核对为零（见 audit）；因此这部分不会引入本次预测−DFT 谱差异。谱计算保留这些零值，不用 DFT 替换预测矩阵元。')
    else:lines.append('被 loss mask 排除的真实矩阵元并未在原生预测输出中统一清零；本任务保留输出的原值。它们不参与训练 loss/正式 MAE，但参与本次完整 H 的谱与能量；具体数值差异见 audit 表。')
    lines+=['',f"受保护源文件 {len(protected)} 个 hash 校验通过。完整谱、每角度能量/能隙、Fourier 系数、逐结构/逐带误差、原始预测及 provenance 均保存在本次新增目录。谱数值校验包含 S 正定、Hermitian 配对、首态广义本征残差与 S 正交性，以及 Fourier 独立求和和 Parseval。"]
    (DEST/'results.md').write_text('\n'.join(lines)+'\n')
    plot(curve)
    print(json.dumps({'correlations':correlations,'validation_aggregates':aggregates,'mask_summary':{'physical':masks[0]['physical_matrix_elements'],'excluded':masks[0]['loss_excluded_physical_elements'],'max_excluded_prediction':max((r['excluded_prediction_max_abs'] or 0) for r in masks)},'protected_files':len(protected)},indent=2))

def plot(curve):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(C/'fonts/NotoSansCJKsc-Regular.otf')
    plt.rcParams['font.family']='Noto Sans CJK SC'
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True,constrained_layout=True)
    colors=plt.get_cmap('tab10').colors
    for ax,sampling,title in zip(axes,('Gamma','grid4x4'),('Γ','4×4 k grid')):
        for i,m in enumerate(p['models']):
            rows=x.a.rows(OUT/'circle'/m['run_id']/(sampling+'-energy.csv'))
            family=i%6;style='-' if m['formal_row']['stage']=='short' else '--'
            ax.plot([float(r['theta_deg']) for r in rows],[float(r['E_centered']) for r in rows],label=m['label'],color=colors[family],linestyle=style,lw=1.6)
        ax.set_title(title+'; structure 256; filling 288');ax.set_ylabel('E(θ) − mean E\n原始单位（推断为 eV）');ax.grid(alpha=.2);ax.legend(ncol=4,fontsize=8)
    axes[-1].set_xlabel('θ (degrees)');axes[-1].set_xlim(0,360)
    fig.savefig(DEST/'energy-curves.png',dpi=180);fig.savefig(DEST/'energy-curves.pdf');plt.close(fig)
    # The exact requested unit label is retained in metadata and report even if CJK fonts are unavailable.
    (DEST/'energy-curves-units.txt').write_text('能量单位：原始单位（推断为 eV）\n')
if __name__=='__main__':main()
