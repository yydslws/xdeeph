import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import json,csv,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
E=Path(__file__).resolve().parents[1];R=E.parents[1];C=E/'control'
def read(n):
 with (E/n).open() as f:return list(csv.DictReader(f))
def table(cols,rows):return '|'+ '|'.join(cols)+'|\n|'+ '|'.join(['---']*len(cols))+'|\n'+'\n'.join('|'+ '|'.join(map(str,row))+'|' for row in rows)+'\n'
def f(x):return f'{float(x):.4f}'
def main():
 complete=json.loads((C/'analysis-completion.json').read_text());assert complete['done'];sl=read('shell-slopes.csv');vr=read('shell-variance.csv');jr=read('shell-J-ratios.csv');co=read('common-level-shift.csv');ve=json.loads((E/'verdicts.json').read_text());geo=json.loads((C/'geometry-checks.json').read_text());gate=json.loads((C/'gate.json').read_text());models=list(dict.fromkeys(r['model'] for r in sl))
 # Required single figure: all magnetic models, one line each, two split panels.
 fig,axs=plt.subplots(1,2,figsize=(13,5.3),sharey=True)
 for ax,split in zip(axs,['train','validate']):
  for i,name in enumerate(models):
   rows=[r for r in sl if r['model']==name and r['split']==split and r['channel']=='magnetic'];x=np.array([float(r['eigenvalue']) for r in rows]);y=np.array([float(r['slope']) for r in rows]);lo=np.array([float(r['slope_low']) for r in rows]);hi=np.array([float(r['slope_high']) for r in rows])
   ax.errorbar(x,y,yerr=[y-lo,hi-y],marker='s' if name.startswith('Cr') else 'o',ls='--' if name.startswith('Cr') else '-',capsize=3,label=name.replace('NiBr2-','Ni ').replace('CrI3-','Cr '),lw=1.2,ms=4,alpha=.9)
  ax.axhline(1,color='black',lw=1,ls=':');ax.axhspan(.6,.85,color='grey',alpha=.08);ax.set_title('Training' if split=='train' else 'Validation');ax.set_xlabel('Laplacian eigenvalue');ax.set_xticks([0,2,4,6,9]);ax.grid(alpha=.2)
 axs[0].set_ylabel('Model / DFT OLS slope (paired 95% CI)');axs[1].legend(fontsize=7,loc='best');fig.tight_layout();fig.savefig(E/'shell-slopes.png',dpi=200);fig.savefig(E/'shell-slopes.pdf');plt.close(fig)
 nuni=sum(v['verdict']=='均匀打折' for v in ve if v['model'].startswith('Ni'));mix=sum(v['verdict']=='混合' for v in ve if v['model'].startswith('Ni'));cr=[v for v in ve if v['model'].startswith('Cr')]
 text=f'按固定规则，NiBr2 六模型的训练/验证共12项中，{nuni}项为“均匀打折”、{mix}项为“混合”，没有“全局主导”或“局域主导”；CrI3 训练为“{cr[0]["verdict"]}”、验证为“{cr[1]["verdict"]}”。NiBr2 的缺失同时出现在全局和局域壳层，不能归结为仅丢失全局平移；但 J 对全局平移特别敏感：G96-long seed42 训练集只修 q=0 即补回 {100*ve[0]["q0_gap_recovered_fraction"]:.2f}% 的 J 缺口。未完成项为 NiBr2 验证集的模型 Br p 斜率，以及全部验证集和 CrI3 训练集的逐壳层 J；原因是现有小结果没有对应的逐原子模型配体标签或占据敏感度/基线能量，本次未重新推理或用别的 split 替代。\n\n'
 text+='预声明在分析前固定，用户对配体子晶格 Fourier 的补充也在开跑前写入；判读阈值之后未修改。仅 CPU，无训练、无重新推理、无 test 读取。7模型 × train/validate 的磁性通道均完成；每项2000次按结构配对bootstrap，seed=20261031，含截距OLS。逐项判读见 verdicts.json。\n\n'
 # Table 1: no repeated identical DFT spectra across Ni models; verify equality.
 vrows=[]
 for material in ['NiBr2','CrI3']:
  model=next(m for m in models if m.startswith(material))
  for split in ['train','validate']:
   for channel in ['magnetic','ligand']:
    a=[r for r in vr if r['model']==model and r['split']==split and r['channel']==channel]
    for m in [n for n in models if n.startswith(material)]:
     b=[r for r in vr if r['model']==m and r['split']==split and r['channel']==channel];assert np.allclose([float(r['fraction']) for r in a],[float(r['fraction']) for r in b],atol=1e-8)
    spec='；'.join(r['shell']+f' (λ={float(r["eigenvalue"]):g}): {100*float(r["fraction"]):.6f}%' for r in a)
    center='；'.join(r['shell']+f': {100*float(r["ensemble_centered_fraction"]):.3f}%' for r in a)
    vrows.append([material,split,channel,spec,center])
 text+='**表1：DFT 各壳层平方范数占比。** 同材料各模型使用相同DFT和split。主列严格用 Σ||P_k f||²/Σ||f||²；NiBr2 未去均值，其绝对 onsite 能级约 −9.69/−6.52，因而静态常数使 q=0 范数接近100%。附列仅为帮助观察构型间起伏：扣各原子在该split的总体均值后重算份额，不用于改变主分析或判读。CrI3 主列已去几何/原子组均值。\n\n'
 text+=table(['材料','split','通道','预声明范数占比','附：去各原子总体均值后的占比'],vrows)+'\n'
 srows=[]
 for name in models:
  for split in ['train','validate']:
   for channel in ['magnetic','ligand','ligand_uniform']:
    a=[r for r in sl if r['model']==name and r['split']==split and r['channel']==channel]
    if not a:continue
    cells=[r['shell']+': '+ (f(r['slope'])+' ['+f(r['slope_low'])+', '+f(r['slope_high'])+']; R²='+f(r['R2']) if r['status']=='ok' else '缺失模型Br p记录') for r in a]
    verdict=next(v['verdict'] for v in ve if v['model']==name and v['split']==split) if channel=='magnetic' else '仅报告'
    srows.append([name,split,channel,'<br>'.join(cells),verdict])
 text+='**表2：模型对DFT的逐壳层含截距OLS。** 区间为结构配对bootstrap 95%区间；壳层内投影回原子空间后拼接，避免简并本征向量任意选基影响。配体按各子晶格同q投影后拼接；ligand_uniform是所有配体共同均匀分量，另于含子晶格相对偏移的Γ组。完整R²区间、截距在 shell-slopes.csv。\n\n'
 text+=table(['模型','split','通道','各壳层：斜率 [95% CI]；R²','固定规则判读'],srows)+'\n'
 jrows=[]
 for name in models:
  for split in ['train','validate']:
   for channel in ['magnetic','ligand']:
    a=[r for r in jr if r['model']==name and r['split']==split and r['channel']==channel]
    if a:jrows.append([name,split,channel,f(a[0]['baseline']),'<br>'.join(r['shell']+': '+f(r['ratio'])+f'（补回 {100*float(r["gap_recovered_fraction"]):.2f}%）' for r in a)])
    elif channel=='magnetic':jrows.append([name,split,channel,'—','未保存所需逐原子占据敏感度'+('/训练集模型基线带能量' if name.startswith('Cr') and split=='train' else '')])
 text+=f'**表3：逐壳层替换后的带能量 J/DFT。** 已先通过历史复现门槛：基线 {gate["baseline"]:.6f} → 全部Ni平移壳层一阶替换 {gate["all_shells_first_order"]:.6f}；历史精确对角化 {gate["historical_exact"]:.6f}，差 {gate["first_order_vs_exact"]:.8f}。模型级常数 cS 与历史交叉拟合基线一致，所有结构共用常数，不扣逐结构全局规范。逐壳层校正 ΔE=−Σ_i n_i (P_k residual)_i；其余模型H误差保持不动，校正后的带能量重新按历史Huber回归J13。补回比例=(新比值−基线)/(1−基线)；各壳层重新回归的补回比例因Huber权重变化不要求严格相加。Br行单独替换Br壳层，没有同时替换Ni。\n\n'
 text+=table(['模型','split','替换通道','基线 J/DFT','各壳层替换 J/DFT（补回缺口）'],jrows)+'\n'
 text+='**第8步：DFT 配体是否同步移动。** q=0 使用每结构的每原子平均值，消除磁性/配体原子数不同带来的√N归一化差异。CrI3先按该split内几何/原子去均值。支持门槛独立于主判读。\n\n'
 crows=[]
 for material in ['NiBr2','CrI3']:
  name=next(m for m in models if m.startswith(material))
  for split in ['train','validate']:
   a=next(r for r in co if r['model']==name and r['split']==split);crows.append([material,split,f(a['correlation']),f(a['ligand_over_magnetic_slope']),a['verdict']])
 text+=table(['材料','split','Pearson r','配体/磁性 q=0 OLS斜率','独立判读'],crows)+'\n模型配体均匀分量斜率与区间见表2 ligand_uniform；NiBr2验证集缺失项明确标注。\n\n'
 text+='**图、图结构与波矢核对。**\n\n![各壳层斜率](shell-slopes.png)\n\n'
 for g in geo:
  text+=f'{g["material"]}：{g["magnetic_atoms"]}个磁性原子，{g["ligand_atoms"]}个配体；原胞重复{g["primitive_repeats"][0]}×{g["primitive_repeats"][1]}，磁性图每点度数{int(g["degree"][0])}，最近邻{g["nearest_A"]:.6f} Å，λ={g["shell_eigenvalues"]}，简并度={g["shell_dimensions"]}。理想化以固定Ni几何/100套Cr几何的均值识别原胞平移并投影为精确周期子晶格，Cr最大调整{g["idealization_max_displacement_A"]:.6g} Å；并未使用磁构型相关位移决定边。L平面波本征残差≤{g["plane_wave_max_residual"]:.3g}。\n\n'
 q=read('wavevector-shells.csv')
 for material in ['NiBr2','CrI3']:
  text+=material+'（q以原胞倒格矢为单位，以下波矢按模整数等价）：\n\n'
  for value in sorted(set(float(r['eigenvalue']) for r in q if r['material']==material)):
   a=[r for r in q if r['material']==material and float(r['eigenvalue'])==value];text+=f'- K{a[0]["shell"]}，λ={value:g}：'+', '.join(r['q_primitive'] for r in a)+'；'+a[0]['branch']+'。\n'
  text+='\n'
 text+='蜂窝Γ点λ=0是两子晶格同相均匀模，λ=6是反相模；三个M点各有λ=2/4两支，分支相位取决于原胞基矢约定，不能把M点两支都当均匀平移。逐q的2×2 Bloch矩阵及子晶格复特征向量保存在 wavevector-shells.csv。配体不另建图：Ni的两个Br子晶格各9原子、Cr的六个I子晶格各4原子；以1/√N_s归一化的Fourier基计算正交投影。Ni配体K0/K1/K2与磁性λ=0/6/9对应；Cr配体Γ标K0/K3、M标K1/K2，各q只计一次，避免把磁性两支当成两份配体信号。配体Γ还包含子晶格相对位移，因此另列真正均匀分量。\n\n'
 text+='**数据范围、核验与未完成项。**\n\n'
 text+='- 磁性信号与CrI3 I p逐结构读取任务1 models/，保留其模型、split、轨道/overlap定义；CrI3每次bootstrap重算几何/原子组均值。NiBr2 Br p训练信号与n_i读取 ni3d-onsite-shift/retry2 的完整小块，Ni磁性平移先与任务1逐原子核对，最大差见 control/reuse-checks.json。\n'
 text+='- NiBr2验证Br p的DFT标签由已有输入图直接提取，解码先转complex128再投影；这不是模型推理。任务1的提取器排除了Br，旧验证结果仅留能量/总体MAE，没有逐Br标签；审计单结构不能代表完整100结构，所以验证模型Br p壳层斜率留空。\n'
 text+='- 逐壳层J完成NiBr2六模型训练集，复用300结构的DFT占据敏感度。现有验证结果及CrI3训练结果没有逐原子n_i；CrI3训练也没有完整模型基线带能量。本次没有重算DFT广义本征问题或重新模型推理，故这些J项未完成，不借训练值代替验证值。\n'
 text+='- 原始信号、残差、投影矩阵、全部特征向量、bootstrap索引及拟合数组保存在 data/；完整统计分别在 shell-variance.csv、shell-slopes.csv、shell-J-ratios.csv、common-level-shift.csv。来源SHA256在control/sources-sha256.json；只写本实验目录和获授权的HANDOFF索引。\n'
 text+='- 附录任务3未启动，未修改原pilot预声明、dtype或训练流程。\n'
 (E/'report.md').write_text(text)
 print(text[:1800],flush=True)
if __name__=='__main__':main()
