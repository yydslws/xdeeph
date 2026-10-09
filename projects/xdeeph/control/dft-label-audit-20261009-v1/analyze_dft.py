"""DFT-only audit: no model or prediction sources read by this script."""
from audit_support import *
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=plan();D=OUT/'dft';records=P['all_structures'];ix={r['structure_id']:r['source_index'] for r in records};targets=['129','243','470','181'];colors=['#d62728','#ff7f0e','#2ca02c','#9467bd']
with np.load(D/'eigenvalues.npz') as z:
    values=z['eigenvalues'];assert list(z['structures'])==[r['structure_id'] for r in records];assert values.dtype==np.float64 and values.shape==(500,16,936)
parts={name:values[:,:,lo:hi].sum(axis=2).mean(axis=1) for name,lo,hi in [('semicore',0,72),('Br4s',72,108),('valence',108,288)]}
madstats={};flags={};allout=set()
for name in ['semicore','valence']:
    v=parts[name];median=float(np.median(v));mad=float(np.median(abs(v-median)));assert mad>0
    scores=abs(v-median)/mad;ff=scores>5;flags[name]=ff;allout.update(r['structure_id'] for r,f in zip(records,ff) if f)
    madstats[name]=dict(median=median,MAD=mad,threshold=5*mad,count=int(ff.sum()),train_validate_test_counts=dict(Counter(r['partition'] for r,f in zip(records,ff) if f)))
rows=[];outrows=[]
for i,r in enumerate(records):
    rr=dict(structure_id=r['structure_id'],partition=r['partition'],DFT_semicore_sum=float(parts['semicore'][i]),DFT_Br4s_sum=float(parts['Br4s'][i]),DFT_valence_sum=float(parts['valence'][i]),semicore_signed_deviation_from_median=float(parts['semicore'][i]-madstats['semicore']['median']),semicore_abs_MAD_score=float(abs(parts['semicore'][i]-madstats['semicore']['median'])/madstats['semicore']['MAD']),valence_signed_deviation_from_median=float(parts['valence'][i]-madstats['valence']['median']),valence_abs_MAD_score=float(abs(parts['valence'][i]-madstats['valence']['median'])/madstats['valence']['MAD']),semicore_outlier=bool(flags['semicore'][i]),valence_outlier=bool(flags['valence'][i]),either_outlier=r['structure_id'] in allout,DFT_filling288_gap=float(values[i,:,288].min()-values[i,:,287].max()),energy_unit=UNIT)
    rows.append(rr)
    if rr['either_outlier']:outrows.append(rr)
write(D/'band-energy-all500.csv',rows);write(D/'DFT-outliers.csv',outrows)
save(D/'DFT-outlier-definition.json',dict(energy_unit=UNIT,baseline_population=500,definition='absolute deviation from global500 median >5*unscaledMAD for semicore OR valence; MAD=median(abs(value-median)); no1.4826 scaling; single pass; no prediction used',statistics=madstats,outlier_ids=sorted(allout,key=int),partition_counts=dict(Counter(r['partition'] for r in outrows)),DFT_all_gaps_positive=all(r['DFT_filling288_gap']>0 for r in rows)))
print('DFT outliers',len(allout),dict(Counter(r['partition'] for r in outrows)),sorted(allout,key=int),flush=True)

with np.load(D/'onsite-diagonals.npz') as z:diagonal=z['values']
channels=['3s (index0)','3p (index3)','3p (index4)','3p (index5)'];plots=[]
for oi,o in enumerate([0,3,4,5]):
    for spin in range(2):
        fig,axes=plt.subplots(3,3,figsize=(13,10))
        for a,ax in enumerate(axes.ravel()):
            v=diagonal[:,a,oi,spin];median=np.median(v);std=np.std(v,ddof=1)
            ax.hist(v,bins=65,color='#9aa7b4',alpha=.8,log=True)
            ax.axvline(median,color='black',linestyle='--',linewidth=1,label='median')
            for sid,col in zip(targets,colors):
                val=diagonal[ix[sid],a,oi,spin];ax.axvline(val,color=col,linewidth=1.3,label=f'{sid} ({(val-median)/std:+.2f} std)')
            ax.set_title(f'Ni {a} / {channels[oi]} / spin {spin}',fontsize=10);ax.set_xlabel('DFT onsite diagonal');ax.set_ylabel('Count (log)');ax.legend(fontsize=7);ax.grid(alpha=.2)
        fig.suptitle('All 500 structures; vertical lines mark retained structure IDs',fontsize=13);fig.tight_layout(rect=(0,0,1,.97))
        name=f'onsite-index{o}-spin{spin}-distribution.png';fig.savefig(D/name,dpi=150);plt.close(fig);plots.append(name)
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for ax,name in zip(axes,['semicore','valence']):
    v=parts[name];med=madstats[name]['median'];mad=madstats[name]['MAD'];signed=(v-med)/mad;ax.hist(signed,bins=80,log=True,color='#9aa7b4')
    ax.axvspan(-5,5,color='#bbddbb',alpha=.25);ax.axvline(-5,color='black',linestyle='--');ax.axvline(5,color='black',linestyle='--')
    for sid,col in zip(targets,colors):ax.axvline(signed[ix[sid]],color=col,label=f'{sid}: {signed[ix[sid]]:+.2f} MAD')
    ax.set_title(name+' DFT band-energy sum');ax.set_xlabel('(E - median) / unscaled MAD');ax.set_ylabel('Count (log)');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(D/'band-energy-MAD-distributions.png',dpi=180);plt.close(fig)

zrows=readcsv(D/'onsite-target-deviations.csv')
summary=[]
for sid in targets:
    selected=[r for r in zrows if r['structure_id']==sid];worst=max(selected,key=lambda r:abs(float(r['deviation_in_std'])))
    summary.append(dict(structure_id=sid,maximum_abs_onsite_std_score=abs(float(worst['deviation_in_std'])),worst_Ni_atom=worst['Ni_atom_0based'],worst_spatial_index=worst['spatial_index'],worst_spin=worst['spin'],worst_signed_std_score=float(worst['deviation_in_std']),onsite_channels_abs_std_gt5=sum(abs(float(r['deviation_in_std']))>5 for r in selected)))
save(D/'target-summary.json',summary)
lines=['# NiBr2 全500结构的DFT标签审计','','单位：**'+UNIT+'**。本项只读取DFT标签、overlap、几何、磁矩和保存split，不读取模型预测；复用的120个能谱也是独立DFT标签广义本征值。另380个结构只用CPU计算。原标签未改写。','','## Ni onsite 3s/3p对角元','','固定空间索引0、3–5，各Ni原子、各空间轨道、两个自旋分量单独统计，500结构各一值。z=(对角元−该通道500结构中位数)/样本标准差(ddof=1)。此处标准差使用全部500结构，没有先去掉离群点；大异常会抬高标准差。Ni3s/3p是按用户指定空间索引命名。对角元虚部最大值见geometry-overlap-invariance.json。','']
lines+=table(['结构','最大abs(z)','对应Ni原子（0起）','空间索引','自旋','有符号z','abs(z)>5的通道数'],[[r['structure_id'],r['maximum_abs_onsite_std_score'],r['worst_Ni_atom'],r['worst_spatial_index'],r['worst_spin'],r['worst_signed_std_score'],r['onsite_channels_abs_std_gt5']] for r in summary])
lines+=['','完整288个目标结构通道的数值、偏离中位数及标准差倍数见 [onsite-target-deviations.csv](onsite-target-deviations.csv)；全部36000个原始通道值见 [onsite-all500.csv](onsite-all500.csv)。','']
for name in plots:lines += [f'![{name}]({name})','']
lines+=['## 4×4 DFT标签能带和','','每个结构使用原标签H和S，16个k点等权；半芯态为排序能带1–72，价带109–288。MAD=median(abs(E−median(E)))，严格使用原始MAD、不乘1.4826；阈值abs(E−中位数)>5MAD。离群集合为两个区间判据的并集，只判定一次，不迭代扩大剔除集。','']
lines+=table(['区间','500结构中位数','原始MAD','5MAD阈值','离群结构数','train/validate/test'],[[name,v['median'],v['MAD'],v['threshold'],v['count'],str(v['train_validate_test_counts'])] for name,v in madstats.items()])
lines+=['','![band energy MAD](band-energy-MAD-distributions.png)','','全部DFT离群结构及原split归属：','']
lines+=table(['结构','划分','半芯态和','半芯态absMAD倍数','价带和','价带absMAD倍数','触发区间'],[[r['structure_id'],r['partition'],r['DFT_semicore_sum'],r['semicore_abs_MAD_score'],r['DFT_valence_sum'],r['valence_abs_MAD_score'],('半芯态 ' if r['semicore_outlier'] else '')+('价带' if r['valence_outlier'] else '')] for r in sorted(outrows,key=lambda r:int(r['structure_id']))])
lines+=['','129、243、470、181的DFT标签能带统计：','']
lines+=table(['结构','半芯态和','半芯态absMAD倍数','价带和','价带absMAD倍数','DFT离群'],[[r['structure_id'],r['DFT_semicore_sum'],r['semicore_abs_MAD_score'],r['DFT_valence_sum'],r['valence_abs_MAD_score'],r['either_outlier']] for sid in targets for r in rows if r['structure_id']==sid])
lines+=['','[完整500结构能带和](band-energy-all500.csv)、[离群清单](DFT-outliers.csv)。离群是DFT标签数据层面的分布异常，说明模型共有的大误差不能仅归因于模型容量；它不能单独证明DFT计算错误或标签损坏。要确认错误标签需原始SCF收敛、赝势、能量参考和磁约束记录；本缓存未提供这些记录，未补造。']
(D/'results.md').write_text('\n'.join(lines)+'\n')

mag=load(OUT/'magnetic-summary.json');mrows=readcsv(OUT/'magnetic-129-181-265.csv')
lines=['# 129、181、265磁构型与300训练结构比较','','原子固定编号，磁矩保留标签原值；按Cartesian方向夹角计算，不作整体自旋旋转对齐。最近构型定义为9个Ni平均夹角最小；所报最大夹角来自同一个最近构型，另列minimax定义供核对。模长分位数为该Ni原子在全部300训练结构中的经验百分位（midrank）。','']
lines+=table(['目标','最近训练构型','平均夹角°','同构型最大夹角°','minimax训练构型','minimax最大夹角°','Ni模长超出训练范围数'],[[r['structure_id'],r['nearest_training_structure'],r['nearest_mean_angle_deg'],r['same_nearest_config_max_angle_deg'],r['minimax_training_structure'],r['minimax_max_angle_deg'],r['Ni_magnitude_outside_training_minmax_count']] for r in mag['results']])
for sid in ['129','181','265']:
    lines+=['','## 结构'+sid,'']+table(['Ni原子（0起）','模长','训练百分位%','训练min','训练P05','训练中位数','训练P95','训练max','到最近完整构型角度°'],[[r['Ni_atom_0based']]+[float(r[k]) for k in ['magnitude','training_percentile_rank','training_min','training_p05','training_median','training_p95','training_max','angle_to_nearest_mean_config_deg']] for r in mrows if r['structure_id']==sid])
lines+=['','完整逐原子分位数和逐训练构型角度见 [magnetic-129-181-265.csv](magnetic-129-181-265.csv)、[magnetic-config-vs-all300-training.csv](magnetic-config-vs-all300-training.csv)。']
(OUT/'magnetic-results.md').write_text('\n'.join(lines)+'\n')
