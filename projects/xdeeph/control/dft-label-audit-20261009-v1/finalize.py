from audit_support import *
import numpy as np,h5py,tomllib
P=plan();definition=load(OUT/'dft/DFT-outlier-definition.json');targets=load(OUT/'dft/target-summary.json');mag=load(OUT/'magnetic-summary.json');train=load(OUT/'training/summary.json');robust=readcsv(OUT/'robust/pair-statistics-before-after.csv');corr=readcsv(OUT/'robust/Spearman-before-after.csv');selection=load(OUT/'robust/selection-definition.json');integrity=load(OUT/'source-integrity.json')
precision=[]
for m in P['models']:
    d=Path(m['directory']);cfg=tomllib.loads((d/'config.toml').read_text());runtime=load(d/'runtime.json')
    assert cfg['system']['device']=='cpu' and cfg['system']['float_type']=='fp64' and cfg['data']['dataloader']['batch_size']==1
    assert runtime['jax_enable_x64'] and all('cpu' in dev.lower() for dev in runtime['devices']) and runtime['config_sha256']==sha(d/'config.toml')
    pr=readcsv(d/'prediction-provenance.csv');assert len(pr)==280
    for r in pr:
        with h5py.File(r['path']) as h:assert h['entries'].dtype==np.complex128
    precision.append(dict(label=m['label'],CPU_devices=runtime['devices'],new_predictions=280,reused_predictions=20,N3=True,float_type='fp64',batch_size=1,output_dtype='complex128'))
import zipfile,io
with zipfile.ZipFile(P['graph']) as z:
    for i in range(280):assert np.load(io.BytesIO(z.read(f'{i}:magmom.npy')),allow_pickle=False).dtype==np.float64
save(OUT/'precision-checks.json',dict(CPU_only=True,new_inference_float64_magmom=True,models=precision,new_DFT_spectra=380,reused_DFT_spectra=120))
lines=['# NiBr2 DFT标签、全训练集拟合与稳健统计','','单位：**'+UNIT+'**。全部只用CPU，新推理沿用N3 fp64、batch_size=1、float64磁矩输入。新结果仅写入本独立目录；旧结果、模型、split、源缓存和HANDOFF哈希均未变。','','| 项目 | 完成结果 | 详细报告 |','|---|---|---|',f'| 1 DFT标签独立检查 | 全500结构的9个Ni×4个轨道×2自旋共36000个onsite对角元；全500个4×4 DFT能谱；5原始MAD并集离群{len(definition["outlier_ids"])}个，划分为{definition["partition_counts"]} | [标签分布和全部离群清单](dft/results.md) |','| 2 磁构型 | 129、181、265逐Ni模长训练分位数及最近完整训练构型平均/最大角度全部完成 | [磁矩对照](magnetic-results.md) |',f'| 3 全训练拟合 | G96-short/long各300结构；absΔE>5分别{train[0]["structures_above5"]}/{train[1]["structures_above5"]}个，DFT离群重合分别{train[0]["above5_also_DFT_outliers"]}/{train[1]["above5_also_DFT_outliers"]}个 | [全300训练结构及超阈值清单](training/results.md) |',f'| 4 稳健统计 | 保留{selection["validation_retained"]}/100 validation结构；全无序对和旧500对保留子集均报告剔除前后中位数、P90及模型MAE相关 | [12模型并列及Spearman](robust/results.md) |','','## 目标DFT onsite偏离','']
lines+=table(['结构','最大的abs标准差倍数','对应Ni原子','空间索引','自旋'],[[r['structure_id'],r['maximum_abs_onsite_std_score'],r['worst_Ni_atom'],r['worst_spatial_index'],r['worst_spin']] for r in targets])
lines+=['','## 最近训练磁构型','']+table(['结构','最近训练ID','Ni平均夹角°','同一构型最大夹角°','超出模长训练范围Ni数'],[[r['structure_id'],r['nearest_training_structure'],r['nearest_mean_angle_deg'],r['same_nearest_config_max_angle_deg'],r['Ni_magnitude_outside_training_minmax_count']] for r in mag['results']])
lines+=['','## 全无序validation结构对：剔除前后','']
models=load(P['previous_plan'])['models'];rr=[]
for m in models:
    b=next(r for r in robust if r['run_id']==m['run_id'] and r['pair_scheme']=='all_validation_pairs' and r['state']=='before');a=next(r for r in robust if r['run_id']==m['run_id'] and r['pair_scheme']=='all_validation_pairs' and r['state']=='after')
    rr.append([m['label'],float(b['formal_validation_mae'])]+[float(r[k]) for k in ['absolute_pair_error_median','absolute_pair_error_P90'] for r in [b,a]])
lines+=table(['模型','原正式validation MAE','前中位','后中位','前P90','后P90'],rr)
lines+=['','## MAE的组内Spearman','']
cr=[]
for g in ['short','long','all']:
    for metric in ['absolute_pair_error_median','absolute_pair_error_P90']:
        b=next(r for r in corr if r['pair_scheme']=='all_validation_pairs' and r['group']==g and r['y']==metric and r['state']=='before');a=next(r for r in corr if r['pair_scheme']=='all_validation_pairs' and r['group']==g and r['y']==metric and r['state']=='after')
        cr.append([g,metric,float(b['Spearman_rho']),float(a['Spearman_rho'])])
lines+=table(['组','指标','剔除前ρ','剔除后ρ'],cr)
lines+=['','MAE采用原正式矩阵validation指标，剔除仅应用于能量差统计，不重新定义MAE；short/long各6模型，全部12模型。离群来自DFT标签统计独立判据，统计离群并不自动等于计算错误。','','[保护数据核验](source-integrity.json)、[CPU与精度核验](precision-checks.json)。']
(OUT/'results.md').write_text('\n'.join(lines)+'\n')
print('FINAL DFT outliers',definition['outlier_ids'],definition['partition_counts'],flush=True)
print('FINAL target onsite',targets,flush=True)
print('FINAL train',train,flush=True)
print('FINAL correlations',cr,flush=True)
