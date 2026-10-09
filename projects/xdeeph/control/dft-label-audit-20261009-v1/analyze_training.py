from audit_support import *
import numpy as np
P=plan();dest=OUT/'training';dest.mkdir();definition=load(OUT/'dft/DFT-outlier-definition.json');outliers=set(definition['outlier_ids']);dftrows={r['structure_id']:r for r in readcsv(OUT/'dft/band-energy-all500.csv')}
with np.load(OUT/'dft/eigenvalues.npz') as z:dft={str(s):v for s,v in zip(z['structures'],z['eigenvalues'])}
rows=[];large=[];summaries=[]
for m in P['models']:
    folder=Path(m['directory']);runtime=load(folder/'runtime.json');assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
    with np.load(folder/'eigenvalues.npz') as z:
        ids=list(map(str,z['structures']));p=z['eigenvalues'];assert len(ids)==300 and set(ids)==set(map(str,load(P['split'])['train']))
    diff=p-np.array([dft[s] for s in ids]);part=np.array([diff[:,:,lo:hi].sum(axis=2).mean(axis=1) for lo,hi in [(0,72),(72,108),(108,288)]]).T;total=part.sum(axis=1)
    for i,s in enumerate(ids):
        rr=dict(label=m['label'],run_id=m['run_id'],structure_id=s,partition='train',error_type='拟合误差',delta_E=float(total[i]),absolute_delta_E=float(abs(total[i])),Ni_semicore_error=float(part[i,0]),Br4s_error=float(part[i,1]),valence_error=float(part[i,2]),DFT_outlier=s in outliers,DFT_semicore_abs_MAD_score=float(dftrows[s]['semicore_abs_MAD_score']),DFT_valence_abs_MAD_score=float(dftrows[s]['valence_abs_MAD_score']),absolute_energy_error_gt5=bool(abs(total[i])>5),energy_unit=UNIT)
        rows.append(rr)
        if rr['absolute_energy_error_gt5']:large.append(rr)
    av=abs(total);worst=np.argsort(-av);flagged=[r for r in large if r['run_id']==m['run_id']]
    summaries.append(dict(label=m['label'],run_id=m['run_id'],training_structures=300,new_predictions=280,reused_predictions=20,median_absolute_error=float(np.median(av)),P90_absolute_error=float(np.quantile(av,.9)),maximum_absolute_error=float(av.max()),structures_above5=len(flagged),above5_also_DFT_outliers=sum(r['DFT_outlier'] for r in flagged),top5=','.join(ids[i] for i in worst[:5]),energy_unit=UNIT))
write(dest/'all300-fitting-errors.csv',rows);write(dest/'training-errors-above5.csv',large,fields=list(rows[0]));save(dest/'summary.json',summaries)
lines=['# G96 short/long 全300训练结构拟合能量误差','','单位：**'+UNIT+'**。每模型复用之前20个训练结构的预测，另280个训练结构用CPU N3 fp64、batch_size=1、float64磁矩输入推理一次。原模型和split不变，填充288、4×4等权网格、原标签overlap S；全部为拟合误差。阈值是abs(E预测−EDFT)>5，等价于本任务所称超过5 eV的筛选，但按原始单位报告。','']
lines+=table(['模型','结构数','abs误差中位','P90','最大','超过5的结构数','其中DFT离群数','最差5名'],[[r['label'],300,r['median_absolute_error'],r['P90_absolute_error'],r['maximum_absolute_error'],r['structures_above5'],r['above5_also_DFT_outliers'],r['top5']] for r in summaries])
if large:
    lines+=['','全部超过5的训练结构及DFT独立离群判定：','']+table(['模型','结构','有符号ΔE','absΔE','半芯态误差','Br4s误差','价带误差','DFT离群','DFT半芯态MAD倍数','DFT价带MAD倍数'],[[r['label'],r['structure_id'],r['delta_E'],r['absolute_delta_E'],r['Ni_semicore_error'],r['Br4s_error'],r['valence_error'],r['DFT_outlier'],r['DFT_semicore_abs_MAD_score'],r['DFT_valence_abs_MAD_score']] for r in sorted(large,key=lambda r:(r['label'],-r['absolute_delta_E']))])
else:lines+=['','两个模型的全部300训练结构均无abs能量误差>5的结构。']
lines+=['','[完整300×2结果](all300-fitting-errors.csv)、[超过5的完整清单](training-errors-above5.csv)。']
(dest/'results.md').write_text('\n'.join(lines)+'\n')
print('training analysis',summaries,flush=True)
