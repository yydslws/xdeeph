from audit_support import *
import itertools
import numpy as np
from scipy.stats import spearmanr
P=plan();prev=load(P['previous_plan']);dest=OUT/'robust';dest.mkdir()
definition=load(OUT/'dft/DFT-outlier-definition.json');outliers=set(definition['outlier_ids'])
oldrows=readcsv(Path(prev['root'])/'summary/per-structure-energy-errors.csv')
valid=[r['structure_id'] for r in prev['structures'] if r['partition']=='validate'];kept=[s for s in valid if s not in outliers]
assert len(kept)>=3
sampled=[r for r in readcsv(Path(prev['root'])/'sampled-pairs.csv') if r['partition']=='validate']
schemes={
 'all_validation_pairs':dict(before=list(itertools.combinations(valid,2)),after=list(itertools.combinations(kept,2))),
 'original500_pairs':dict(before=[(r['A'],r['B']) for r in sampled],after=[(r['A'],r['B']) for r in sampled if r['A'] in kept and r['B'] in kept])}
write(dest/'retained-validation-structures.csv',[dict(structure_id=s,retained=s in kept,DFT_outlier=s in outliers) for s in valid])
statrows=[];pairrows=[];correlations=[]
for m in prev['models']:
    rr=[r for r in oldrows if r['run_id']==m['run_id'] and r['partition']=='validate'];errors={r['structure_id']:float(r['delta_E']) for r in rr};assert set(errors)==set(valid)
    # Formal MAE remains the original validation matrix MAE; no replacement labels or metric redefinition.
    for scheme,sets in schemes.items():
        for state,ss in sets.items():
            v=np.array([errors[a]-errors[b] for a,b in ss]);assert len(v)>0
            statrows.append(dict(label=m['label'],run_id=m['run_id'],stage=m['formal_row']['stage'],formal_validation_mae=float(m['formal_row']['validation_mae']),pair_scheme=scheme,state=state,validation_structure_count=len(valid) if state=='before' else len(kept),pair_count=len(ss),absolute_pair_error_median=float(np.median(abs(v))),absolute_pair_error_P90=float(np.quantile(abs(v),.9)),mean_absolute_pair_error=float(abs(v).mean()),mean_signed_pair_error=float(v.mean()),max_absolute_pair_error=float(abs(v).max()),energy_unit=UNIT))
            for (a,b),val in zip(ss,v):pairrows.append(dict(label=m['label'],run_id=m['run_id'],pair_scheme=scheme,state=state,A=a,B=b,signed_pair_error=float(val),absolute_pair_error=float(abs(val)),energy_unit=UNIT))
for scheme in schemes:
    for state in ['before','after']:
        for stage in ['short','long','all']:
            rr=[r for r in statrows if r['pair_scheme']==scheme and r['state']==state and (stage=='all' or r['stage']==stage)]
            for metric in ['absolute_pair_error_median','absolute_pair_error_P90','mean_absolute_pair_error']:
                rho,pvalue=spearmanr([r['formal_validation_mae'] for r in rr],[r[metric] for r in rr])
                correlations.append(dict(pair_scheme=scheme,state=state,group=stage,models=len(rr),x='original_formal_validation_matrix_MAE',y=metric,Spearman_rho=float(rho),p_value_two_sided_asymptotic=float(pvalue)))
write(dest/'pair-statistics-before-after.csv',statrows);write(dest/'pair-errors-before-after.csv',pairrows);write(dest/'Spearman-before-after.csv',correlations)
save(dest/'selection-definition.json',dict(DFT_outlier_definition=str(OUT/'dft/DFT-outlier-definition.json'),all500_DFT_outliers=sorted(outliers,key=int),validation_DFT_outliers=[s for s in valid if s in outliers],validation_retained=len(kept),schemes={scheme:{state:len(pairs) for state,pairs in sets.items()} for scheme,sets in schemes.items()},prediction_reused_only=True,MAE_definition='original formal validation matrix MAE remains fixed to compare ranking; no recomputation of MAE on filtered set',no_new_random_pairs=True,energy_unit=UNIT))
lines=['# 去除DFT标签离群结构后的稳健能量差统计','','单位：**'+UNIT+'**。剔除集由全500个DFT标签半芯态和或价带和的5原始MAD判据独立确定，不看模型预测。只读复用此前全部100个validation×12模型的CPU预测能量。MAE仍用原正式validation矩阵MAE，以比较其模型排序；没有重定义为剔除后的矩阵MAE。','','对照采用两种相同定义：全部validation无序对（原4950对及剔除后全部对）为主；此前同一500对及其保留子集为复核，不重新抽样。误差绝对值的中位数/P90为主指标，另给平均绝对值用于衔接此前汇报。结构对共享结构，不能作为独立统计样本。','','DFT离群结构中属于validation：'+(','.join(s for s in valid if s in outliers) or '无')+f'；保留{len(kept)}/100个validation结构。']
for scheme in schemes:
    lines+=['','## '+scheme,'']
    rows=[]
    for m in prev['models']:
        b=next(r for r in statrows if r['run_id']==m['run_id'] and r['pair_scheme']==scheme and r['state']=='before');a=next(r for r in statrows if r['run_id']==m['run_id'] and r['pair_scheme']==scheme and r['state']=='after')
        rows.append([m['label'],b['formal_validation_mae'],b['pair_count'],a['pair_count'],b['absolute_pair_error_median'],a['absolute_pair_error_median'],b['absolute_pair_error_P90'],a['absolute_pair_error_P90'],b['mean_absolute_pair_error'],a['mean_absolute_pair_error']])
    lines+=table(['模型','原validation MAE','前对数','后对数','前中位','后中位','前P90','后P90','前均值绝对','后均值绝对'],rows)
    lines+=['','Spearman相关：','']
    cr=[]
    for group in ['short','long','all']:
        for metric in ['absolute_pair_error_median','absolute_pair_error_P90','mean_absolute_pair_error']:
            b=next(r for r in correlations if r['pair_scheme']==scheme and r['state']=='before' and r['group']==group and r['y']==metric);a=next(r for r in correlations if r['pair_scheme']==scheme and r['state']=='after' and r['group']==group and r['y']==metric)
            cr.append([group,b['models'],metric,b['Spearman_rho'],a['Spearman_rho']])
    lines+=table(['分组','模型数','指标','剔除前ρ','剔除后ρ'],cr)
lines+=['','[全部数值](pair-statistics-before-after.csv)、[Spearman及描述性p值](Spearman-before-after.csv)、[样本保留定义](selection-definition.json)。']
(dest/'results.md').write_text('\n'.join(lines)+'\n')
print('robust statistics complete; retained',len(kept),'validation; schemes',[(k,len(v['before']),len(v['after'])) for k,v in schemes.items()],flush=True)
