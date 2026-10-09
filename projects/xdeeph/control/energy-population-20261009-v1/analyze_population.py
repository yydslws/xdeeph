import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,json,itertools,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/energy-population-20261009-v1';PLAN=json.loads((C/'plan.json').read_text());OUT=Path(PLAN['root'])/'summary'
UNIT=PLAN['energy_unit']
def readcsv(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (OUT/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(name,v):
    with (OUT/name).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def table(headers,rows):
    def fmt(x):return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rows]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for v in iter(lambda:f.read(8*1024*1024),b''):h.update(v)
    return h.hexdigest()

def main():
    assert not OUT.exists();OUT.mkdir()
    ids=[r['structure_id'] for r in PLAN['structures']];ix={s:i for i,s in enumerate(ids)}
    partitions={'validate':range(100),'train':range(100,120)}
    pairs=readcsv(Path(PLAN['root'])/'sampled-pairs.csv')
    with np.load(Path(PLAN['root'])/'reference/eigenvalues.npz') as z:
        d=z['eigenvalues'];assert list(z['structures'])==ids
    assert d.shape==(120,16,936) and d.dtype==np.float64
    de=d[:,:,:288].sum(axis=2).mean(axis=1)
    rows=[];dist=[];tops=[];pairrows=[];pairsummary=[];rankrows=[];checks=[];topsets={};sources={}
    refsource=Path(PLAN['root'])/'reference/eigenvalues.npz';sources[str(refsource)]=sha(refsource)
    for m in PLAN['models']:
        folder=Path(m['directory']);source=folder/'eigenvalues.npz';sources[str(source)]=sha(source)
        with np.load(source) as z:p=z['eigenvalues'];assert list(z['structures'])==ids and np.array_equal(z['k_fractional'],PLAN['k_fractional'])
        runtime=json.loads((folder/'runtime.json').read_text());assert runtime['jax_enable_x64'] and all('cpu' in dev.lower() for dev in runtime['devices'])
        predlist=readcsv(folder/'prediction-provenance.csv');assert len(predlist)==120
        pe=p[:,:,:288].sum(axis=2).mean(axis=1);delta=p-d;pgap=p[:,:,288].min(axis=1)-p[:,:,287].max(axis=1);dgap=d[:,:,288].min(axis=1)-d[:,:,287].max(axis=1)
        rawparts=np.array([delta[:,:,lo:hi].sum(axis=2).mean(axis=1) for lo,hi in [(0,72),(72,108),(108,288)]]).T
        total=pe-de;assert np.max(abs(rawparts.sum(axis=1)-total))<1e-9
        pmid=(p[:,:,287].max(axis=1)+p[:,:,288].min(axis=1))/2;dmid=(d[:,:,287].max(axis=1)+d[:,:,288].min(axis=1))/2;shift=pmid-dmid
        aligned=rawparts-shift[:,None]*np.array([72,36,180])[None,:]
        for i,r in enumerate(PLAN['structures']):
            rows.append(dict(label=m['label'],run_id=m['run_id'],stage=m['formal_row']['stage'],partition=r['partition'],structure_id=r['structure_id'],validation_mae=float(m['formal_row']['validation_mae']),prediction_E=float(pe[i]),DFT_E=float(de[i]),delta_E=float(total[i]),absolute_delta_E=float(abs(total[i])),Ni_semicore_1_72_error=float(rawparts[i,0]),Br4s_73_108_error=float(rawparts[i,1]),valence_109_288_error=float(rawparts[i,2]),aligned_Ni_semicore_error=float(aligned[i,0]),aligned_Br4s_error=float(aligned[i,1]),aligned_valence_error=float(aligned[i,2]),aligned_total_error=float(aligned[i].sum()),prediction_gap=float(pgap[i]),DFT_gap=float(dgap[i]),midpoint_difference=float(shift[i]),energy_unit=UNIT))
        for part,indices in partitions.items():
            idx=np.array(list(indices));values=total[idx];av=abs(values);order=idx[np.argsort(-av,kind='stable')];topsets[(m['run_id'],part)]=set(ids[i] for i in order[:5])
            dist.append(dict(label=m['label'],run_id=m['run_id'],stage=m['formal_row']['stage'],partition=part,error_type='泛化误差' if part=='validate' else '拟合误差',sample_count=len(idx),validation_mae=float(m['formal_row']['validation_mae']),absolute_error_median=float(np.median(av)),absolute_error_p90=float(np.quantile(av,.9)),absolute_error_max=float(av.max()),absolute_error_mean=float(av.mean()),signed_error_mean=float(values.mean()),signed_error_median=float(np.median(values)),signed_error_p10=float(np.quantile(values,.1)),signed_error_p90=float(np.quantile(values,.9)),signed_error_min=float(values.min()),signed_error_max=float(values.max()),top5_structure_ids=','.join(ids[i] for i in order[:5]),structure181_rank=int(np.flatnonzero(order==ix['181'])[0]+1) if part=='validate' else None,energy_unit=UNIT))
            for rank,i in enumerate(order):
                rr=dict(label=m['label'],run_id=m['run_id'],partition=part,rank=rank+1,structure_id=ids[i],delta_E=float(total[i]),absolute_delta_E=float(abs(total[i])),Ni_semicore_error=float(rawparts[i,0]),Br4s_error=float(rawparts[i,1]),valence_error=float(rawparts[i,2]),energy_unit=UNIT)
                rankrows.append(rr)
                if rank<5:tops.append(rr)
            pp=[r for r in pairs if r['partition']==part];perror=[]
            for r in pp:
                ai,bi=ix[r['A']],ix[r['B']];err=float(total[ai]-total[bi]);perror.append(err)
                pairrows.append(dict(label=m['label'],run_id=m['run_id'],partition=part,draw=int(r['draw']),A=r['A'],B=r['B'],prediction_delta_E_pair=float(pe[ai]-pe[bi]),DFT_delta_E_pair=float(de[ai]-de[bi]),pair_error=err,absolute_pair_error=abs(err),sampling=r['sampling'],energy_unit=UNIT))
            v=np.array(perror)
            pairsummary.append(dict(label=m['label'],run_id=m['run_id'],stage=m['formal_row']['stage'],partition=part,error_type='泛化误差' if part=='validate' else '拟合误差',pair_draw_count=500,distinct_pair_count=len({(r['A'],r['B']) for r in pp}),sampling=pp[0]['sampling'],validation_mae=float(m['formal_row']['validation_mae']),mean_signed_pair_error=float(v.mean()),mean_absolute_pair_error=float(abs(v).mean()),absolute_pair_error_p90=float(np.quantile(abs(v),.9)),RMS_pair_error=float(np.sqrt(np.mean(v*v))),maximum_absolute_pair_error=float(abs(v).max()),energy_unit=UNIT))
            if part=='train':
                exact=np.array([total[a]-total[b] for a,b in itertools.combinations(idx,2)])
                pairsummary.append(dict(label=m['label'],run_id=m['run_id'],stage=m['formal_row']['stage'],partition=part,error_type='拟合误差',pair_draw_count=190,distinct_pair_count=190,sampling='all_unique_190',validation_mae=float(m['formal_row']['validation_mae']),mean_signed_pair_error=float(exact.mean()),mean_absolute_pair_error=float(abs(exact).mean()),absolute_pair_error_p90=float(np.quantile(abs(exact),.9)),RMS_pair_error=float(np.sqrt(np.mean(exact*exact))),maximum_absolute_pair_error=float(abs(exact).max()),energy_unit=UNIT))
        # New inference overlap with all 4 earlier retained predictions.
        oldfolder=ROOT/'results/NiBr2/energy-validation-x64in-20261009-v1/validation'/m['run_id']
        with np.load(oldfolder/'eigenvalues.npz') as z:
            for i,sid in enumerate(z['structures']):
                j=ix[str(sid)];diff=float(np.max(abs(z['prediction'][i]-p[j])));ddiff=float(np.max(abs(z['dft'][i]-d[j])))
                checks.append(dict(label=m['label'],structure_id=str(sid),prediction_spectrum_max_difference=diff,DFT_spectrum_max_difference=ddiff))
                assert diff<1e-7 and ddiff<1e-7,(m['label'],sid,diff,ddiff)
        print(m['label'],'population analysis complete',flush=True)
    correlations=[]
    for part in ['validate','train']:
        for stage in ['short','long','all']:
            selected=[r for r in pairsummary if r['partition']==part and r['pair_draw_count']==500 and (stage=='all' or r['stage']==stage)]
            for metric in ['mean_absolute_pair_error','absolute_pair_error_p90']:
                rho,pval=spearmanr([r['validation_mae'] for r in selected],[r[metric] for r in selected])
                correlations.append(dict(partition=part,stage=stage,models=len(selected),x='formal_validation_matrix_MAE',y=metric,Spearman_rho=float(rho),p_value_two_sided_asymptotic=float(pval)))
    overlap=[];frequency=[]
    for part in ['validate','train']:
        counts=Counter(s for (run,p),ss in topsets.items() if p==part for s in ss)
        frequency.extend(dict(partition=part,structure_id=s,models_in_top5=n,total_models=12) for s,n in counts.most_common())
        for a,b in itertools.combinations(PLAN['models'],2):
            aa=topsets[(a['run_id'],part)];bb=topsets[(b['run_id'],part)];common=aa&bb
            overlap.append(dict(partition=part,model_A=a['label'],model_B=b['label'],intersection_count=len(common),Jaccard=len(common)/len(aa|bb),common_structure_ids=','.join(sorted(common,key=int))))
    for name,data in [('per-structure-energy-errors.csv',rows),('energy-error-distributions.csv',dist),('worst-five-structures.csv',tops),('all-structure-ranks.csv',rankrows),('sampled-pair-errors.csv',pairrows),('pair-error-summary.csv',pairsummary),('Spearman-correlations.csv',correlations),('worst-five-overlap.csv',overlap),('worst-five-frequency.csv',frequency),('old-new-spectrum-consistency.csv',checks)]:write(name,data)
    save('analysis-source-hashes.json',sources)
    save('numerical-checks.json',dict(model_count=12,validation_structure_count=100,training_structure_count=20,all_prediction_gaps_positive=all(r['prediction_gap']>0 for r in rows),all_DFT_gaps_positive=all(r['DFT_gap']>0 for r in rows),max_prediction_spectrum_difference_from_old=max(r['prediction_spectrum_max_difference'] for r in checks),max_DFT_spectrum_difference_from_old=max(r['DFT_spectrum_max_difference'] for r in checks)))
    lines=['# NiBr2 扩大样本：100 validation × 12 模型','','单位：**'+UNIT+'**。全部新推理与求谱均只用 CPU，N3 fp64、batch_size=1、float64 磁矩输入，每模型一次处理120个原始磁构型（100validation+20train）。填充最低288条spinor能带，16个4×4 k点等权平均，不额外乘自旋因子。DFT和预测使用同一标签overlap S。分解按用户给定排序区间：1–72 Ni半芯态、73–108 Br4s、109–288价带；E为占据态能带之和，不是DFT总能量。','','## Validation 误差分布与最差5个结构','','分位数与最大值针对 |E预测−EDFT|；另保存有符号分布，防止正负抵消掩盖误差。']
    lines+=['']+table(['模型','validation MAE','中位数 abs(ΔE)','P90 abs(ΔE)','最大 abs(ΔE)','最差5个结构','181 排名'],[[r['label'],r['validation_mae'],r['absolute_error_median'],r['absolute_error_p90'],r['absolute_error_max'],r['top5_structure_ids'],r['structure181_rank']] for r in dist if r['partition']=='validate'])
    lines+=['','## 随机500对磁构型能量差','','固定随机种子20261009，从4950个不同validation无序对中无放回抽500对，全部模型复用同一清单。误差=[E预测(A)−E预测(B)]−[EDFT(A)−EDFT(B)]；平均绝对误差是主指标，另列有符号均值。结构对共享结构，不把500对当作独立样本。','']
    lines+=table(['模型','平均有符号误差','平均绝对误差','P90绝对误差'],[[r['label'],r['mean_signed_pair_error'],r['mean_absolute_pair_error'],r['absolute_pair_error_p90']] for r in pairsummary if r['partition']=='validate'])
    lines+=['','## validation MAE 与能量差误差的 Spearman','']+table(['分组','模型数','能量差指标','Spearman ρ','描述性p值'],[[r['stage'],r['models'],r['y'],r['Spearman_rho'],r['p_value_two_sided_asymptotic']] for r in correlations if r['partition']=='validate'])
    lines+=['','全部分组n=12；short/long各n=6。相关为模型间描述性比较；不将结构对数量视作模型样本数。','','## 最差结构重合','']+table(['结构','进入最差5名的模型数'],[[r['structure_id'],r['models_in_top5']] for r in frequency if r['partition']=='validate'])
    lines+=['','逐模型两两重合数量/Jaccard见 worst-five-overlap.csv；全部排名见 all-structure-ranks.csv。每结构预测/DFT能量及三部分分解见 per-structure-energy-errors.csv（另附能隙中点对齐诊断）。']
    (OUT/'validation-results.md').write_text('\n'.join(lines)+'\n')
    lines=['# 随机20个训练结构与100个validation并列对照','','单位：**'+UNIT+'**。20个训练结构按随机种子20261009无放回抽取，全部12模型使用同一清单且保存原split归属。训练项为**拟合误差**，validation项为**泛化误差**。不重分数据、不训练模型。','','20个训练结构只有190个不同无序对：500对采用有放回抽样，同一配对清单用于全部模型；另报告全部190对，避免将重复对当成新样本。','']
    lines+=table(['模型','划分/误差类型','样本数','abs(ΔE)中位数','abs(ΔE)P90','abs(ΔE)最大','pair均值绝对误差','pair P90','最差5结构'],[[r['label'],r['partition']+'/'+r['error_type'],r['sample_count'],r['absolute_error_median'],r['absolute_error_p90'],r['absolute_error_max'],next(p['mean_absolute_pair_error'] for p in pairsummary if p['run_id']==r['run_id'] and p['partition']==r['partition'] and p['pair_draw_count']==500),next(p['absolute_pair_error_p90'] for p in pairsummary if p['run_id']==r['run_id'] and p['partition']==r['partition'] and p['pair_draw_count']==500),r['top5_structure_ids']] for r in dist])
    lines+=['','## 全部190个训练结构对','']+table(['模型','平均绝对误差','P90绝对误差'],[[r['label'],r['mean_absolute_pair_error'],r['absolute_pair_error_p90']] for r in pairsummary if r['pair_draw_count']==190])
    (OUT/'training-comparison.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
