"""Read-only reuse of CPU spectra-derived energies; no neural inference."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import csv, json, hashlib, importlib.util, sys
from pathlib import Path
import numpy as np

ROOT = Path('/share/lws/projects/xdeeph')
OUT = ROOT/'results/NiBr2/model-implied-exchange-20261010-v1'
PRIOR = ROOT/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1'
UNIT = '原始单位（推断为 eV）'
SOURCES = {}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def protect(p):
    p=Path(p); SOURCES[str(p)]=sha(p); return p
def read(p): return json.loads(protect(p).read_text())
def rows(p):
    with protect(p).open() as f: return list(csv.DictReader(f))
def write(name, rr):
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
def save(name,x):
    with (OUT/name).open('x') as f: json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def interval(a): return np.quantile(a,[.025,.975],axis=0)
def fit(x,y):
    mu=x.mean(0); sd=x.std(0); assert np.all(sd>0)
    a=np.column_stack([np.ones(len(x)),(x-mu)/sd]); center=y.mean(0)
    w,_,rank,s=np.linalg.lstsq(a,y-center,rcond=None)
    assert rank==a.shape[1]
    beta=w[1:]/sd[:,None]; intercept=center+w[0]-mu@beta
    return beta,intercept,a@w+center,float(s[0]/s[-1])
def main():
    OUT.mkdir(exist_ok=False)
    protect(ROOT/'HANDOFF.md')
    sys.path.insert(0,str(ROOT/'code'))
    sys.path.insert(0,str(ROOT/'control/reference-bootstrap-multicurve-20261009-v1'))
    import common
    from evaluation.directional_benchmark_inputs import to_cartesian
    protect(ROOT/'control/reference-bootstrap-multicurve-20261009-v1/common.py')
    protect(ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1/Ni-neighbor-shell-bonds.csv')
    factory=common.feature_factory()
    feature_rows=rows(ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1/magnetic-features-all500.csv')
    ids=[r['structure_id'] for r in feature_rows]; ix={s:i for i,s in enumerate(ids)}
    y=np.array([float(r['DFT_total_energy']) for r in feature_rows])
    with np.load(protect(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/onsite-diagonals.npz')) as z:
        assert list(map(str,z['structures']))==ids
        vectors=np.array([to_cartesian(m)[:9] for m in z['magmom']])
    F=factory(vectors)
    split=read(ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json')
    idx={p:np.array([ix[str(s)] for s in split[k]]) for p,k in [('train','train'),('validation','validate')]}
    assert len(idx['train'])==300 and len(idx['validation'])==100
    dft=rows(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/band-energy-all500.csv')
    assert max(abs(y[ix[r['structure_id']]]-sum(float(r[k]) for k in ['DFT_semicore_sum','DFT_Br4s_sum','DFT_valence_sum'])) for r in dft)<1e-8
    design=read(ROOT/'results/NiBr2/heisenberg-reference-20261009-v1/fitted-regression-models.json')
    names={f:design['features'][f] for f in common.REFS}
    pop=rows(ROOT/'results/NiBr2/energy-population-20261009-v1/summary/per-structure-energy-errors.csv')
    tr=rows(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/training/all300-fitting-errors.csv')
    models=list(dict.fromkeys(r['label'] for r in pop))+['G96-short-seed43','G96-short-seed44']
    energies={}
    for model in models:
        energies[model]={}
        for r in pop:
            if r['label']==model: energies[model][r['structure_id']]=float(r['prediction_E'])
        for r in tr:
            if r['label']==model: energies[model][r['structure_id']]=y[ix[r['structure_id']]]+float(r['delta_E'])
    availability=[]
    for model in models:
        for part,ii in idx.items():
            missing=[ids[i] for i in ii if ids[i] not in energies[model]]
            availability.append(dict(model=model,partition=part,requested=len(ii),available=len(ii)-len(missing),complete=not missing,missing_ids=','.join(missing)))
    write('data-availability.csv',availability)
    with np.load(protect(PRIOR/'circle-magnetic-inputs.npz')) as z:
        circles=list(map(str,z['circle'])); cf={c:factory(np.array([to_cartesian(m)[:9] for m in mm])) for c,mm in zip(circles,z['moments'])}
    actual={}
    old=rows(ROOT/'results/NiBr2/heisenberg-reference-20261009-v1/all-curve-values.csv')
    for model in models:
        actual[model]={}
        rr=sorted([r for r in old if r['model']==model],key=lambda r:float(r['theta_deg']))
        assert len(rr)==73
        actual[model]['256-Ni0']=np.array([float(r['E']) for r in rr])
        rr=rows(PRIOR/f'jobs/{model}/multicircle/energy-curves.csv')
        for c in circles[1:]:
            selected=sorted([r for r in rr if r['circle']==c and r['sampling']=='grid4x4'],key=lambda r:float(r['theta_deg']))
            assert len(selected)==73
            actual[model][c]=np.array([float(r['E']) for r in selected])
    fourier=rows(PRIOR/'current-results/all-model-all-circle-Fourier.csv')
    for r in fourier:
        e=actual[r['model']][r['circle']][:72]
        assert abs(2*abs(np.fft.fft(e-e.mean())[1]/72)-float(r['k1_amplitude']))<1e-10
    coefrows=[]; curve_rows=[]; diagnostics=[]; fitted={}; boot_store={}; correlations=[]; separation=[]; compact=[]
    for part,ii in idx.items():
        labels=[m for m in models if all(ids[i] in energies[m] for i in ii)]
        Y=np.column_stack([y[ii]]+[np.array([energies[m][ids[i]] for i in ii]) for m in labels])
        draws=np.random.default_rng(20261010 if part=='train' else 20261011).integers(len(ii),size=(1000,len(ii)))
        np.save(OUT/f'{part}-bootstrap-indices.npy',ii[draws])
        for form in common.REFS:
            x=F[form][ii]; beta,intercept,pred,cond=fit(x,Y)
            boots=np.array([fit(x[d],Y[d])[0] for d in draws]); boot_store[f'{part}_{form}']=boots
            fitted[f'{part}/{form}']=dict(labels=['DFT']+labels,features=names[form],coefficients=beta.tolist(),intercepts=intercept.tolist())
            for j,label in enumerate(['DFT']+labels):
                err=pred[:,j]-Y[:,j]
                diagnostics.append(dict(partition=part,form=form,model=label,n=len(ii),RMSE=float(np.sqrt(np.mean(err**2))),R2=float(1-np.sum(err**2)/np.sum((Y[:,j]-Y[:,j].mean())**2)),standardized_condition=cond,energy_unit=UNIT))
                for k,name in enumerate(names[form]):
                    factor=(-1/27 if form.startswith('cos') else -1) if k<2 else 1
                    term=['J1+J3','J2'][k] if k<2 else ('K1+K3' if name=='sum_squared_dot_shell13' else name)
                    vals=boots[:,k,j]*factor; dvals=boots[:,k,0]*factor; ci=interval(vals); dci=interval(dvals)
                    ratios=boots[:,k,j]/boots[:,k,0]; rci=interval(ratios)
                    coefrows.append(dict(partition=part,form=form,model=label,term=term,feature=name,raw_beta=float(beta[k,j]),coefficient=float(beta[k,j]*factor),CI_low=float(ci[0]),CI_high=float(ci[1]),DFT_coefficient=float(beta[k,0]*factor),DFT_CI_low=float(dci[0]),DFT_CI_high=float(dci[1]),model_over_DFT=float(beta[k,j]/beta[k,0]),ratio_CI_low=float(rci[0]),ratio_CI_high=float(rci[1]),denominator_CI_crosses_zero=bool(dci[0]<=0<=dci[1]),unit=UNIT+(' / 原磁矩单位²' if k<2 and form=='extended_1000' else ' / 原磁矩单位⁴' if term=='K1+K3' else ' / 原磁矩单位' if k>=2 else ''),bootstrap_count=1000))
                if label=='DFT': continue
                summary=[]
                for c in circles:
                    feat=cf[c][form][:72]; fc=np.fft.fft(feat-feat.mean(0),axis=0)[1]/72
                    implied=fc@beta[:,j]; samples=2*abs(boots[:,:,j]@fc); ci=interval(samples)
                    ev=actual[label][c][:72]; measured=np.fft.fft(ev-ev.mean())[1]/72
                    amp=2*abs(measured); fitamp=2*abs(implied)
                    phase=float(np.angle(measured*np.conj(implied),deg=True))
                    delta=2*abs(measured-implied)
                    hit=bool(ci[0]<=amp<=ci[1])
                    curve_rows.append(dict(partition=part,form=form,model=label,circle=c,implied_k1=float(fitamp),implied_CI_low=float(ci[0]),implied_CI_high=float(ci[1]),actual_k1=float(amp),actual_over_implied=float(amp/fitamp),ratio_CI_low=float(amp/ci[1]),ratio_CI_high=float(amp/ci[0]),phase_difference_deg=phase,complex_k1_difference_amplitude=float(delta),actual_in_implied_CI=hit,energy_unit=UNIT))
                    summary.append((amp/fitamp,hit))
                jrow=next(r for r in coefrows if r['partition']==part and r['form']==form and r['model']==label and r['term']=='J1+J3')
                compact.append(dict(partition=part,form=form,model=label,J_ratio=jrow['model_over_DFT'],J_ratio_CI_low=jrow['ratio_CI_low'],J_ratio_CI_high=jrow['ratio_CI_high'],k1_actual_over_implied_median=float(np.median([s[0] for s in summary])),paths_in_CI=sum(s[1] for s in summary),path_count=7))
            # Pearson correlations; net magnetization mixes magnitude and direction.
            xx=F['cos_full'][ii]; cc=np.corrcoef(xx,rowvar=False)
            for a in range(2):
                for b in range(2,12):
                    correlations.append(dict(partition=part,direction=names['cos_full'][a],other_feature=names['cos_full'][b],other_type='magnitude' if b<11 else 'mixed_net_magnetization',Pearson_r=float(cc[a,b])))
            # Normalized magnitude-fixed features, no magnitude/mixed-net columns.
            mref=float(np.median(np.linalg.norm(vectors[idx['train']],axis=2)))
            u=vectors/np.linalg.norm(vectors,axis=2)[:,:,None]
            fixed=factory(u*mref)
            selected=[0,1] if form!='extended_1000' else [0,1,12]
            xf=(F['cos_shell_only'] if form.startswith('cos') else fixed[form][:,selected])[ii]
            sb,_,_,_=fit(xf,Y[:,:1]); orig=beta[0,0]*(-1/27 if form.startswith('cos') else -1); sj=sb[0,0]*(-1/27 if form.startswith('cos') else -1)
            boot_fixed=np.array([fit(xf[d],Y[d,:1])[0][0,0] for d in draws])*(-1/27 if form.startswith('cos') else -1)
            boot_original=boots[:,0,0]*(-1/27 if form.startswith('cos') else -1)
            change=boot_fixed/boot_original; ci=interval(change)
            separation.append(dict(partition=part,form=form,original_J13=float(orig),fixed_m_direction_subset_J13=float(sj),fixed_over_original=float(sj/orig),ratio_CI_low=float(ci[0]),ratio_CI_high=float(ci[1]),percent_change=float((sj/orig-1)*100),fixed_magnitude=mref,retained_columns=','.join(str(s) for s in selected),unit=UNIT+(' / 原磁矩单位²' if form=='extended_1000' else '')))
    write('coefficients-DFT-model-ratios-95CI.csv',coefrows)
    write('self-consistency-seven-paths.csv',curve_rows)
    write('fit-diagnostics.csv',diagnostics)
    # Correlations do not depend on model form; remove repeated entries.
    correlations=list({(r['partition'],r['direction'],r['other_feature']):r for r in correlations}.values())
    write('direction-magnitude-correlations.csv',correlations)
    write('fixed-m-feature-subset.csv',separation)
    write('compact-summary.csv',compact)
    save('fitted-models.json',fitted)
    np.savez_compressed(OUT/'bootstrap-coefficients.npz',**boot_store)
    save('definition.json',dict(CPU_only=True,new_neural_predictions=0,new_eigensolves=0,energy_unit=UNIT,energy='equal 4x4 k average of lowest 288 spinor eigenvalues; occupied band energy',bootstrap_count=1000,train_seed=20261010,validation_seed=20261011,paired_DFT_model_draws=True,fixed_feature_forms=common.REFS,validation_fit_is_descriptive=True,missing_fits_not_replaced_with_20_structure_fits=True,CI='paired iid structure percentile bootstrap 2.5/97.5; conditional on feature form; excludes label/seed/model-form uncertainty',exchange_convention='E=C-J13 S13-J2 S2+K13 Q13+sum magnitude/net terms; cos mean J=-beta/27; dot sum J=-beta',fixed_m_subset='cos: retain shell mean cos only; extended: replace every magnitude by train median and retain shell dot, shell squared-dot only; omit individual magnitudes and mixed net magnetization',interpretation='amplitude CI membership is descriptive, not proof of consistency; phase and regression residuals also reported; absence of rotation DFT labels prevents definitive attribution'))
    # Keep old snapshots intact; existing afterok aggregation will add long seed results.
    pending=read(PRIOR/'current-results/completion.json')['pending_training_followups']
    save('long-seed-followup.json',dict(existing_aggregation_job='16792',future_report_directory=str(PRIOR/'completed-results'),pending=pending,old_snapshots_preserved=True))
    dtr=rows(PRIOR/'current-results/CrI3-all-available-seeds-DTR.csv'); write('CrI3-DTR-current-table.csv',dtr)
    magnetic=rows(PRIOR/'current-results/all-model-all-circle-Fourier.csv'); write('NiBr2-magnetic-curves-current-table.csv',magnetic)
    assert all(sha(Path(p))==h for p,h in SOURCES.items())
    save('source-integrity.json',dict(CPU_only=True,HANDOFF_unchanged=True,consumed_old_sources_unchanged=True,source_hashes=SOURCES))
    lines=['单位：**'+UNIT+'**。仅复用已存在的能谱派生能量，未进行推理或求谱。', '',
           '12个正式模型×100 validation与G96 short/long×300 train已完成；其余10正式模型缺280 train，2 short seed缺100 validation及300 train，不能满足完整14模型请求。训练与validation单独拟合/单独配对bootstrap，1000次；所有J、大小、净磁化、双二次系数及模型/DFT比值95%CI见coefficients-DFT-model-ratios-95CI.csv；分母CI跨零的比值不可稳定解释。', '',
           '方向平均cos的J=-β/27；实际点积J=-β。仅可识别J1+J3；含磁矩项单位附相应原磁矩单位的逆次方。两种形式的J不能直接当成同一种参数比较。', '',
           '| 模型 | J13/DFT validation（三形式） | J13/DFT train（三形式） | 实测/自身拟合k1中位 validation（三形式） | k1落入95%CI路径数 validation（三形式） |',
           '| --- | --- | --- | --- | --- |']
    for m in models:
        def values(part,key):
            rr=[r for r in compact if r['model']==m and r['partition']==part]
            return ' / '.join(f"{r[key]:.3f}" for r in rr) if rr else '缺失'
        def jvalues(part):
            rr=[r for r in compact if r['model']==m and r['partition']==part]
            return ' / '.join(f"{r['J_ratio']:.3f} [{r['J_ratio_CI_low']:.3f}, {r['J_ratio_CI_high']:.3f}]" for r in rr) if rr else '缺失'
        lines.append(f"| {m} | {jvalues('validation')} | {jvalues('train')} | {values('validation','k1_actual_over_implied_median')} | {values('validation','paths_in_CI')} |")
    lines+=['','三形式顺序：cos_shell_only / cos_full / extended_1000。完整逐路径振幅CI、比值CI、相位差在self-consistency-seven-paths.csv；训练集自洽性汇总见compact-summary.csv。', '', 'DFT特征分离：']
    for part in idx:
        rr=[r for r in correlations if r['partition']==part and r['other_type']=='magnitude']; peak=max(rr,key=lambda r:abs(r['Pearson_r']))
        changes=[r for r in separation if r['partition']==part]
        lines.append(f"{part}：方向–单Ni大小最大|Pearson r|={abs(peak['Pearson_r']):.4f}（{peak['direction']} vs {peak['other_feature']}）；固定大小方向子集J13变化（三形式）="+' / '.join(f"{r['percent_change']:+.2f}%" for r in changes)+'。')
    lines+=['', '净磁化同时含方向和大小，不作为纯大小特征；其相关单独标注。固定大小子集是同一批原始DFT能量的敏感性回归，不是新的固定大小DFT标签；删项/重参数化后的变化不能单独量化因果混叠。','', 'long seed尚未产生结果；已有CPU依赖分析和16792聚合作业会在完成后写入新的completed-results目录，包含CrI3 DTR与NiBr2磁能曲线两张补充表，旧current-results及HANDOFF保持不变。', '', '现有结果存在路径偏离：G96-long训练完整形式的实测/自身拟合k1中位数虽为1.126，但单路径范围为0.185–1.285、最大相位差97.74°；validation模型系数区间很宽，落入振幅CI不能证明自洽，方向–大小混叠的约6%–9%敏感性也不足以单独说明全部偏离，完整14模型判断受缺失原始结构预测限制。']
    (OUT/'results.md').open('x').write('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(OUT),availability=availability,feature_separation=separation,correlations=correlations,compact=compact),ensure_ascii=False))
if __name__=='__main__': main()
