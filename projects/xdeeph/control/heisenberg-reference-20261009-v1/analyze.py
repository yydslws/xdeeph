"""CPU-only train-only fits and immutable-source curve comparison."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,csv,hashlib,zipfile,itertools
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/heisenberg-reference-20261009-v1';OUT=ROOT/'results/NiBr2/heisenberg-reference-20261009-v1'
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import to_cartesian,read_npy
UNIT='原始单位（推断为 eV）';protected={}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def protect(p):protected[str(p)]=sha(p);return p
def rows(p):
    protect(p)
    with Path(p).open() as f:return list(csv.DictReader(f))
def load(p):protect(p);return json.loads(Path(p).read_text())
def save(name,v):
    with (OUT/name).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def write(name,rr):
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def table(headers,rr):
    def fmt(x):return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rr]
def fit(x,y,train):
    mu=x[train].mean(0);sd=x[train].std(0);assert np.all(sd>0)
    a=np.column_stack([np.ones(len(y)),(x-mu)/sd]);center=y[train].mean()
    w,_,rank,s=np.linalg.lstsq(a[train],y[train]-center,rcond=None)
    b=w[1:]/sd;c=float(center+w[0]-b@mu)
    pred=a@w+center
    return pred,dict(intercept=c,coefficients=b.tolist(),center=float(center),standardized_weights=w.tolist(),train_means=mu.tolist(),train_stds=sd.tolist(),design_rank=int(rank),design_columns=a.shape[1],singular_values=s.tolist(),standardized_condition_number=float(s[0]/s[-1]))
def predict(x,model):
    # Use centered arithmetic to avoid precision loss from large intercept.
    a=np.column_stack([np.ones(len(x)),(x-np.array(model['train_means']))/np.array(model['train_stds'])])
    return a@np.array(model['standardized_weights'])+model['center']
def cv(x,y,train,folds):
    rmse=[];mae=[]
    for valid in folds:
        tr=np.setdiff1d(train,valid);pred,_=fit(x,y,tr);e=pred[valid]-y[valid]
        rmse.append(float(np.sqrt(np.mean(e**2))));mae.append(float(abs(e).mean()))
    return dict(fold_RMSE=rmse,mean_RMSE=float(np.mean(rmse)),SE_RMSE=float(np.std(rmse,ddof=1)/np.sqrt(5)),mean_MAE=float(np.mean(mae)))
def spectral(curve):
    centered=curve[:72]-curve[:72].mean();ck=np.fft.fft(centered)/72;k=np.rint(np.fft.fftfreq(72)*72).astype(int)
    direct=np.array([np.mean(centered*np.exp(-1j*j*np.arange(72)*2*np.pi/72)) for j in [1,2]])
    assert np.allclose(ck[1:3],direct,rtol=1e-8,atol=1e-12)
    assert np.isclose(np.sum(abs(ck)**2),np.mean(centered**2),rtol=1e-8,atol=1e-18)
    return dict(k1_amplitude=float(2*abs(ck[1])),k2_amplitude=float(2*abs(ck[2])),higher_k_ge3_RMS=float(np.sqrt(np.sum(abs(ck[abs(k)>=3])**2))),closure_E=float(curve[-1]-curve[0]),peak_to_peak=float(np.ptp(curve[:72])))
def core():
    protect(ROOT/'HANDOFF.md');prior=ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1'
    rr=rows(prior/'magnetic-features-all500.csv');ids=[r['structure_id'] for r in rr];ix={s:i for i,s in enumerate(ids)}
    split=load(ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json')
    tr=np.array([ix[str(s)] for s in split['train']]);va=np.array([ix[str(s)] for s in split['validate']])
    y=np.array([float(r['DFT_total_energy']) for r in rr]);assert len(tr)==300 and len(va)==100 and not set(tr)&set(va)
    magfile=protect(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/onsite-diagonals.npz')
    with np.load(magfile,allow_pickle=False) as z:assert list(map(str,z['structures']))==ids;mag=z['magmom'];assert mag.dtype==np.float64
    vectors=np.array([to_cartesian(m)[:9] for m in mag]);bonds=rows(prior/'Ni-neighbor-shell-bonds.csv')
    shellpairs=[(np.array([int(b['Ni_row']) for b in bonds if b['shell']==str(s)]),np.array([int(b['Ni_col']) for b in bonds if b['shell']==str(s)])) for s in [1,2,3]]
    assert all(len(a)==54 for a,b in shellpairs)
    def features(v):
        magn=np.linalg.norm(v,axis=2);unit=v/magn[:,:,None]
        dot=[np.einsum('nbi,nbi->nb',v[:,a],v[:,b]) for a,b in shellpairs]
        cos=[np.einsum('nbi,nbi->nb',unit[:,a],unit[:,b]).mean(1) for a,b in shellpairs]
        assert np.allclose(dot[0].sum(1),dot[2].sum(1),rtol=0,atol=5e-13)
        assert np.allclose((dot[0]**2).sum(1),(dot[2]**2).sum(1),rtol=0,atol=1e-11)
        nuisance=np.column_stack([magn,np.linalg.norm(v.sum(1),axis=1)])
        f=dict(cos_shell_only=np.column_stack(cos)[:,:2],cos_full=np.column_stack([cos[0],cos[1],nuisance]),dot_shell_only=np.column_stack([dot[0].sum(1)/2,dot[1].sum(1)/2]),dot_full=np.column_stack([dot[0].sum(1)/2,dot[1].sum(1)/2,nuisance]))
        f['extended_all']=np.column_stack([f['dot_full'],(dot[0]**2).sum(1)/2,(dot[1]**2).sum(1)/2,(v[:,:,2]**2).sum(1),(v[:,:,:2]**2).sum((1,2))])
        return f
    F=features(vectors)
    names_nuisance=[f'Ni{i}_magnitude' for i in range(9)]+['Ni_net_magnetization']
    names={k:(['mean_cos_shell13','mean_cos_shell2'] if k.startswith('cos') else ['sum_dot_shell13','sum_dot_shell2'])+(names_nuisance if k.endswith('full') else []) for k in ['cos_shell_only','cos_full','dot_shell_only','dot_full']}
    names['extended_all']=names['dot_full']+['sum_squared_dot_shell13','sum_squared_dot_shell2','sum_Ni_mz_squared','sum_Ni_mx_squared_plus_my_squared']
    # Fixed folds share the same training IDs in every candidate; standardize in each fold.
    folds=np.array_split(np.random.default_rng(20261009).permutation(tr),5)
    write('training-fivefold-assignments.csv',[dict(structure_id=ids[int(i)],fold=f+1) for f,indices in enumerate(folds) for i in indices])
    cvresults=[];models={};predictions={};columns={}
    for name in ['cos_shell_only','cos_full','dot_shell_only','dot_full']:
        pred,model=fit(F[name],y,tr);predictions[name]=pred;models[name]=model;columns[name]=names[name]
        result=dict(candidate=name,optional_terms='',optional_term_count=0,feature_count=F[name].shape[1],**cv(F[name],y,tr,folds));cvresults.append(result)
    bestbilinear=min(cvresults,key=lambda r:(r['mean_RMSE'],r['feature_count']))['candidate']
    extended_candidates=[]
    for mask in itertools.product([0,1],repeat=4):
        cols=list(range(12))+[12+j for j,yes in enumerate(mask) if yes];name='extended_'+''.join(map(str,mask))
        candidate=dict(candidate=name,optional_terms=';'.join(names['extended_all'][j] for j in cols[12:]),optional_term_count=sum(mask),feature_count=len(cols),**cv(F['extended_all'][:,cols],y,tr,folds))
        extended_candidates.append(candidate);cvresults.append(candidate);columns[name]=[names['extended_all'][j] for j in cols]
    minimum=min(extended_candidates,key=lambda r:r['mean_RMSE']);threshold=minimum['mean_RMSE']+minimum['SE_RMSE']
    chosen=min([r for r in extended_candidates if r['mean_RMSE']<=threshold],key=lambda r:(r['optional_term_count'],r['mean_RMSE']))
    for chosenname in set([chosen['candidate'],minimum['candidate']]):
        indices=[names['extended_all'].index(n) for n in columns[chosenname]]
        pred,model=fit(F['extended_all'][:,indices],y,tr);models[chosenname]=model;predictions[chosenname]=pred
    choice=dict(best_bilinear=bestbilinear,selected_extended=chosen['candidate'],minimum_CV_extended=minimum['candidate'],selection='training-only fivefold RMSE; choose fewest optional terms within one SE of minimum; tie by CV RMSE',one_SE_threshold=threshold,selected=chosen,minimum=minimum,optional_terms_tested=names['extended_all'][12:],fold_seed=20261009,validation_used_for_selection=False)
    save('cross-validation-selection.json',choice);write('cross-validation-results.csv',[dict(**{k:v for k,v in r.items() if k!='fold_RMSE'},**{f'fold{i+1}_RMSE':e for i,e in enumerate(r['fold_RMSE'])}) for r in cvresults])
    # Confirm reproduced old OLS predictions before using them as a reference.
    old=rows(prior/'linear-regression-predictions.csv')
    for fitname,ours in [('shell_only','cos_shell_only'),('full_features','cos_full')]:
        original={r['structure_id']:float(r['linear_fit_prediction']) for r in old if r['fit']==fitname and r['DFT_energy']=='total'}
        assert max(abs(predictions[ours][i]-original[sid]) for i,sid in enumerate(ids))<1e-9
    population=rows(ROOT/'results/NiBr2/energy-population-20261009-v1/summary/per-structure-energy-errors.csv');population=[r for r in population if r['partition']=='validate']
    pairs=rows(ROOT/'results/NiBr2/energy-population-20261009-v1/sampled-pairs.csv');pairs=[r for r in pairs if r['partition']=='validate'];assert len(pairs)==500 and len({tuple(sorted([r['A'],r['B']])) for r in pairs})==500
    pair_a=np.array([ix[r['A']] for r in pairs]);pair_b=np.array([ix[r['B']] for r in pairs]);assert set(pair_a)|set(pair_b)<=set(va)
    write('identical-validation-pairs.csv',pairs)
    neural=list(dict.fromkeys(r['label'] for r in population));meta={};errors={};metrics=[];pairrows=[]
    display=dict(cos_shell_only='海森堡：仅单位方向双线性',cos_full='前次完整特征回归',dot_shell_only='海森堡：仅磁矩点积双线性',dot_full='磁矩双线性＋前次模长/净磁化特征')
    display[chosen['candidate']]='CV选定扩展模型';display[minimum['candidate']]=display.get(minimum['candidate'],'CV最小RMSE扩展（敏感性）')
    def metric(label,pred,mae=None,kind='regression'):
        e=pred-y;ev=e[va];ep=e[pair_a]-e[pair_b];r2=1-float((ev**2).sum()/((y[va]-y[va].mean())**2).sum())
        row=dict(model=label,kind=kind,validation_structures=100,energy_RMSE=float(np.sqrt(np.mean(ev**2))),energy_MAE=float(abs(ev).mean()),energy_R_squared=r2,validation_matrix_MAE=mae,pair_count=500,pair_absolute_error_median=float(np.median(abs(ep))),pair_absolute_error_P90=float(np.quantile(abs(ep),.9)),pair_absolute_error_mean=float(abs(ep).mean()),energy_unit=UNIT)
        metrics.append(row)
        for p,err in zip(pairs,ep):pairrows.append(dict(model=label,draw=p['draw'],A=p['A'],B=p['B'],pair_error=float(err),absolute_pair_error=float(abs(err)),energy_unit=UNIT))
        return row
    for key,pred in predictions.items():metric(display[key],pred)
    retainedpairs=rows(ROOT/'results/NiBr2/energy-population-20261009-v1/summary/sampled-pair-errors.csv')
    for m in neural:
        rr_m=[r for r in population if r['label']==m];assert len(rr_m)==100
        pred=y.copy()
        for r in rr_m:
            i=ix[r['structure_id']];assert abs(float(r['DFT_E'])-y[i])<1e-9;pred[i]=float(r['prediction_E'])
        matrixmae=float(rr_m[0]['validation_mae']);row=metric(m,pred,matrixmae,'neural');meta[m]=row
        retained={r['draw']:float(r['absolute_pair_error']) for r in retainedpairs if r['label']==m and r['partition']=='validate'}
        assert len(retained)==500
        assert max(abs(abs((pred-y)[pair_a[k]]-(pred-y)[pair_b[k]])-retained[p['draw']]) for k,p in enumerate(pairs))<1e-8
    write('validation-energy-and-identical-pair-metrics.csv',metrics);write('identical-pair-errors.csv',pairrows)
    # Identifiable coefficients: half directed sums = 27 undirected pairs/shell.
    reference_m=float(np.median(np.linalg.norm(vectors[tr],axis=2)));coeffrows=[]
    for name,model in models.items():
        for feature,b in zip(columns[name],model['coefficients']):
            pair_E=None;coefficient_units=UNIT;exchange=None
            if feature.startswith('mean_cos'):
                pair_E=b/27;exchange=-pair_E
            elif feature.startswith('sum_dot'):
                pair_E=b*reference_m**2;exchange=-b;coefficient_units=UNIT+' / 原磁矩单位²'
            elif feature.startswith('sum_squared_dot'):
                pair_E=b*reference_m**4;coefficient_units=UNIT+' / 原磁矩单位⁴'
            elif feature.startswith('sum_Ni_'):
                coefficient_units=UNIT+' / 原磁矩单位²'
            elif feature.startswith('Ni'):
                coefficient_units=UNIT+' / 原磁矩单位'
            coeffrows.append(dict(fit=name,display_name=display[name],feature=feature,coefficient=float(b),coefficient_unit=coefficient_units,exchange_J_for_E_minus_J_sum_dot_or_cos=exchange,reference_Ni_magnitude=reference_m,per_pair_energy_at_parallel_reference_moments=pair_E,intercept=model['intercept'],energy_unit=UNIT))
    write('all-regression-coefficients.csv',coeffrows)
    write('selected-optional-term-coefficients.csv',[dict(feature=n,retained=n in columns[chosen['candidate']],coefficient=(models[chosen['candidate']]['coefficients'][columns[chosen['candidate']].index(n)] if n in columns[chosen['candidate']] else 0.),energy_unit=UNIT) for n in names['extended_all'][12:]])
    save('fitted-regression-models.json',dict(models=models,features=columns,train_ids=[ids[i] for i in tr],reference_magnitude=reference_m,energy_definition='equal 4x4 k mean of sum of lowest 288 spinor generalized eigenvalues; NOT DFT total energy'))
    # Exact previously used first-great-circle input; no regenerated directions.
    plan=load(ROOT/'control/energy-validation-20261009-v1/energy-plan.json');graph=protect(Path(plan['circle_graph']))
    with zipfile.ZipFile(graph) as z:
        moments=np.array([read_npy(z,f'{i}:magmom.npy') for i in range(73)])
        assert moments.dtype==np.float64 and np.array_equal(moments[0],moments[-1])
        assert np.array_equal(moments[0],mag[ix['256']]) and np.array_equal(moments[:,1:],np.broadcast_to(moments[0,1:],moments[:,1:].shape))
    circle_v=np.array([to_cartesian(m)[:9] for m in moments]);assert np.max(abs(np.linalg.norm(circle_v,axis=2)-np.linalg.norm(circle_v[0],axis=1)))<1e-12
    CF=features(circle_v);curves={};curvestats=[]
    for name in models:
        fx=CF[name] if name in CF else CF['extended_all'][:,[names['extended_all'].index(n) for n in columns[name]]]
        curve=predict(fx,models[name]);assert abs(curve[0]-predictions[name][ix['256']])<1e-9
        curves[name]=curve.tolist();curvestats.append(dict(model=name,kind='regression',sampling='grid4x4-fitted reference',**spectral(curve),energy_unit=UNIT))
    for m in plan['models']:
        label=m['label'];path=Path(m['jobs']['circle']['directory']).parent/'grid4x4-energy.csv';r=rows(path)
        theta=np.array([float(x['theta_deg']) for x in r]);assert np.array_equal(theta,np.arange(73)*5)
        curve=np.array([float(x['E']) for x in r]);assert abs(curve[0]-curve[-1])<1e-9
        curves[label]=curve.tolist();curvestats.append(dict(model=label,kind='neural',sampling='grid4x4',**spectral(curve),energy_unit=UNIT))
    assert set(neural)<=set(curves)
    write('reference-and-original12-curve-Fourier.csv',curvestats)
    save('core-state.json',dict(choice=choice,neural_models=neural,display_names=display,metrics=metrics,curves=curves,curve_stats=curvestats,reference_magnitude=reference_m,coefficients=coeffrows,model_designs=models))
    save('source-hashes-before.json',protected)
    print('CORE COMPLETE',json.dumps(dict(choice=choice,regression_metrics=[r for r in metrics if r['kind']=='regression']),ensure_ascii=False),flush=True)
def finish():
    state=json.loads((OUT/'core-state.json').read_text());choice=state['choice'];curves={k:np.array(v) for k,v in state['curves'].items()};curve_stats=state['curve_stats'];seedentries=json.loads((C/'seed-submission.json').read_text());seedrows=[]
    protected.update(json.loads((OUT/'source-hashes-before.json').read_text()));protected.update(json.loads((C/'seed-source-hashes.json').read_text()))
    for entry in seedentries:
        folder=Path(entry['directory']);summary=json.loads((folder/'summary.json').read_text());s=next(r for r in summary['results'] if r['sampling']=='grid4x4');r=list(csv.DictReader((folder/'grid4x4-energy.csv').open()));curve=np.array([float(x['E']) for x in r]);curves[entry['label']]=curve
        stats=dict(model=entry['label'],kind='neural_new_seed',sampling='grid4x4',**spectral(curve),energy_unit=UNIT);curve_stats.append(stats)
        assert abs(stats['k1_amplitude']-s['k1_amplitude'])<1e-12
        seedrows.append({**entry,**s})
    cvrows=list(csv.DictReader((OUT/'cross-validation-results.csv').open()))
    bestpure=min([r for r in cvrows if r['candidate'] in ['cos_shell_only','dot_shell_only']],key=lambda r:float(r['mean_RMSE']))['candidate']
    choice['best_pure_bilinear']=bestpure
    refs=[bestpure,choice['best_bilinear'],choice['selected_extended']];neural=state['neural_models'];metrics={r['model']:r for r in state['metrics']};rankrows=[];corrrows=[]
    for reference in refs:
        ref=curves[reference][:72];ref=ref-ref.mean();distances={}
        for label in neural+[r['label'] for r in seedentries]:
            curve=curves[label][:72];dist=float(np.sqrt(np.mean((curve-curve.mean()-ref)**2)));distances[label]=dist
        rank={name:i+1 for i,name in enumerate(sorted(neural,key=lambda m:distances[m]))}
        for label in sorted(distances,key=lambda m:distances[m]):rankrows.append(dict(reference=reference,model=label,rank_among_original12=rank.get(label),centered_curve_RMSE=distances[label],validation_matrix_MAE=metrics[label]['validation_matrix_MAE'] if label in metrics else next(r['validation_mae'] for r in seedentries if r['label']==label),pair_absolute_error_median=metrics[label]['pair_absolute_error_median'] if label in metrics else None,pair_absolute_error_P90=metrics[label]['pair_absolute_error_P90'] if label in metrics else None,energy_unit=UNIT))
        for group,mm in [('all',neural),('short',[m for m in neural if m.endswith('short')]),('long',[m for m in neural if m.endswith('long')])]:
            for outcome in ['validation_matrix_MAE','pair_absolute_error_median','pair_absolute_error_P90','pair_absolute_error_mean']:
                rho,p=spearmanr([distances[m] for m in mm],[metrics[m][outcome] for m in mm]);corrrows.append(dict(reference=reference,group=group,model_count=len(mm),outcome=outcome,Spearman_rho=float(rho),two_sided_descriptive_p=float(p)))
    write('curve-proximity-ranking.csv',rankrows);write('curve-ranking-metric-Spearman.csv',corrrows);write('all-curve-Fourier.csv',curve_stats)
    write('all-curve-values.csv',[dict(model=k,theta_deg=i*5,E=float(v[i]),E_centered=float(v[i]-v[:72].mean()),energy_unit=UNIT) for k,v in curves.items() for i in range(73)])
    # One figure with both reference curves and all original/finished-seed curves.
    from matplotlib.font_manager import FontProperties,fontManager
    subset_font=C/'NotoSansSC-unit-subset.ttf';fontManager.addfont(str(subset_font))
    chinese_font=FontProperties(family=[FontProperties(fname=str(subset_font)).get_name(),'DejaVu Sans'])
    fig,axes=plt.subplots(1,2,figsize=(16,6.4),sharex=True,sharey=True);colors=plt.get_cmap('tab10');family={'G96':0,'G128':1,'G160':2,'B12':3,'B16':4,'B20':5}
    for stage,ax in zip(['short','long'],axes):
        for label in neural:
            if not label.endswith(stage):continue
            v=curves[label];ax.plot(np.arange(73)*5,v-v[:72].mean(),label=label,color=colors(family[label.split('-')[0]]),linewidth=1.3,alpha=.8)
        for reference,label,style,col in [(refs[0],'Pure bilinear Heisenberg',':','#666666'),(refs[1],'Prior full-feature reference','--','black'),(refs[2],'Train-CV extended reference','-','black')]:
            v=curves[reference];ax.plot(np.arange(73)*5,v-v[:72].mean(),label=label,color=col,linestyle=style,linewidth=2.3)
        if stage=='short':
            for entry,col,style in zip(seedentries,['#e7298a','#66a61e'],[':',':']):
                v=curves[entry['label']];ax.plot(np.arange(73)*5,v-v[:72].mean(),label=entry['label'],color=col,linestyle=style,linewidth=1.8)
        ax.axhline(0,color='gray',linewidth=.5);ax.set_title(f'NiBr2 structure256 atom0 first great circle / {stage}');ax.set_xlabel('Rotation angle (deg)');ax.set_ylabel('E(θ) − 平均值（'+UNIT+'）',fontproperties=chinese_font);ax.set_xticks(np.arange(0,361,60));ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper right')
    fig.tight_layout();fig.savefig(OUT/'magnetic-energy-all-models-and-Heisenberg.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'magnetic-energy-all-models-and-Heisenberg.pdf',bbox_inches='tight');plt.close(fig)
    # Read current state only; don't wait for unfinished long training.
    import subprocess
    queue=subprocess.run(['squeue','-j','16650,16652','-o','%.8i %.10T %.12M %.20R'],capture_output=True,text=True)
    save('seed-completion-status.json',dict(short_completed=seedrows,long_status=queue.stdout.strip(),long_curves='not computed: training still incomplete at task finish',CPU_only=True))
    lines=['# NiBr2 海森堡基准与磁能曲线','','单位：**'+UNIT+'**。目标是4×4等权网格最低288条spinor能带之和，复用此前DFT能谱和12模型预测；它不是包含全部DFT能量项的磁性总能量。300训练结构拟合，100validation只作检验；同一此前固定500对validation结构，无剔除结构。','','## 基准误差','']
    lines+=table(['模型','能量RMSE','能量MAE','validation R²','500对误差中位数','500对误差P90','H validation MAE'],[[r['model'],r['energy_RMSE'],r['energy_MAE'],r['energy_R_squared'],r['pair_absolute_error_median'],r['pair_absolute_error_P90'],r['validation_matrix_MAE'] if r['validation_matrix_MAE'] is not None else '—'] for r in state['metrics']])
    lines+=['','完整特征回归复现前次预测（最大差<1e-9）；单位方向双线性使用两个独立壳层平均cos，完整特征再加9Ni模长和净磁化。磁矩双线性改用实际m_i·m_j无向键和。完整特征包含模长/净磁化修正，不能将整条曲线视为纯经典双线性交换曲线；图中另列纯双线性参照，其k2在浮点误差范围为零。','','## 训练内五折选择扩展项','',f'五折固定seed=20261009，每折只用该折训练部分标准化/拟合。扩展模型固定实际磁矩点积的两组双线性项及前次9模长/净磁化特征，枚举四项的16种保留组合：壳层1+3与壳层2的(m_i·m_j)²、ΣNi m_z²、ΣNi(m_x²+m_y²)。先最小化五折均值RMSE，再在最优+1标准误内选最少扩展项；validation不参与选择。最佳纯双线性（cos/dot shell-only）为 **{refs[0]}**，包含此前模长/净磁化特征的最佳回归为 **{refs[1]}**；扩展选 **{refs[2]}**，最小CV候选为{choice["minimum_CV_extended"]}。','']
    lines+=table(['候选','CV均值RMSE','CV RMSE标准误','validation R²'],[[key,float(next(r['mean_RMSE'] for r in cvrows if r['candidate']==key)),float(next(r['SE_RMSE'] for r in cvrows if r['candidate']==key)),metrics[state['display_names'][key]]['energy_R_squared']] for key in dict.fromkeys(refs+[choice['minimum_CV_extended']])])
    optional=list(csv.DictReader((OUT/'selected-optional-term-coefficients.csv').open()));lines+=['']+table(['扩展项','保留','系数'],[[r['feature'],r['retained'],float(r['coefficient'])] for r in optional])
    lines+=['','入选参考的全部系数（E=C+Σβf；这里报+β约定）：','']+table(['拟合','特征','β','平行参考磁矩时每对Ni能量'],[[r['fit'],r['feature'],r['coefficient'],r['per_pair_energy_at_parallel_reference_moments'] if r['per_pair_energy_at_parallel_reference_moments'] is not None else '—'] for r in state['coefficients'] if r['fit'] in refs])
    lines+=['',f'每壳层54条有向边=27对无向Ni键；第1/3壳层在本3×3周期超胞中使用的无向原子对及重数完全相同，因此仅识别J1+J3、K1+K3，不能给独立J1/J3或K1/K3。以E=C−(J1+J3)S13−J2 S2+K13 Q13+K2 Q2+D_z A_z+D_xy A_xy+模长/净磁化修正定义：单位方向平均cos的J=−β/27，实际磁矩点积和的J=−β；二次项K=β。',f'训练Ni磁矩大小的中位数m_ref={state["reference_magnitude"]:.9g}（原输入磁矩单位）。单位方向模型每对平行Ni能量=β/27；实际磁矩双线性每对=β*m_ref²，双二次每对=β*m_ref⁴，均为{UNIT}；一般磁构型乘cos或cos²。单离子项按Ni而不是键计数。原磁矩单位未声明，所以含磁矩系数明确附带相应磁矩单位的逆平方/四次方。', '各项原始系数单位、截距、设计秩/奇异值见 all-regression-coefficients.csv 和 fitted-regression-models.json；Σmz²+Σmxy²=Σ|m|²，模长不是严格常数，但与模长特征存在强相关，不能把近简并方向的系数视为可靠物理各向异性测量；未保留项的零只是CV模型选择，不证明物理项为零。这里拟合的是占据带能量，不把它等同于DFT总能量的交换常数。','','## 结构256磁能曲线','','![全部曲线](magnetic-energy-all-models-and-Heisenberg.png)','','73状态=72个5°角度+精确闭合点，复用原第一条大圆及固定磁矩模长；FFT仅72独立点，振幅=2|c_k|。回归参照不需要新H或新能谱；12原模型复用4×4曲线。','']
    lines+=table(['模型','k=1振幅','k=2振幅','k≥3 RMS'],[[r['model'],r['k1_amplitude'],r['k2_amplitude'],r['higher_k_ge3_RMS']] for r in curve_stats if r['kind']!='regression' or r['model'] in refs])
    for reference in refs:
        lines+=['',f'### 参照{reference}的接近程度排序','']+table(['原12排序','模型','去均值曲线RMSE','H validation MAE','500对误差中位数','500对误差P90'],[[r['rank_among_original12'] if r['rank_among_original12'] is not None else '新seed',r['model'],r['centered_curve_RMSE'],r['validation_matrix_MAE'],r['pair_absolute_error_median'] if r['pair_absolute_error_median'] is not None else '未测',r['pair_absolute_error_P90'] if r['pair_absolute_error_P90'] is not None else '未测'] for r in rankrows if r['reference']==reference])
    lines+=['','越接近参照的排名越小；下面Spearman用距离（与排名等价），正值表示越接近参照的模型误差也越小。只有原12模型参与相关，新seed没有100结构能量对误差。','']+table(['参照','组','指标','ρ'],[[r['reference'],r['group'],r['outcome'],r['Spearman_rho']] for r in corrrows])
    lines+=['','模型到参照的接近程度只是与训练拟合基准的一致性，旋转路径上没有对应DFT标签，不能当作曲线的真实误差。','','## 第二批训练','']+table(['模型','CPU job','k1','k2','288全角度能隙范围'],[[r['label'],r['job_id'],r['k1_amplitude'],r['k2_amplitude'],f'{r["gap_min"]:.7g} – {r["gap_max"]:.7g}'] for r in seedrows])
    lines+=['','long seed43/44仍在训练，按要求跳过；没有更改训练或旧checkpoint。两个short仅补做本任务CPU新推理，N3 fp64、batch_size=1、float64磁矩，model/cache为私有复制；CPU运行和complex128预测均验证。','',queue.stdout.strip(),'','[全部数值](validation-energy-and-identical-pair-metrics.csv)、[五折结果](cross-validation-results.csv)、[曲线排序](curve-proximity-ranking.csv)、[相关](curve-ranking-metric-Spearman.csv)、[全部傅里叶](all-curve-Fourier.csv)。']
    with (OUT/'results.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    failures=[p for p,h in protected.items() if sha(p)!=h];assert not failures,failures
    save('source-integrity.json',dict(CPU_only=True,old_results_and_HANDOFF_unchanged=True,all_consumed_source_hashes_unchanged=True,source_count=len(protected),new_inference_models=2,new_H_predictions=146,new_CPU_eigensolves=146*16,original12_predictions_reused=True,source_graph_reused=True,protected_sources=protected))
    save('final-key-findings.json',dict(choice=choice,reference_Fourier=[r for r in curve_stats if r['model'] in refs],rankings=rankrows,correlations=corrrows,seed_results=seedrows,long_status=queue.stdout.strip()))
    print('FINISHED',json.dumps(dict(reference_Fourier=[r for r in curve_stats if r['model'] in refs],rankings=rankrows,correlations=corrrows,seed_results=seedrows),ensure_ascii=False),flush=True)
if __name__=='__main__':{'core':core,'finish':finish}[sys.argv[1]]()
