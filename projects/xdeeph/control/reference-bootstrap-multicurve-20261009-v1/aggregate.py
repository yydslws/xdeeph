from tasklib import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
def table(headers,data):
    def fmt(x):return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(fmt(x) for x in r)+' |' for r in data]
def main(mode):
    plan=read(C/'job-plan.json');submissions=read(C/'submissions.json');required=plan if mode=='full' else [r for r in plan if r['dependency_job'] is None]
    if mode=='preflight':
        refs=rows(OUT/'reference-Fourier-all-seven-circles.csv');assert len(refs)==21
        assert {r['circle'] for r in refs}=={'256-Ni0','265-Ni0','265-Ni4','265-Ni8','294-Ni0','294-Ni4','294-Ni8'}
        assert len(required)==18 and len(plan)==24
        print('PREFLIGHT passed: 7 circles x3 references; 18 current /24 full jobs');return
    for entry in required:
        for profile in entry['profiles']:assert (Path(entry['directory'])/profile/'summary.json').exists(),(entry['label'],profile)
        assert (Path(entry['directory'])/'source-integrity.json').exists(),entry['label']
    dest=OUT/('current-results' if mode=='current' else 'completed-results');dest.mkdir(exist_ok=False)
    refs=rows(OUT/'reference-Fourier-all-seven-circles.csv');refmap={(r['reference'],r['circle']):r for r in refs};cirows=rows(OUT/'reference-amplitude-95CI.csv')
    # Pure bilinear rotation has k2 identically zero. Preserve raw roundoff data separately.
    for r in cirows:
        if r['reference']=='cos_shell_only' and r['k']=='2':r['point_estimate']=0.;r['bootstrap_95_low']=0.;r['bootstrap_95_high']=0.
    write(dest/'reference-amplitude-95CI.csv',cirows)
    neural=[];protected=read(C/'protected-source-hashes.json')
    for entry in required:
        checked=read(Path(entry['directory'])/'source-integrity.json');assert checked['all_consumed_sources_unchanged']
        protected.update(checked['source_hashes'])
    for r in rows(OLD/'all-curve-Fourier.csv'):
        if r['kind']!='regression':neural.append(dict(model=r['model'],circle='256-Ni0',structure_id='256',target_Ni=0,k1_amplitude=float(r['k1_amplitude']),k2_amplitude=float(r['k2_amplitude']),energy_unit=UNIT))
    dtr=[]
    for entry in required:
        if entry['kind']=='DTR':
            result=read(Path(entry['directory'])/'DTR/summary.json')['result'];dtr.append(result);continue
        for profile in entry['profiles']:
            for r in rows(Path(entry['directory'])/profile/'Fourier.csv'):
                if r['sampling']!='grid4x4':continue
                assert r['all_angles_gap_positive']=='True',(entry['label'],r)
                neural.append(dict(model=r['model'],circle=r['circle'],structure_id=r['structure_id'],target_Ni=int(r['target_Ni']),k1_amplitude=float(r['k1_amplitude']),k2_amplitude=float(r['k2_amplitude']),energy_unit=UNIT))
    for basis,formal in [('G160','capacity-scan-gaussian-n160'),('G128','retrain-20261002-basis-gaussian-default128')]:
        for stage in ['short','long']:
            run=formal+('-long' if stage=='long' else '');source=ROOT/f'results/CrI3/se-taylor-v1-fp64-x64in/{run}';details=rows(source/'metrics-detail.csv');selected=[r for r in details if r['direction'] in ['tangent_1','tangent_2'] and r['partition']=='full_canonical'];assert len(selected)==8
            protected[str(source/'metrics-detail.csv')]=sha(source/'metrics-detail.csv')
            m=read(source/'manifest.json');protected[str(source/'manifest.json')]=sha(source/'manifest.json')
            dtr.append(dict(model=f'CrI3-{basis}-{stage}-seed42',material='CrI3',basis=basis,stage=stage,seed=42,DTR=float(np.mean([float(r['se']) for r in selected])),metric_version='se-taylor-v1-fp64-x64in',direction_count=8,validation_matrix_MAE=float(m['formal_row']['validation_mae']),DTR_unit='dimensionless normalized residual',CPU_only=True))
    write(dest/'all-model-all-circle-Fourier.csv',neural);write(dest/'CrI3-all-available-seeds-DTR.csv',sorted(dtr,key=lambda r:(r['basis'],r['stage'],r['seed'])))
    membership=[];ratios=[];distributions=[];models=list(dict.fromkeys(r['model'] for r in neural))
    for model in models:
        points=[r for r in neural if r['model']==model];assert len(points)==7,(model,len(points));assert len({r['circle'] for r in points})==7
        for ref in REFS:
            values=[];newvalues=[]
            for r in points:
                reference=refmap[ref,r['circle']];den=float(reference['k1_amplitude']);assert den>1e-9
                ratio=r['k1_amplitude']/den;values.append(ratio)
                if r['circle']!='256-Ni0':newvalues.append(ratio)
                ratios.append(dict(model=model,reference=ref,circle=r['circle'],model_k1=r['k1_amplitude'],reference_k1=den,k1_ratio=ratio,model_k2=r['k2_amplitude'],reference_k2=float(reference['k2_amplitude']),energy_unit=UNIT))
                ci=next(x for x in cirows if x['reference']==ref and x['circle']==r['circle'] and str(x['k'])=='1');lo=float(ci['bootstrap_95_low']);hi=float(ci['bootstrap_95_high'])
                membership.append(dict(model=model,reference=ref,circle=r['circle'],model_k1=r['k1_amplitude'],reference_k1_95_low=lo,reference_k1_95_high=hi,inside_reference_95CI=lo<=r['k1_amplitude']<=hi,energy_unit=UNIT))
            for scope,val in [('all_seven',values),('new_six',newvalues)]:distributions.append(dict(model=model,reference=ref,scope=scope,circle_count=len(val),k1_ratio_median=float(np.median(val)),k1_ratio_min=float(min(val)),k1_ratio_max=float(max(val)),ratio_unit='dimensionless'))
    write(dest/'k1-reference-ratio-per-circle.csv',ratios);write(dest/'k1-reference-ratio-distributions.csv',distributions);write(dest/'k1-reference-CI-membership-all-circles.csv',membership)
    font=ROOT/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf';fontManager.addfont(str(font));prop=FontProperties(fname=str(font))
    # Six new paths, all neural models and three train-fit references on one scientific figure.
    curve_values=[]
    for entry in required:
        if entry['kind']=='energy':
            curve_values.extend([r for r in rows(Path(entry['directory'])/'multicircle/energy-curves.csv') if r['sampling']=='grid4x4'])
    reference_values=rows(OUT/'reference-energy-curves.csv');panels=['265-Ni0','265-Ni4','265-Ni8','294-Ni0','294-Ni4','294-Ni8']
    fig,axes=plt.subplots(2,3,figsize=(16,10),sharex=True);palette=plt.get_cmap('tab10');family={name:i for i,name in enumerate(['G96','G128','G160','B12','B16','B20'])}
    for ax,circle in zip(axes.ravel(),panels):
        for model in models:
            selected=[r for r in curve_values if r['model']==model and r['circle']==circle];assert len(selected)==73
            selected.sort(key=lambda r:float(r['theta_deg']));col=palette(family[model.split('-')[0]]);style='-' if '-long' in model else '--';width=1.
            if '-seed' in model:col=palette(6+(int(model.split('seed')[1])-43));style=':';width=1.5
            ax.plot([float(r['theta_deg']) for r in selected],[float(r['E_centered']) for r in selected],color=col,ls=style,lw=width,alpha=.8,label=model)
        for ref,style,col in zip(REFS,[':','--','-'],['#777777','black','black']):
            selected=[r for r in reference_values if r['reference']==ref and r['circle']==circle];selected.sort(key=lambda r:float(r['theta_deg']));assert len(selected)==73
            ax.plot([float(r['theta_deg']) for r in selected],[float(r['E_centered']) for r in selected],color=col,ls=style,lw=2.2,label=ref)
        ax.set_title(circle);ax.set_xlabel('Rotation angle (deg)');ax.set_ylabel('E(θ)−平均值（'+UNIT+'）',fontproperties=prop);ax.set_xticks(np.arange(0,361,90));ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=8,bbox_to_anchor=(.5,.005));fig.tight_layout(rect=(0,.12,1,1));fig.savefig(dest/'six-new-magnetic-energy-curves.png',dpi=180,bbox_inches='tight');fig.savefig(dest/'six-new-magnetic-energy-curves.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,7.5),sharey=True)
    for ax,ref in zip(axes,REFS):
        for i,model in enumerate(models):
            dd=[r for r in distributions if r['model']==model and r['reference']==ref and r['scope']=='all_seven'][0];v=[r['k1_ratio'] for r in ratios if r['model']==model and r['reference']==ref]
            ax.plot([dd['k1_ratio_min'],dd['k1_ratio_max']],[i,i],color='#a7b2bd',lw=2);ax.scatter(v,[i]*len(v),s=13,color='#487ba6',alpha=.65);ax.scatter(dd['k1_ratio_median'],i,s=35,color='black',marker='|')
        ax.axvline(1,color='#c44e52',ls='--');ax.set_title(ref);ax.set_xlabel('k1 model / reference (dimensionless)');ax.set_yticks(range(len(models)));ax.set_yticklabels(models,fontsize=9);ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis();fig.suptitle('全部7个结构×原子：k1比值的中位数及范围',fontproperties=prop);fig.tight_layout();fig.savefig(dest/'k1-ratio-distributions.png',dpi=180,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5.3));x=np.arange(len(models));colors=['#444444','#4c78a8','#d62728']
    for ref,offset,col in zip(REFS,[-.2,0,.2],colors):
        ci=next(r for r in cirows if r['reference']==ref and r['circle']=='256-Ni0' and str(r['k'])=='1');lo=float(ci['bootstrap_95_low']);hi=float(ci['bootstrap_95_high']);ax.axhspan(lo,hi,color=col,alpha=.15,label=f'{ref} bootstrap 95% CI')
    ax.scatter(x,[next(r['k1_amplitude'] for r in neural if r['model']==m and r['circle']=='256-Ni0') for m in models],color='black',s=30);ax.set_xticks(x);ax.set_xticklabels(models,rotation=40,ha='right');ax.set_ylabel('k1振幅（'+UNIT+'）',fontproperties=prop);ax.set_title('NiBr2 structure256 / Ni0: reference bootstrap uncertainty');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(dest/'original-circle-reference-CI.png',dpi=180,bbox_inches='tight');plt.close(fig)
    protected.update({str(C/n):sha(C/n) for n in ['job-plan.json','input-plan.json','submissions.json']});failures=[p for p,h in protected.items() if sha(p)!=h];assert not failures,failures
    save(dest/'source-integrity.json',dict(all_protected_source_hashes_unchanged=True,HANDOFF_unchanged=True,old_results_unchanged=True,CPU_only=True,new_predictions_settings='N3 fp64 batch_size=1 float64 magnetic input',protected_source_count=len(protected),per_model_source_verifications=[str(Path(e['directory'])/'source-integrity.json') for e in required]))
    pending=[r for r in submissions if r['dependency'] is not None] if mode!='full' else []
    save(dest/'completion.json',dict(mode=mode,parts_1_2_complete=True,part_3_complete=mode=='full',NiBr2_models=len(models),circles_per_model=7,CrI3_seed_models_available=len(dtr),pending_training_followups=pending))
    lines=['# 海森堡bootstrap、新增磁能曲线与seed补充','','能量单位：**'+UNIT+'**。全部CPU；新增推理N3 fp64、batch_size=1、float64磁矩，complex128输出已检查。旧结果/HANDOFF哈希未变。目标仍为4×4等权网格最低288条spinor能带和，交换项是该能量的经验拟合参数。','','## 1 参照bootstrap不确定度','','300训练结构有放回抽300个，1000次，seed20261010，三种模型用相同重采样索引；每次重新拟合/训练标准化。保持此前模型形式与选定扩展项不变；未在bootstrap中重新进行CV项选择。95%区间为逐点百分位数2.5/97.5%，不包含模型形式选择、DFT标签和神经网络seed的不确定度。','']
    lines+=table(['参照','k','点估计','95%下界','95%上界'],[[r['reference'],r['k'],float(r['point_estimate']),float(r['bootstrap_95_low']),float(r['bootstrap_95_high'])] for r in cirows if r['circle']=='256-Ni0'])
    lines+=['','纯双线性沿固定模长单原子大圆的k2解析上恒为0；这里报告[0,0]，raw bootstrap FFT中的约1e-17和直接能量FFT中的约1e-13是浮点舍入，不作为物理不确定度。纯双线性只含单位方向双线性交换；完整特征回归还含9个Ni模长与净磁化；扩展模型含实际磁矩双线性交换、同样的模长/净磁化特征和CV保留的壳层1+3双二次项。','','![CI](original-circle-reference-CI.png)','']
    lines+=table(['模型','k1','纯双线性区间内','完整特征区间内','扩展区间内'],[[model,next(r['model_k1'] for r in membership if r['model']==model and r['circle']=='256-Ni0')]+[next(r['inside_reference_95CI'] for r in membership if r['model']==model and r['reference']==ref and r['circle']=='256-Ni0') for ref in REFS] for model in models])
    lines+=['','## 2 新增两结构×三Ni','','从此前4个正式validation结构中预先取265、294，各取Ni0、Ni4、Ni8，优先复用已有正式图缓存；未按本次曲线振幅筛选。这是便利样本，不是随机代表性样本，265在此前能量误差分析中较小。每个原子用原始磁矩方向与tangent_basis选择的首个Cartesian轴投影切向量张成第一大圆；72个5°角度+精确闭合点。只旋转选定Ni方向，所有原子模长、其他原子方向、几何及S不变。与旧结构256–Ni0合计7条曲线；同时提供仅新增6条的分布。FFT只用72独立角度，振幅2|c_k|。每个模型都检查所有角度在填充288处有正全局能隙。','','![ratio distributions](k1-ratio-distributions.png)','']
    lines+=['![six curves](six-new-magnetic-energy-curves.png)','']+table(['模型','参照','7条比值中位数','范围'],[[r['model'],r['reference'],r['k1_ratio_median'],f'{r["k1_ratio_min"]:.7g} – {r["k1_ratio_max"]:.7g}'] for r in distributions if r['scope']=='all_seven'])
    lines+=['','[所有模型×结构×原子的k1/k2](all-model-all-circle-Fourier.csv)、[三参照对应值](../reference-Fourier-all-seven-circles.csv)、[逐曲线比值](k1-reference-ratio-per-circle.csv)、[全部7条与新增6条的分布](k1-reference-ratio-distributions.csv)、[逐曲线CI判断](k1-reference-CI-membership-all-circles.csv)。比值用参照点估计为分母；不把单一路径/汇总特征回归参照当作该路径的DFT真值。','','## 3 NiBr2 long及CrI3 seed','','CrI3无重叠S，严格只测se-taylor-v1-fp64-x64in DTR：原4validation结构×2切向方向，固定H(0)三次Taylor拟合的归一化残差算术平均，DTR为无量纲，和能量单位不同。seed42复用既有fp64-x64in预测/指标；新seed CPU推理使用同一84状态输入和同一loss/shape/canonical masks及评分代码。','']
    lines+=table(['CrI3配置','seed','validation H MAE','DTR（无量纲）'],[[r['basis']+'-'+r['stage'],r['seed'],r['validation_matrix_MAE'],r['DTR']] for r in sorted(dtr,key=lambda r:(r['basis'],r['stage'],r['seed']))])
    if pending:lines+=['','尚未完成训练的6个long seed分析已实提交afterok作业；下面是实际job编号，完成前不填结果。','']+table(['任务','CPU分析job','依赖'],[[r['label'],r['job_id'],r['dependency']] for r in pending])
    else:lines+=['','NiBr2 long seed43/44已加入全部7条曲线、CI判断及比值分布；CrI3两配置×short/long×seed42/43/44共12项DTR全部完成。']
    lines+=['','[完成状态](completion.json)、[源文件核验](source-integrity.json)。']
    (dest/'results.md').open('x').write('\n'.join(lines)+'\n')
    print('AGGREGATION COMPLETE',json.dumps(dict(mode=mode,NiBr2_models=len(models),CrI3_seed_models=len(dtr),ratio_summary=[r for r in distributions if r['reference']=='extended_1000' and r['scope']=='all_seven']),ensure_ascii=False),flush=True)
if __name__=='__main__':main(sys.argv[1])
