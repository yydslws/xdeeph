"""Post hoc scalar-only diagnostics. Never import research inference modules."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import csv
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np

E=Path(__file__).resolve().parents[1]
O=E/'supplementary/followup-v2'
C=E/'control'
SEED=20261018
NBOOT=2000
HASHES={}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p,kind='json'):
    p=Path(p)
    raw=p.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if str(p) in HASHES and HASHES[str(p)]!=digest:
        raise RuntimeError('Input changed: '+str(p))
    HASHES[str(p)]=digest
    return json.loads(raw) if kind=='json' else list(csv.DictReader(raw.decode().splitlines()))


def save(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def interval(v):
    a=np.asarray([q for q in v if q is not None],float)
    a=a[np.isfinite(a)]
    return np.quantile(a,[.025,.975]).tolist() if len(a) else None


def reg(x,y,w):
    w=np.asarray(w,float)
    if np.count_nonzero(w)<3:
        return None
    xc=x-np.average(x,weights=w)
    yc=y-np.average(y,weights=w)
    xx=np.sum(w*xc*xc)
    yy=np.sum(w*yc*yc)
    if min(xx,yy)<1e-24:
        return None
    slope=np.sum(w*xc*yc)/xx
    return dict(slope=float(slope),R2=float(1-np.sum(w*(yc-slope*xc)**2)/yy),
                intercept_meV=float(np.average(y,weights=w)-slope*np.average(x,weights=w)))


def pair_diagnostics():
    output=[]
    for p in sorted((E/'supplementary').glob('*-pairs.csv')):
        rows=read(p,'csv')
        name=p.name.removesuffix('-pairs.csv')
        signs={}
        for source in ['DFT','model']:
            numerator=np.array([float(r[source+'_relax_meV']) for r in rows])
            denominator=np.array([float(r[source+'_frozen_meV']) for r in rows])
            v=numerator[denominator!=0]/denominator[denominator!=0]
            q=np.quantile(v,[.25,.5,.75])
            signs[source]=dict(Q1=float(q[0]),median=float(q[1]),Q3=float(q[2]),
                negative=int(np.sum(v<0)),positive=int(np.sum(v>0)),zero=int(np.sum(v==0)),
                zero_denominator=int(np.sum(denominator==0)),
                partial_cancellation=int(np.sum((v>-1)&(v<0))),
                exact_cancellation=int(np.sum(v==-1)),over_cancellation=int(np.sum(v<-1)))
        anomalous=[r for r in rows if r['id1']=='107' and r['id2']=='264']
        ablation=dict(applicable=bool(anomalous),removed_pair_only=['107','264'])
        if anomalous:
            kept=[r for r in rows if not (r['id1']=='107' and r['id2']=='264')]
            x=np.array([float(r['DFT_relax_meV']) for r in kept])
            y=np.array([float(r['model_relax_meV']) for r in kept])
            names=sorted(set(r['id1'] for r in kept)|set(r['id2'] for r in kept))
            lookup={s:i for i,s in enumerate(names)}
            a,b=[np.array([lookup[r[k]] for r in kept]) for k in ['id1','id2']]
            rng=np.random.default_rng(SEED)
            samples=[]
            inc=[]
            for _ in range(NBOOT):
                counts=np.bincount(rng.integers(0,len(names),len(names)),minlength=len(names))
                w=counts[a]*counts[b]
                samples.append(reg(x,y,w))
                inc.append(reg(x,y,w>0))
            original=reg(np.array([float(r['DFT_relax_meV']) for r in rows]),
                         np.array([float(r['model_relax_meV']) for r in rows]),np.ones(len(rows)))
            r=anomalous[0]
            special={k:float(r[k]) for k in ['angle_rms_deg','model_relax_meV','DFT_relax_meV','model_frozen_meV','DFT_frozen_meV']}
            for source in ['DFT','model']:
                special[source+'_full_difference_meV']=(float(r[source+'_full2_eV'])-float(r[source+'_full1_eV']))*1000
                special[source+'_signed_ratio']=float(r[source+'_relax_meV'])/float(r[source+'_frozen_meV'])
            ablation.update(original=original,remaining_pairs=len(kept),configurations=len(names),
                original_pair_count=len(rows),removed_count=len(anomalous),regression=reg(x,y,np.ones(len(x))),
                configuration_CI95={k:interval([v[k] for v in samples if v]) for k in ['slope','R2','intercept_meV']},
                inclusion_only_CI95={k:interval([v[k] for v in inc if v]) for k in ['slope','R2']},
                valid_bootstrap=sum(v is not None for v in samples),special_pair=special)
        output.append(dict(name=name,pairs=len(rows),signed_ratio=signs,ablation=ablation))
    return output


def mixed_K(rows,meta,minangle,source):
    matrix=np.zeros((2,2))
    for a in range(2):
        for b in range(2):
            xx=[]
            yy=[]
            for angle in [5,10,15,20]:
                if angle<minangle:
                    continue
                group=[r for r in rows if r['kind']=='pair' and r['a']==a and r['b']==b and r['angle']==angle]
                assert len(group)==4
                xx.append(np.deg2rad(angle)**2)
                yy.append(sum(r['si']*r['sj']*r['delta_'+source+'_meV'] for r in group)/4)
            x=np.array(xx)
            matrix[a,b]=x@yy/(x@x)
    M=np.array(meta['M'])
    return float(np.sum(matrix*M)/np.sum(M*M))


def global_K(rows,minangle,source):
    rows=[r for r in rows if r['kind']=='global' and r['angle']>=minangle]
    assert len(rows)==(8 if minangle==5 else 6)
    q=np.deg2rad([r['angle']*r['sign'] for r in rows])
    y=np.array([r['delta_'+source+'_meV'] for r in rows])
    A=np.c_[q,q*q/2]
    beta=np.linalg.lstsq(A,y,rcond=None)[0]
    residual=y-A@beta
    return dict(torque_meV=float(beta[0]),K_meV=float(beta[1]),RMSE_meV=float(np.sqrt(np.mean(residual**2))),
                max_residual_meV=float(np.max(abs(residual))))


def baseline_diagnostics():
    models=read(C/'models.json')
    selection=read(C/'selection.json')
    output=[]
    for mi,m in enumerate(models):
        values=[]
        missing=[]
        for si,s in enumerate(selection[m['material']]['selected']):
            sid=s['id']
            phase='pilot' if mi in [0,8] and si<2 else 'full'
            root=E/phase/m['id']/sid
            mapping=root/'recovery.json'
            if mapping.exists():
                root=Path(read(mapping)['result_root'])
            if not (root/'completion.json').exists() or not (root/'statistics.json').exists() or not read(root/'completion.json').get('done'):
                missing.append(sid)
                continue
            d=read(root/'statistics.json')
            globalroot=E/'pilot-global'/m['id']/sid
            if (globalroot/'completion.json').exists() and read(globalroot/'completion.json').get('done'):
                gd=read(globalroot/'statistics.json')
            elif d['meta'].get('global_full_rotates_ligand_moments'):
                gd=d
            else:
                missing.append(sid+' (corrected global rotation unavailable)')
                continue
            item=dict(structure=sid)
            for cutoff,label in [(5,'main'),(10,'wide')]:
                full,frozen=[mixed_K(d['rows'],d['meta'],cutoff,src) for src in ['full','frozen']]
                gf,gz=[global_K(gd['rows'],cutoff,src) for src in ['full','frozen']]
                item[label]=dict(full=full,frozen=frozen,global_full=gf,global_frozen=gz,
                                 corrected_full=full-gf['K_meV'],corrected_frozen=frozen-gz['K_meV'])
            # Verify that the same global baseline cancels in the signed four-state contrast.
            for angle in [5,10,15,20]:
                base=next(r['delta_full_meV'] for r in gd['rows'] if r['kind']=='global' and r['angle']==angle and r['sign']==1)
                group=[r for r in d['rows'] if r['kind']=='pair' and r['angle']==angle and r['a']==0 and r['b']==0]
                before=sum(r['si']*r['sj']*r['delta_full_meV'] for r in group)/4
                after=sum(r['si']*r['sj']*(r['delta_full_meV']-base) for r in group)/4
                assert np.isclose(before,after,rtol=1e-10,atol=1e-9)
            values.append(item)
        result=dict(model=m['id'],material=m['material'],structures=len(values),expected_structures=4,
                    complete=len(values)==4,missing=missing,by_structure=values,
                    physical_baseline_corrected_mixed_K='not_identifiable_from_single_global_axis')
        if values:
            n=len(values)
            draws=np.random.default_rng(SEED).integers(0,n,(NBOOT,n))
            for label in ['main','wide']:
                a=np.array([[v[label]['full'],v[label]['frozen'],v[label]['global_full']['K_meV'],v[label]['global_frozen']['K_meV']] for v in values])
                point=a.mean(0)
                b=a[draws].mean(1)
                f,z,gf,gz=point
                numer,denom=b[:,0]-b[:,2],b[:,1]-b[:,3]
                ratio=np.divide(numer,denom,out=np.full(NBOOT,np.nan),where=abs(denom)>=.01)
                raw=np.divide(b[:,0],b[:,1],out=np.full(NBOOT,np.nan),where=abs(b[:,1])>=.01)
                baseline=gf-gz
                delta=f-z
                magnitude=abs(baseline/delta) if abs(delta)>=.01 else None
                flags=('小角度比值不可解读：基线更大' if magnitude is not None and magnitude>3 else
                       '小角度比值不可解读：基线与差同量级' if magnitude is not None and magnitude>=1/3 else
                       '基线较小；仍无法由单轴全局路径唯一物理校正')
                result[label]=dict(K_full_meV=float(f),K_frozen_meV=float(z),
                    global_full_K_meV=float(gf),global_frozen_K_meV=float(gz),
                    delta_K_meV=float(delta),baseline_relax_K_meV=float(baseline),
                    baseline_to_delta_magnitude=magnitude,diagnostic_flag=flags,
                    algebraic_subtracted_ratio=float((f-gf)/(z-gz)) if abs(z-gz)>=.01 else None,
                    algebraic_CI95=interval(ratio),valid_bootstrap=int(np.isfinite(ratio).sum()),
                    unchanged_mixed_ratio=float(f/z) if abs(z)>=.01 else None,unchanged_mixed_CI95=interval(raw),
                    corrected_denominator_CI95=interval(denom),
                    global_full_torque_mean_meV=float(np.mean([v[label]['global_full']['torque_meV'] for v in values])),
                    global_frozen_torque_mean_meV=float(np.mean([v[label]['global_frozen']['torque_meV'] for v in values])),
                    global_full_RMSE_mean_meV=float(np.mean([v[label]['global_full']['RMSE_meV'] for v in values])),
                    global_frozen_RMSE_mean_meV=float(np.mean([v[label]['global_frozen']['RMSE_meV'] for v in values])))
        output.append(result)
    return output


def fmt(v):
    if v is None:
        return 'NA'
    if isinstance(v,list):
        return '['+', '.join(fmt(x) for x in v)+']'
    return f'{v:.6g}'


def render(pairs,baselines):
    t='\n\n### 追加补充：带符号比值、异常对剔除与全局基线\n\n'
    t+='本节按看到已有结果后追加的第二份amendment执行，不改变原预设判读。只使用已保存能量；原全样本结果继续保留，剔除异常对仅作敏感性分析。\n\n'
    t+='**带符号比值** r=ΔE_relax/ΔE_frozen；r<0为方向相反、relax抵消frozen，r>0为同向叠加；r<−1为过度抵消并使总能量差反号。\n\n'
    t+='| 模型/阶段 | 来源 | Q1 | 中位数 | Q3 | 反向抵消对数 | 同向叠加对数 | 零值/零分母 | 部分/完全/过度抵消 |\n|---|---|---|---|---|---|---|---|---|\n'
    for r in pairs:
        for source,v in r['signed_ratio'].items():
            t+='| '+' | '.join([r['name'],source,fmt(v['Q1']),fmt(v['median']),fmt(v['Q3']),str(v['negative']),str(v['positive']),str(v['zero'])+'/'+str(v['zero_denominator']),'/'.join(str(v[k]) for k in ['partial_cancellation','exact_cancellation','over_cancellation'])])+' |\n'
    t+='\n分位数描述逐对分布，不是中位数的置信区间；DFT与模型使用同一批完整配对，未分析运行中子集。\n\n'
    t+='**只剔除107→264这一对**，保留两构型其它关联对；按构型bootstrap 2000次、seed20261018、重复数乘积权重、含截距OLS。\n\n'
    t+='| 模型/阶段 | 保留对数/构型数 | 斜率 | 按构型95% CI | R² | 按构型95% CI | 入样仅保留一次：斜率/R²区间 |\n|---|---|---|---|---|---|---|\n'
    for r in pairs:
        a=r['ablation']
        if not a['applicable']:
            t+='| '+r['name']+' | 不适用：无此对 | NA | NA | NA | NA | NA |\n'
            continue
        t+='| '+' | '.join([r['name'],str(a['remaining_pairs'])+'/'+str(a['configurations']),fmt(a['regression']['slope']),fmt(a['configuration_CI95']['slope']),fmt(a['regression']['R2']),fmt(a['configuration_CI95']['R2']),fmt(a['inclusion_only_CI95']['slope'])+' / '+fmt(a['inclusion_only_CI95']['R2'])])+' |\n'
    for r in pairs:
        a=r['ablation']
        if a['applicable']:
            s=a['special_pair']
            t+='\n'+r['name']+f'：107→264夹角差RMS={s["angle_rms_deg"]:.6g}°，位于[0,60)°档，并非最大的角差。'
            t+=f'DFT/模型 ΔE_frozen={s["DFT_frozen_meV"]:.6g}/{s["model_frozen_meV"]:.6g} meV，ΔE_relax={s["DFT_relax_meV"]:.6g}/{s["model_relax_meV"]:.6g} meV，完整端点能量差 E2−E1={s["DFT_full_difference_meV"]:.6g}/{s["model_full_difference_meV"]:.6g} meV；带符号比值={s["DFT_signed_ratio"]:.6g}/{s["model_signed_ratio"]:.6g}。'
            t+='异常集中在模型完整端点差/relax的数十eV量级，冻结能量差与DFT相近；只能据保存标量定位到这些量，不能推断矩阵块或特定机制。\n'
    t+='\n**全局基线扣除的定义及局限。** 每构型用±5/10/15/20°拟合 E_global(q)−E0=τq+K_global q²/2；保留奇转矩。表中R_sub=(mean K_full−mean K_global,full)/(mean K_frozen−mean K_global,frozen)，每胞直接相减；局部与全局在同一构型内配对，按构型成组bootstrap2000次，95% percentile。它是约定的**代数敏感性量，不是物理校正后的交换响应**。\n\n'
    t+='局部K来自两磁位点四符号混合差分，而全局K来自共同y轴路径；两者没有唯一映射。如果对四符号能量减同一基线，Σ(si sj)=0使基线恰好抵消，混合K与原比值严格不变（已逐结构数值核验）。仅凭一个全局轴无法确定物理上该从局部混合K扣多少。\n\n'
    t+='| 模型 | 可用/原定构型 | 原比值＝同基线混合差分扣除后比值（95% CI） | 代数R_sub（95% CI） | abs(K_global,relax/ΔK_local) | 诊断 |\n|---|---|---|---|---|---|\n'
    for r in baselines:
        if not r['structures']:
            t+='| '+r['model']+' | 0/4，不完整 | NA | NA | NA | 无已完成的成套局部/全局结果 |\n'
            continue
        v=r['main']
        t+='| '+' | '.join([r['model'],str(r['structures'])+'/4'+('' if r['complete'] else '，不完整子集'),fmt(v['unchanged_mixed_ratio'])+' '+fmt(v['unchanged_mixed_CI95']),fmt(v['algebraic_subtracted_ratio'])+' '+fmt(v['algebraic_CI95']),fmt(v['baseline_to_delta_magnitude']),v['diagnostic_flag']])+' |\n'
    t+='\n| 模型 | K_full / K_frozen | K_global,full / K_global,frozen | ΔK_local / K_global,relax | 全局拟合平均RMSE full/frozen | 10–20°代数R_sub（95% CI） |\n|---|---|---|---|---|---|\n'
    for r in baselines:
        if not r['structures']:
            continue
        v=r['main'];w=r['wide']
        t+='| '+' | '.join([r['model'],fmt(v['K_full_meV'])+' / '+fmt(v['K_frozen_meV']),fmt(v['global_full_K_meV'])+' / '+fmt(v['global_frozen_K_meV']),fmt(v['delta_K_meV'])+' / '+fmt(v['baseline_relax_K_meV']),fmt(v['global_full_RMSE_mean_meV'])+' / '+fmt(v['global_frozen_RMSE_mean_meV']),fmt(w['algebraic_subtracted_ratio'])+' '+fmt(w['algebraic_CI95'])])+' |\n'
    t+='\nK统一为meV/rad²，拟合残差为meV；较大残差意味着二阶曲率本身也是5–20°有限区间的有效量。基线/局部差的比值≥1/3就保守标“小角度比值不可解读”，>3为基线更大，不据R_sub接近0或1宣称模型学到了真实交换响应。SOC、全部配体输入磁矩转动与冻结近似均影响全局基线；全局转动不是局部磁响应应为零的对照。少于4结构的区间仅描述已完成子集，不能替代原定四结构结论。\n\n'
    t+='完整逐构型参数、bootstrap有效数、缺失构型、带符号分布及剔除结果见 supplementary/followup-v2/results.json；开始/结束SHA256在同目录。新增内容由原只读跟随进程在完整新阶段保存后刷新，原配对/补算作业不变。\n'
    return t


def main():
    O.mkdir(exist_ok=True)
    for p in [Path(__file__),C/'predeclared.md',E.parents[1]/'HANDOFF.md']:
        HASHES[str(p)]=sha(p)
    pairs=pair_diagnostics()
    baselines=baseline_diagnostics()
    save(O/'sha256-before.json',dict(time=now(),files=HASHES,note='Hashes captured at first read, before numerical analysis of each source'))
    after={p:sha(Path(p)) for p in HASHES}
    changes=[p for p in HASHES if HASHES[p]!=after[p]]
    save(O/'sha256-after.json',dict(time=now(),files=after,all_unchanged=not changes,changed=changes))
    if changes:
        raise RuntimeError('Inputs changed during analysis: '+str(changes))
    save(O/'results.json',dict(time=now(),pair_diagnostics=pairs,baseline_diagnostics=baselines,seed=SEED,bootstrap=NBOOT))
    section=render(pairs,baselines)
    v3=C/'supplementary_followup_v3.py'
    v3_status=None
    if v3.exists():
        import subprocess
        subprocess.run([os.sys.executable,'-B',str(v3)],check=True)
        section+=(E/'supplementary/followup-v3/report-section.md').read_text()
        v3_status=json.loads((E/'supplementary/followup-v3/completion.json').read_text())
    scan_status=None
    scan=C/'magnitude264_report.py'
    if scan.exists():
        import subprocess
        subprocess.run([os.sys.executable,'-B',str(scan)],check=True)
        section+=(E/'supplementary/magnitude264-scan/report-section.md').read_text()
        scan_status=json.loads((E/'supplementary/magnitude264-scan/completion.json').read_text())
    (O/'report-section.md').write_text(section)
    status=dict(checked_at=now(),done=all(r['complete'] for r in baselines) and any(r['name'].startswith('CrI3') for r in pairs),
        status='saved_result_diagnostics',pairs_completed=[r['name'] for r in pairs],
        baseline_complete_models=sum(r['complete'] for r in baselines),baseline_expected_models=len(baselines),
        missing_local={r['model']:r['missing'] for r in baselines if r['missing']},
        physical_baseline_correction_identifiable=False,source_hashes_unchanged=True,
        inference=False,diagonalization=False,training=False,new_DFT=False,
        report=str(O/'report-section.md'),results=str(O/'results.json'))
    if v3_status is not None:
        status['posthoc_v3']=v3_status
    if scan_status is not None:
        status['magnitude264_scan']=scan_status
    save(O/'completion.json',status)
    print(json.dumps(status,ensure_ascii=False))


if __name__=='__main__':
    main()
