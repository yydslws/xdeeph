"""Net-energy and endpoint diagnostics from saved scalar/metadata tables only."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import csv
import hashlib
import json
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np

E=Path(__file__).resolve().parents[1]
R=E.parents[1]
O=E/'supplementary/followup-v3'
HASHES={}
SEED=20261018
NBOOT=2000


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p,kind='json'):
    p=Path(p);raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if str(p) in HASHES and HASHES[str(p)]!=digest:
        raise RuntimeError('Source changed during analysis: '+str(p))
    HASHES[str(p)]=digest
    if kind=='text':
        return raw.decode()
    return json.loads(raw) if kind=='json' else list(csv.DictReader(raw.decode().splitlines()))


def save(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def reg(x,y,w=None):
    w=np.ones(len(x)) if w is None else np.asarray(w,float)
    if np.count_nonzero(w)<3:
        return None
    xm,ym=np.average(x,weights=w),np.average(y,weights=w)
    xc,yc=x-xm,y-ym;den=np.sum(w*xc*xc);sst=np.sum(w*yc*yc)
    if min(den,sst)<=1e-24:
        return None
    slope=np.sum(w*xc*yc)/den
    return dict(slope=float(slope),intercept_meV=float(ym-slope*xm),R2=float(1-np.sum(w*(yc-slope*xc)**2)/sst))


def ci(v):
    a=np.array([x for x in v if x is not None],float);a=a[np.isfinite(a)]
    return np.quantile(a,[.025,.975]).tolist() if len(a) else None


def distribution(v):
    v=np.asarray(v);v=v[np.isfinite(v)]
    q=np.quantile(v,[.25,.5,.75])
    return dict(Q1=float(q[0]),median=float(q[1]),Q3=float(q[2]),range=[float(v.min()),float(v.max())],
                percentile95=np.quantile(v,[.025,.975]).tolist())


def net_analysis(rows):
    arrays={}
    ratios={}
    for src in ['DFT','model']:
        n=np.array([(float(r[src+'_full2_eV'])-float(r[src+'_full1_eV']))*1000 for r in rows])
        f=np.array([float(r[src+'_frozen_meV']) for r in rows])
        relax=np.array([float(r[src+'_relax_meV']) for r in rows])
        assert np.allclose(n,f+relax,rtol=0,atol=1e-8)
        arrays[src]=(n,f,relax)
        keep=f!=0
        ratios[src]=dict(signed_net_over_abs_frozen=distribution(n[keep]/abs(f[keep])),
            abs_net_over_abs_frozen=distribution(abs(n[keep])/abs(f[keep])),
            zero_denominator=int(np.sum(~keep)),zero_net=int(np.sum(n==0)))
    x,fd,rd=arrays['DFT'];y,fm,rm=arrays['model']
    names=sorted(set(r['id1'] for r in rows)|set(r['id2'] for r in rows));lookup={s:i for i,s in enumerate(names)}
    a,b=[np.array([lookup[r[k]] for r in rows]) for k in ['id1','id2']]
    rng=np.random.default_rng(SEED);samples=[];included=[]
    for _ in range(NBOOT):
        counts=np.bincount(rng.integers(0,len(names),len(names)),minlength=len(names));w=counts[a]*counts[b]
        samples.append(reg(x,y,w));included.append(reg(x,y,w>0))
    xc=x-x.mean();den=xc@xc
    contribution_r=float(xc@(rm-rd)/den);contribution_f=float(xc@(fm-fd)/den)
    relax_reg=reg(rd,rm)
    amplification=float(xc@rd/den)
    beta_simple=1+(relax_reg['slope']-1)*amplification
    fit=reg(x,y)
    assert abs(fit['slope']-(1+contribution_r+contribution_f))<1e-9
    return dict(pairs=len(rows),configurations=len(names),regression=fit,
        configuration_CI95={k:ci([r[k] for r in samples if r]) for k in fit},
        inclusion_only_CI95={k:ci([r[k] for r in included if r]) for k in fit},
        valid_bootstrap=sum(r is not None for r in samples),net_to_frozen=ratios,
        decomposition=dict(relax_slope_contribution=contribution_r,frozen_slope_contribution=contribution_f,
            reconstructed_slope=1+contribution_r+contribution_f,
            DFT_frozen_plus_model_relax=reg(x,fd+rm),model_frozen_plus_DFT_relax=reg(x,fm+rd),
            relax_OLS=relax_reg,relax_uniform_slope_predicted_net_slope=float(beta_simple),
            relax_regression_residual_net_slope_contribution=float(contribution_r-(relax_reg['slope']-1)*amplification),
            covariance_amplification=amplification,
            DFT_frozen_plus_uniform_relax=reg(x,fd+relax_reg['intercept_meV']+relax_reg['slope']*rd)))


def pair_diagnostics():
    out=[]
    for p in sorted((E/'supplementary').glob('*-pairs.csv')):
        rows=read(p,'csv');name=p.name.removesuffix('-pairs.csv')
        full=net_analysis(rows)
        kept=[r for r in rows if not (r['id1']=='107' and r['id2']=='264')]
        removed=len(rows)-len(kept)
        sub=net_analysis(kept) if removed else None
        incident=[]
        for sid in ['107','264']:
            for r in rows:
                if sid not in [r['id1'],r['id2']]:
                    continue
                ndf=(float(r['DFT_full2_eV'])-float(r['DFT_full1_eV']))*1000
                nm=(float(r['model_full2_eV'])-float(r['model_full1_eV']))*1000
                incident.append(dict(endpoint=sid,id1=r['id1'],id2=r['id2'],angle_rms_deg=float(r['angle_rms_deg']),
                    DFT_net_meV=ndf,model_net_meV=nm,net_error_meV=nm-ndf,
                    DFT_relax_meV=float(r['DFT_relax_meV']),model_relax_meV=float(r['model_relax_meV']),
                    original_anomalous_pair=r['id1']=='107' and r['id2']=='264'))
        out.append(dict(name=name,full=full,without_107_264=sub,removed_pairs=removed,
                        incident_sampled_pairs=incident))
    return out


def endpoint_diagnostics(models):
    out=[]
    inventory=read(E/'geometry-inventory.json')
    assert next(r for r in inventory['summary'] if r['material']=='NiBr2')['geometry_groups']==1
    for m in models:
        if m['material']!='NiBr2' or m['id'] not in ['NiBr2-G96-long','NiBr2-B20-long']:
            continue
        cache=E/'pair-energy-cache'/m['id'];dft=E/'pair-energy-cache/NiBr2-DFT';offsets={}
        for p in sorted(cache.glob('*.json')):
            if not (dft/p.name).exists():
                continue
            offsets[p.stem]=(read(p)['full_energy_eV']-read(dft/p.name)['full_energy_eV'])*1000
        ordinary={sid:v for sid,v in offsets.items() if sid not in ['107','264']}
        median=float(np.median(list(offsets.values())))
        rows=[]
        for sid,v in offsets.items():
            rows.append(dict(configuration=sid,model_minus_DFT_meV=v,centered_endpoint_error_meV=v-median))
        if rows:
            with (O/(m['id']+'-endpoint-errors.csv')).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        result=dict(model=m['id'],cached_endpoints=len(offsets),common_offset_median_meV=median,
            ordinary_offset_distribution_meV=distribution(list(ordinary.values())),endpoints={})
        for sid in ['107','264']:
            if sid not in offsets:
                continue
            contrasts=np.array([offsets[sid]-v for v in ordinary.values()])
            rank=1+sum(abs(v-median)>abs(offsets[sid]-median) for v in offsets.values())
            result['endpoints'][sid]=dict(offset_meV=offsets[sid],centered_error_meV=offsets[sid]-median,
                absolute_centered_error_rank=rank,extra_net_only_contrasts=len(contrasts),
                abs_net_error_against_other_cached_endpoints_meV=distribution(abs(contrasts)))
        out.append(result)
    return out


def directions(rows):
    theta=np.deg2rad([float(r['theta_deg']) for r in rows]);phi=np.deg2rad([float(r['phi_deg']) for r in rows])
    return np.array([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)]).T


def magnetic_diagnostics(models):
    source=R/'results/summaries/magnetic-pairs-decomposition-20261009-v1/atom-directions-vs-group-reference.csv'
    rows=[r for r in read(source,'csv') if r['material']=='NiBr2']
    by={}
    for r in rows:
        by.setdefault(r['structure_id'],[]).append(r)
    for r in by.values():
        r.sort(key=lambda a:int(a['atom_index_0based']))
    mechanism=read(R/'experiments/smoothness-figure-20261013-v1/control/magnitude-mechanism-v3.json')['NiBr2']
    read(R/'experiments/smoothness-figure-20261013-v1/control/magnitude-cliff-check-v3.md','text')
    out=[]
    for m in models:
        if m['id'] not in ['NiBr2-G96-long','NiBr2-B20-long']:
            continue
        split=read(m['split']);train=list(map(str,split['train']));assert all(s in by for s in train)
        ni=lambda sid:[r for r in by[sid] if r['atomic_number']=='28']
        tu=np.array([directions(ni(s)) for s in train]);cos=np.einsum('iak,jak->ija',tu,tu)
        rms=np.sqrt(np.mean(np.rad2deg(np.arccos(np.clip(cos,-1,1)))**2,axis=2))
        np.fill_diagonal(rms,np.inf)
        pairrms=rms[np.triu_indices(len(train),1)]
        u107,u264=[directions(ni(s)) for s in ['107','264']]
        difference=float(np.sqrt(np.mean(np.rad2deg(np.arccos(np.clip(np.sum(u107*u264,axis=1),-1,1)))**2)))
        upper=np.triu_indices(len(u107),1)
        internal=np.concatenate([np.rad2deg(np.arccos(np.clip(u@u.T,-1,1)))[upper] for u in tu])
        global_ni=[r for sid in train for r in ni(sid)]
        result=dict(model=m['id'],training_structures=len(train),training_Ni_moments=len(global_ni),
            training_LOO_nearest_configuration_RMS_range_deg=[float(rms.min(1).min()),float(rms.min(1).max())],
            training_pair_RMS_range_deg=[float(pairrms.min()),float(pairrms.max())],
            pair_107_264_RMS_deg=difference,training_pair_RMS_percentile=float(100*np.mean(pairrms<=difference)),
            training_internal_Ni_pair_angle_range_deg=[float(internal.min()),float(internal.max())],
            training_Ni_theta_range_deg=[min(float(r['theta_deg']) for r in global_ni),max(float(r['theta_deg']) for r in global_ni)],
            training_Ni_magnitude_range_muB=[min(float(r['magnitude']) for r in global_ni),max(float(r['magnitude']) for r in global_ni)],
            old_magnitude_mechanism=dict(mu=mechanism['model_magmom_mean'],sigma=mechanism['model_magmom_std'],
                centers=mechanism['centers_standardized'],width=mechanism['widths_standardized'][0]),configurations={})
        for sid in ['107','264']:
            partition=next((k for k,v in split.items() if isinstance(v,list) and sid in list(map(str,v))),'unknown')
            u=directions(ni(sid));internal_angles=np.rad2deg(np.arccos(np.clip(u@u.T,-1,1)))[upper]
            target_train=np.sqrt(np.mean(np.rad2deg(np.arccos(np.clip(np.einsum('ak,jak->ja',u,tu),-1,1)))**2,axis=1))
            atoms=[]
            for r in by[sid]:
                el=r['atomic_number'];pool=[float(q['magnitude']) for s in train for q in by[s] if q['atomic_number']==el]
                lo,hi=min(pool),max(pool);mag=float(r['magnitude'])
                item=dict(atom_index=int(r['atom_index_0based']),element='Ni' if el=='28' else 'Br',
                    magnetic_flag=int(r['magnetic_flag']),magnitude_muB=mag,
                    theta_deg=float(r['theta_deg']),phi_deg=float(r['phi_deg']),
                    training_element_magnitude_min_muB=lo,training_element_magnitude_max_muB=hi,
                    magnitude_outside_training=bool(mag<lo or mag>hi))
                if el=='28':
                    z=(mag-mechanism['model_magmom_mean'])/mechanism['model_magmom_std']
                    centers=np.array(mechanism['centers_standardized']);width=mechanism['widths_standardized'][0]
                    # Pure arithmetic using published Gaussian parameters, not a call to the embedding/model.
                    item.update(standardized_magnitude=float(z),published_Gaussian_max=float(np.exp(-(z-centers)**2/(2*width**2)).max()),
                        published_embedding_support_note='algebraic published formula only; embedding/model not called')
                atoms.append(item)
            result['configurations'][sid]=dict(partition=partition,atoms=atoms,
                Ni_magnitude_range_muB=[min(float(r['magnitude']) for r in ni(sid)),max(float(r['magnitude']) for r in ni(sid))],
                internal_Ni_pair_angle_range_deg=[float(internal_angles.min()),float(internal_angles.max())],
                nearest_training_configuration_RMS_deg=float(target_train.min()),
                nearest_training_configuration=train[int(target_train.argmin())],
                nearest_distance_percentile_vs_training_LOO=float(100*np.mean(rms.min(1)<=target_train.min())))
        out.append(result)
    return out


def fmt(v):
    if v is None:return 'NA'
    if isinstance(v,list):return '['+', '.join(fmt(x) for x in v)+']'
    return f'{v:.6g}'


def render(pairs,endpoints,mag):
    t='\n\n### 追加补充三：净差回归、抵消放大及107/264端点诊断\n\n'
    t+='事后amendment记录于control/predeclared.md，原预设判读、原全样本及扩样规则不变。N=E[H(m2)]−E[H(m1)]=R+F；含截距OLS，x为DFT、y为模型。按构型bootstrap2000次、seed20261018、两端重复次数乘积权重；以下回归区间均为95% percentile。\n\n'
    t+='| 模型/阶段 | 样本 | 对数/构型数 | 净差斜率（按构型95% CI） | 净差R²（按构型95% CI） | 入样对保留一次：斜率/R² CI |\n|---|---|---|---|---|---|\n'
    for r in pairs:
        for label,k in [('含异常对','full'),('仅删107→264','without_107_264')]:
            a=r[k]
            if a is None:continue
            t+='| '+' | '.join([r['name'],label,str(a['pairs'])+'/'+str(a['configurations']),fmt(a['regression']['slope'])+' '+fmt(a['configuration_CI95']['slope']),fmt(a['regression']['R2'])+' '+fmt(a['configuration_CI95']['R2']),fmt(a['inclusion_only_CI95']['slope'])+' / '+fmt(a['inclusion_only_CI95']['R2'])])+' |\n'
    t+='\n| 模型/阶段 | 样本/来源 | N/abs(F)：Q1/中位数/Q3 | abs(N)/abs(F)：Q1/中位数/Q3 | abs(N)/abs(F)：95%分位范围 |\n|---|---|---|---|---|\n'
    for r in pairs:
        for label,k in [('全样本','full'),('仅删异常对','without_107_264')]:
            if r[k] is None:continue
            for source,v in r[k]['net_to_frozen'].items():
                s=v['signed_net_over_abs_frozen'];a=v['abs_net_over_abs_frozen']
                t+='| '+' | '.join([r['name'],label+'/'+source,' / '.join(fmt(s[q]) for q in ['Q1','median','Q3']),' / '.join(fmt(a[q]) for q in ['Q1','median','Q3']),fmt(a['percentile95'])])+' |\n'
    t+='\n比例的分母是该来源自己的abs(F)；带符号净差跨对可正可负，故另列绝对比例，不能用接近零的带符号中位数推断每对都抵消干净。逐对能量恒等式N=F+R已核验。\n\n'
    t+='**3–4% relax偏差与净差/J的关系。** 采用精确统计分解 β_net=1+Cov(N_DFT,R_model−R_DFT)/Var(N_DFT)+Cov(N_DFT,F_model−F_DFT)/Var(N_DFT)。以下两项是斜率增减量，可以有相反符号，不是误差概率。\n\n'
    t+='| 模型/阶段 | 样本 | relax斜率 | relax误差对净差斜率的增量 | frozen误差增量 | 仅保留relax误差时的净差斜率 | 仅保留frozen误差时的净差斜率 | Cov(N_DFT,R_DFT)/Var(N_DFT) | 用relax单一OLS偏差预测的净差斜率 |\n|---|---|---|---|---|---|---|---|---|\n'
    for r in pairs:
        for label,k in [('全样本','full'),('仅删异常对','without_107_264')]:
            if r[k] is None:continue
            d=r[k]['decomposition']
            t+='| '+' | '.join([r['name'],label,fmt(d['relax_OLS']['slope']),fmt(d['relax_slope_contribution']),fmt(d['frozen_slope_contribution']),fmt(d['DFT_frozen_plus_model_relax']['slope']),fmt(d['model_frozen_plus_DFT_relax']['slope']),fmt(d['covariance_amplification']),fmt(d['relax_uniform_slope_predicted_net_slope'])])+' |\n'
    t+='\n旧NiBr2 J13/DFT参考为G96-long42约0.724、B20-long约0.704（来源：ni3d-onsite-shift-20261012-v1/results.md，109–288价带、旧k网格和训练构型口径）。本节是全部占据态、8×8网格及分层结构对上的净差OLS；它不等于上述J13拟合，不由斜率相近直接证明相同机制。\n'
    for r in pairs:
        if r['without_107_264']:
            a=r['without_107_264'];d=a['decomposition']
            t+='\n'+r['name']+'删异常对后：relax偏差 '+fmt(100*(d['relax_OLS']['slope']-1))+'%，实际净差斜率 '+fmt(a['regression']['slope'])+'；单一relax斜率偏差假设预测 '+fmt(d['relax_uniform_slope_predicted_net_slope'])+'，完整relax误差单独作用则为 '+fmt(d['DFT_frozen_plus_model_relax']['slope'])+'。'
            t+=('净差实际偏小，与旧J偏小同向；但其量级与旧J仍须按不同定义区分。' if a['regression']['slope']<1 else '净差实际未表现为斜率偏小，因此不能把relax的3–4%低估直接当作旧J偏小的充分解释。')
            t+='是否会被抵消放大取决于误差与净差信号的协方差；比值大小或relax一条回归斜率本身不足以判断。\n'
    ni=[r for r in pairs if r['name'].startswith('NiBr2') and r['name'].endswith('-500') and r['without_107_264']]
    if ni:
        t+='\n直接回答：**将relax统一缩放3–4%这一假设本身不足以解释净差/J的约20–30%低估；实际保存的、随构型变化的relax误差则几乎解释了本批净差斜率低估的全部。** '
        for r in ni:
            a=r['without_107_264'];d=a['decomposition']
            t+=r['name']+'的净差低估 '+fmt(100*(1-a['regression']['slope']))+'%，而单一relax斜率偏差预测仅 '+fmt(100*(1-d['relax_uniform_slope_predicted_net_slope']))+'%；frozen误差的净差斜率增量仅 '+fmt(100*d['frozen_slope_contribution'])+' 个百分点。'
            t+='相对于relax自身OLS的非统一残差又贡献 '+fmt(100*d['relax_regression_residual_net_slope_contribution'])+' 个净差斜率百分点。'
        t+='这支持“误差在大项抵消后留下偏小净差”的方向和量级，但旧J13与本样本净差OLS定义不同，不能宣称已精确解释旧J的全部数值或建立因果。\n'
    t+='\n**107还是264：原配对证据与独立端点检查。**\n\n'
    t+='| 模型/阶段 | 端点 | 原样本关联对 | 夹角差RMS(°) | DFT净差 / 模型净差 / 误差(meV) |\n|---|---|---|---|---|\n'
    for r in pairs:
        for v in r['incident_sampled_pairs']:
            t+='| '+' | '.join([r['name'],v['endpoint'],v['id1']+'→'+v['id2'],fmt(v['angle_rms_deg']),fmt(v['DFT_net_meV'])+' / '+fmt(v['model_net_meV'])+' / '+fmt(v['net_error_meV'])])+' |\n'
    t+='\n500对中107除异常对外还有107→211，264没有其它关联对。故不能谎称原样本已经多对验证264。下面额外利用同一几何、同来源的已保存端点能量，直接比较δE_i=E_model(i)−E_DFT(i)，减去可用端点δE中位数消除共同能量规范偏移；额外净差组合只用于定位，不加入主回归或原抽样，不计算新的冻结能量。\n\n'
    t+='| 模型 | 端点 | 可用端点数 | δE_i(meV) | 扣共同偏移后的端点误差(meV) | 绝对误差秩 | 对其它缓存端点的净差误差绝对值：中位数 / 范围(meV) |\n|---|---|---|---|---|---|---|\n'
    for r in endpoints:
        for sid,v in r['endpoints'].items():
            a=v['abs_net_error_against_other_cached_endpoints_meV']
            t+='| '+' | '.join([r['model'],sid,str(r['cached_endpoints']),fmt(v['offset_meV']),fmt(v['centered_error_meV']),str(v['absolute_centered_error_rank']),fmt(a['median'])+' / '+fmt(a['range'])])+' |\n'
    t+='\n定位结论：**异常主要在264的模型完整端点能量，不在107**。两个独立模型都将264列为绝对端点误差第1名，且与其它已缓存端点组合仍给出约数十eV净差误差；107的独立关联对及端点偏差没有该量级异常。这是能量层面的定位，不等于确定Hamiltonian块、推理实现或训练外推的唯一原因。\n\n'
    t+='**磁矩大小与角度是否外推。** 使用既有逐原子磁矩表，按两个模型实际split重建训练分布（不读图、不调用模型）。角度取单位方向；方位角为周期变量，不用跨±180°的数值边界判外推。\n'
    for r in mag:
        t+='\n'+r['model']+f'：训练{r["training_structures"]}构型、{r["training_Ni_moments"]}个Ni磁矩，大小范围 '+fmt(r['training_Ni_magnitude_range_muB'])+' μB；Ni极角范围 '+fmt(r['training_Ni_theta_range_deg'])+'°，训练构型对方向差RMS范围 '+fmt(r['training_pair_RMS_range_deg'])+'°。107→264的RMS='+fmt(r['pair_107_264_RMS_deg'])+'°，在训练构型对分布约第'+fmt(r['training_pair_RMS_percentile'])+'百分位。训练Ni–Ni内部夹角范围 '+fmt(r['training_internal_Ni_pair_angle_range_deg'])+'°；训练构型留一最近邻RMS范围 '+fmt(r['training_LOO_nearest_configuration_RMS_range_deg'])+'°。\n'
        t+='\n| 构型 | split | Ni大小范围(μB) | Ni–Ni内部夹角范围(°) | 最近训练构型 / RMS(°) | Ni大小越界原子（0起始） |\n|---|---|---|---|---|---|\n'
        for sid,v in r['configurations'].items():
            outside=[a for a in v['atoms'] if a['element']=='Ni' and a['magnitude_outside_training']]
            t+='| '+' | '.join([sid,v['partition'],fmt(v['Ni_magnitude_range_muB']),fmt(v['internal_Ni_pair_angle_range_deg']),v['nearest_training_configuration']+' / '+fmt(v['nearest_training_configuration_RMS_deg']),','.join(str(a['atom_index']) for a in outside) or '无'])+' |\n'
        # Same split is shared by the two models; print the full atom table once.
        if r is mag[0]:
            t+='\n逐Ni原子磁矩（两模型共用同一split；全部Ni/Br明细在results.json）：\n\n| 构型 | 原子(0起始) | 大小(μB) | θ(°) | φ(°，周期) | 大小是否超训练范围 | 旧大小标准化z | 公布Gaussian公式最大响应 |\n|---|---|---|---|---|---|---|---|\n'
            for sid,v in r['configurations'].items():
                for a in v['atoms']:
                    if a['element']!='Ni':continue
                    t+='| '+' | '.join([sid,str(a['atom_index']),fmt(a['magnitude_muB']),fmt(a['theta_deg']),fmt(a['phi_deg']),'是' if a['magnitude_outside_training'] else '否',fmt(a['standardized_magnitude']),fmt(a['published_Gaussian_max'])])+' |\n'
    t+='\n264的第5号Ni（0起始）大小1.378239989 μB，比训练下界1.378810048低约0.000570059 μB（约0.0413%），按旧公布σ约低0.386σ；相对旧均值z≈−3.421，仍在16个大小Gaussian中心−3.5至3.5的覆盖内，最大基函数响应接近1，并非远外推时“所有大小基函数接近零”的情形。107为训练构型，Ni大小均在范围内；264为test构型，方向夹角统计落在训练覆盖范围，但单变量范围/最近邻距离不能证明整个构型联合分布完全内插。Br的所有大小、角度及越界标记也单列于机器可读结果，不能只看Ni就宣称全部输入无外推。\n\n'
    t+='与旧“磁矩大小外推差/跳崖”发现的关系：旧magnitude-cliff-check-v3.md确有保存的单原子大小扫描、范围外数十eV能级变化及复推核验；该证据说明此类模型可能对大小外推敏感。当前264只是轻微越过经验训练下界，方向无明显角度范围外推，大小基函数没有全部衰减；因此它与大小敏感性在现象上相容，但**不能据此认定264异常由远外推平台机制造成**。本轮没有固定大小反事实推理或矩阵分解，因果来源仍未确定。\n\n'
    t+='表内z与Gaussian值只按旧检查公布的μ、σ及Gaussian参数做代数计算，未读取或调用当前两个模型的内部embedding，不能冒称其内部激活的直接测量。\n\n'
    t+='结果、逐端点误差表及开始/结束SHA256见supplementary/followup-v3/；已保存完整新配对阶段由原只读跟随进程刷新，旧结果与HANDOFF保持不变。\n'
    return t


def main():
    O.mkdir(exist_ok=True)
    for p in [Path(__file__),E/'control/predeclared.md',R/'HANDOFF.md']:
        HASHES[str(p)]=sha(p)
    models=read(E/'control/models.json')
    read(R/'experiments/ni3d-onsite-shift-20261012-v1/results.md','text')
    pairs=pair_diagnostics();endpoints=endpoint_diagnostics(models);mag=magnetic_diagnostics(models)
    save(O/'sha256-before.json',dict(time=now(),files=HASHES,note='Digest captured on first read before numerical use'))
    after={p:sha(Path(p)) for p in HASHES};changed=[p for p in HASHES if HASHES[p]!=after[p]]
    save(O/'sha256-after.json',dict(time=now(),files=after,changed=changed,all_unchanged=not changed))
    if changed:raise RuntimeError('Input changed: '+str(changed))
    save(O/'results.json',dict(time=now(),net_pair_diagnostics=pairs,endpoint_diagnostics=endpoints,magnetic_diagnostics=mag,seed=SEED,bootstrap=NBOOT))
    (O/'report-section.md').write_text(render(pairs,endpoints,mag))
    status=dict(checked_at=now(),done=any(r['name'].startswith('CrI3') for r in pairs),
        status='completed_for_available_saved_stages',pair_stages=[r['name'] for r in pairs],
        endpoint_energy_anomaly='264',causal_magnitude_extrapolation_explanation='not_established',
        source_hashes_unchanged=True,inference=False,diagonalization=False,training=False,new_DFT=False,
        results=str(O/'results.json'),report=str(O/'report-section.md'))
    save(O/'completion.json',status);print(json.dumps(status,ensure_ascii=False))


if __name__=='__main__':main()
