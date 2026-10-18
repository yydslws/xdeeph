"""Saved scalar energies only. No imports from the inference/diagonalization pipeline."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MPLCONFIGDIR=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'supplementary', 'matplotlib-cache'))
import argparse
import csv
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

E = Path(__file__).resolve().parents[1]
C = E / 'control'
O = E / 'supplementary'
MODELS = {'NiBr2': ['NiBr2-G96-long', 'NiBr2-B20-long'],
          'CrI3': ['CrI3-G160-long-seed42', 'CrI3-B16-long-seed42']}
SEED, NBOOT = 20261018, 2000


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def csvout(p, rows):
    with p.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def regression(x, y, w=None):
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    if np.count_nonzero(w) < 3:
        return None
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    xc, yc = x-xm, y-ym
    den, sst = np.sum(w*xc**2), np.sum(w*yc**2)
    if den <= 1e-24 or sst <= 1e-24:
        return None
    slope = np.sum(w*xc*yc)/den
    return dict(slope=float(slope), intercept_meV=float(ym-slope*xm),
                R2=float(1-np.sum(w*(yc-slope*xc)**2)/sst))


def ci(samples):
    valid = [r for r in samples if r is not None]
    return {k: np.quantile([r[k] for r in valid], [.025, .975]).tolist()
            for k in valid[0]} if valid else None


def weighted_median(values, weights):
    good = np.isfinite(values) & (weights > 0)
    v, w = values[good], weights[good]
    if not len(v):
        return None
    ix = np.argsort(v)
    v, w = v[ix], w[ix]
    cw = np.cumsum(w)
    k = np.searchsorted(cw, cw[-1]/2, side='left')
    return float((v[k]+v[k+1])/2 if cw[k] == cw[-1]/2 and k+1 < len(v) else v[k])


def load_pairs(mat, stage):
    """Snapshot every input before use; require all selected pairs and all endpoints."""
    hashes = {}
    def read(p, kind='json'):
        raw = p.read_bytes()
        hashes[str(p)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw) if kind == 'json' else list(csv.DictReader(raw.decode().splitlines()))
    selected = read(C/f'pairs-sampled-{mat}-{stage}.csv', 'csv')
    rows_by_model, missing = {}, {}
    for model in MODELS[mat]:
        source_model = MODELS[mat][0]
        frozen = {}
        sources = [('model', model), ('DFT', source_model)]
        for source, owner in sources:
            lookup = {}
            for phase in ([500] if stage == 500 else [500, 2000]):
                taskpath = C/f'pair-tasks-{mat}-{phase}.json'
                if not taskpath.exists():
                    continue
                tasks = read(taskpath)
                for task in tasks:
                    root = E/f'pairs-{phase}'/owner/task['id']
                    cp, sp = root/'completion.json', root/'statistics.json'
                    if not cp.exists() or not sp.exists():
                        continue
                    if not read(cp).get('done'):
                        continue
                    d = read(sp)
                    if source not in d['sources']:
                        continue
                    for b, ef in zip(d['partners'], d['sources'][source]['frozen_energy_eV'], strict=True):
                        key = (d['id1'], b)
                        if key in lookup:
                            assert abs(lookup[key]-ef) < 1e-10
                        lookup[key] = ef
            frozen[source] = lookup
        rows = []
        for pair in selected:
            a, b = pair['id1'], pair['id2']
            r = dict(id1=a, id2=b, geometry=int(pair['geometry']),
                     angle_rms_deg=float(pair['angle_rms_deg']), stratum=int(pair['stratum']))
            good = True
            for source, owner in [('model', model), ('DFT', mat+'-DFT')]:
                p1, p2 = [E/'pair-energy-cache'/owner/(sid+'.json') for sid in (a,b)]
                if (a,b) not in frozen[source] or not p1.exists() or not p2.exists():
                    good = False
                    break
                e1, e2 = [read(p)['full_energy_eV'] for p in (p1,p2)]
                ef = frozen[source][a,b]
                relax, fr = (e2-ef)*1000, (ef-e1)*1000
                r.update({source+'_full1_eV': e1, source+'_full2_eV': e2,
                          source+'_frozen_eV': ef, source+'_relax_meV': relax,
                          source+'_frozen_meV': fr,
                          source+'_ratio': abs(relax/fr) if fr != 0 else None})
            if good:
                rows.append(r)
        missing[model] = len(selected)-len(rows)
        rows_by_model[model] = rows
    if any(missing.values()):
        return None, dict(material=mat, stage=stage, expected=len(selected), missing=missing), hashes
    return rows_by_model, None, hashes


def analyze(model, mat, stage, rows):
    x = np.array([r['DFT_relax_meV'] for r in rows])
    y = np.array([r['model_relax_meV'] for r in rows])
    names = sorted(set(r['id1'] for r in rows) | set(r['id2'] for r in rows))
    lookup = {s:i for i,s in enumerate(names)}
    a, b = [np.array([lookup[r[k]] for r in rows]) for k in ['id1','id2']]
    ratios = {s: np.array([r[s+'_ratio'] if r[s+'_ratio'] is not None else np.nan for r in rows]) for s in ['DFT','model']}
    reg = regression(x,y)
    pair, config, inclusion, bootrows = [], [], [], []
    medians = {s: [] for s in ratios}
    rng_pair, rng_node = [np.random.default_rng(SEED) for _ in range(2)]
    for i in range(NBOOT):
        ix = rng_pair.integers(0,len(rows),len(rows))
        pair.append(regression(x[ix],y[ix]))
        counts = np.bincount(rng_node.integers(0,len(names),len(names)), minlength=len(names))
        w = counts[a]*counts[b]
        conf, inc = regression(x,y,w), regression(x,y,w>0)
        config.append(conf)
        inclusion.append(inc)
        for s in ratios:
            m = weighted_median(ratios[s],w)
            if m is not None:
                medians[s].append(m)
        bootrows.append(dict(replicate=i, unique_pairs=int(np.count_nonzero(w)),
                             weighted_pairs=int(w.sum()),
                             slope=conf['slope'] if conf else None, R2=conf['R2'] if conf else None))
    influence = []
    residual = y-reg['intercept_meV']-reg['slope']*x
    for i,sid in enumerate(names):
        mask = (a!=i)&(b!=i)
        r = regression(x[mask],y[mask])
        influence.append(dict(configuration=sid, removed_pairs=int((~mask).sum()),
                              remaining_pairs=int(mask.sum()), slope_without=r['slope'],
                              R2_without=r['R2'], delta_slope=r['slope']-reg['slope'],
                              delta_R2=r['R2']-reg['R2'],
                              incident_residual_SSE_fraction=float(np.sum(residual[~mask]**2)/np.sum(residual**2))))
    top = {key: sorted(influence, key=lambda r:abs(r['delta_'+key]), reverse=True)[:10] for key in ['slope','R2']}
    rs = {}
    for s,v in ratios.items():
        v = v[np.isfinite(v)]
        rs[s] = dict(median=float(np.median(v)), pair_distribution_95=np.quantile(v,[.025,.975]).tolist(),
                     median_configuration_bootstrap_CI95=np.quantile(medians[s],[.025,.975]).tolist(),
                     excluded_zero_denominator=len(rows)-len(v))
    dm, mm = rs['DFT']['median'], rs['model']['median']
    judgement = ('大比值来自能带能量定义本身（自洽势平移，按磁力定理在总能量中大部分被 double-counting 抵消），不是模型缺陷'
                 if max(dm/mm,mm/dm)<2 else '模型高估了自洽响应' if dm<mm/3 else '未归入预定两类')
    stem = f'{model}-{stage}'
    csvout(O/(stem+'-pairs.csv'), rows)
    csvout(O/(stem+'-influence.csv'), influence)
    csvout(O/(stem+'-bootstrap.csv'), bootrows)
    fig, axs = plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    angle = [r['angle_rms_deg'] for r in rows]
    for ax in axs:
        sc=ax.scatter(x,y,c=angle,cmap='viridis',vmin=0,vmax=180,s=15,alpha=.8)
        ax.set_xlabel('DFT relaxation band energy (meV)')
        ax.set_ylabel('Model relaxation band energy (meV)')
        ax.grid(alpha=.2)
    axs[0].set_title('All selected pairs')
    lo,hi = np.quantile(x,[.02,.98]); ly,hy=np.quantile(y,[.02,.98])
    axs[1].set_xlim(lo-.04*(hi-lo),hi+.04*(hi-lo))
    axs[1].set_ylim(ly-.04*(hy-ly),hy+.04*(hy-ly))
    axs[1].set_title('Central 96% view (same points)')
    for ax in axs:
        lim=ax.get_xlim();xx=np.array(lim)
        ax.plot(xx,xx,'--',c='gray',lw=1,label='y=x')
        ax.plot(xx,reg['intercept_meV']+reg['slope']*xx,c='red',lw=1,label='OLS')
    axs[0].legend()
    fig.colorbar(sc,ax=axs,label='RMS magnetic direction difference (degrees)')
    fig.suptitle(f'{model}: {stage} pairs')
    fig.savefig(O/(stem+'-scatter.png'),dpi=160)
    plt.close(fig)
    ci_config=ci(config)
    result=dict(model=model,material=mat,stage=stage,pairs=len(rows),configurations=len(names),
                regression=reg,pair_bootstrap_CI95=ci(pair),configuration_bootstrap_CI95=ci_config,
                inclusion_only_configuration_CI95=ci(inclusion),
                bootstrap_valid=dict(pair=sum(r is not None for r in pair),configuration=sum(r is not None for r in config),
                                     inclusion=sum(r is not None for r in inclusion)),
                bootstrap_unique_pairs_95=np.quantile([r['unique_pairs'] for r in bootrows],[.025,.975]).tolist(),
                ratio=rs,ratio_judgement=judgement,top10=top,
                slope_significantly_below_one=ci_config['slope'][1]<1,
                DFT_block_attribution=dict(status='unavailable_saved_scalars_only',
                    reason='sampled_pairs.py saves only scalar full/frozen energies, no frozen density or first-order block contractions; workflow.py block contributions are model perturbations, not DFT configuration pairs'),
                scatter=str(O/(stem+'-scatter.png')))
    save(O/(stem+'-summary.json'),result)
    return result


def fmt(x):
    if isinstance(x,list):
        return '['+', '.join(f'{a:.6g}' for a in x)+']'
    return f'{x:.6g}'


def diagnose(r):
    """Deterministic postprocessing of this task's saved bootstrap and energy rows."""
    stem=f'{r["model"]}-{r["stage"]}'
    pairpath=O/(stem+'-pairs.csv')
    bootpath=O/(stem+'-bootstrap.csv')
    before={str(p):sha(p) for p in [pairpath,bootpath]}
    rows=list(csv.DictReader(pairpath.open()))
    reg=r['regression']
    residual=np.array([float(t['model_relax_meV'])-reg['intercept_meV']-reg['slope']*float(t['DFT_relax_meV']) for t in rows])
    index=int(np.argmax(residual**2))
    worst=rows[index]
    names=sorted(set(t['id1'] for t in rows)|set(t['id2'] for t in rows))
    a,b=[names.index(worst[k]) for k in ['id1','id2']]
    node_rng=np.random.default_rng(SEED)
    pair_rng=np.random.default_rng(SEED)
    present=[]
    pair_present=[]
    for _ in range(NBOOT):
        counts=np.bincount(node_rng.integers(0,len(names),len(names)),minlength=len(names))
        present.append(bool(counts[a]>0 and counts[b]>0))
        pair_present.append(bool(index in pair_rng.integers(0,len(rows),len(rows))))
    bs=list(csv.DictReader(bootpath.open()))
    modes={}
    for include in [False,True]:
        values=[float(t['R2']) for t,keep in zip(bs,present) if keep==include and t['R2']]
        modes['outlier_present' if include else 'outlier_absent']=dict(replicates=len(values),R2_median=float(np.median(values)),R2_CI95=np.quantile(values,[.025,.975]).tolist())
    r['outlier_diagnostic']=dict(id1=worst['id1'],id2=worst['id2'],
        angle_rms_deg=float(worst['angle_rms_deg']),
        DFT_relax_meV=float(worst['DFT_relax_meV']),model_relax_meV=float(worst['model_relax_meV']),
        DFT_ratio=float(worst['DFT_ratio']),model_ratio=float(worst['model_ratio']),
        residual_SSE_fraction=float(residual[index]**2/np.sum(residual**2)),
        configuration_bootstrap_pair_present_fraction=float(np.mean(present)),
        pair_bootstrap_pair_present_fraction=float(np.mean(pair_present)),conditional_configuration_R2=modes)
    after={p:sha(Path(p)) for p in before}
    assert before==after
    save(O/(stem+'-diagnostic-hashes.json'),dict(time=now(),before=before,after=after,all_unchanged=True,code_sha256=sha(Path(__file__))))
    save(O/(stem+'-summary.json'),r)


def render(results, pending):
    ni=[r for r in results if r['material']=='NiBr2' and r['stage']==500]
    first=('NiBr2 同一批500对的 DFT 自身 relax/frozen 比值中位数为 '+fmt(ni[0]['ratio']['DFT']['median'])+'，'
           '模型为 '+ '、'.join(fmt(r['ratio']['model']['median']) for r in ni)+'，因此本次配对比值'+
           ('也是几十倍。' if ni[0]['ratio']['DFT']['median']>=10 else '不是几十倍，不能与局部曲率的几十倍比值混为一谈。')) if ni else 'NiBr2 完整500对尚未保存齐。'
    second='按构型 bootstrap 后，'+ '；'.join(r['model']+' 的斜率95%区间 '+fmt(r['configuration_bootstrap_CI95']['slope'])+('，仍显著小于1' if r['slope_significantly_below_one'] else '，不能判为显著小于1') for r in ni)+'（单几何内描述性比较）。'
    text='\n\n## 补充分析\n\n'+first+'\n'+second+'\n\n'
    text+='事后追加时间见 control/predeclared.md；看到NiBr2 500对后制定，不改变原预设判读及扩样规则。能量均为固定电子数能带能量；本节斜率与R²以按构型区间为准。\n\n'
    text+='按参与配对的构型有放回抽样，保留两端均入样的对，重复数乘积为权重；2000次、seed=20261018。另报每对仅保留一次的入样敏感性区间。所有95% CI为percentile区间，ratio的逐对95%分位范围另列，不与中位数CI混用。\n\n'
    for r in results:
        text+=f'### {r["model"]}：{r["stage"]}对，{r["configurations"]}构型\n\n'
        text+='| 来源 | 比值中位数 | 逐对95%分位范围 | 中位数按构型95% CI | 零分母排除 |\n|---|---|---|---|---|\n'
        for source in ['DFT','model']:
            v=r['ratio'][source]
            text+='| '+' | '.join([source,fmt(v['median']),fmt(v['pair_distribution_95']),fmt(v['median_configuration_bootstrap_CI95']),str(v['excluded_zero_denominator'])])+' |\n'
        text+='\n按用户补充阈值的解释标签：'+r['ratio_judgement']+'。比值相近本身只支持能带定义解释的一致性，未直接检验总能量中的double-counting抵消，也不排除斜率/散点残差所见模型误差。\n\n'
        text+='| 统计量 | 点估计 | 原按对95% CI | 按构型95% CI（主） | 入样仅保留一次95% CI |\n|---|---|---|---|---|\n'
        for k in ['slope','R2']:
            text+='| '+' | '.join([k,fmt(r['regression'][k]),fmt(r['pair_bootstrap_CI95'][k]),fmt(r['configuration_bootstrap_CI95'][k]),fmt(r['inclusion_only_configuration_CI95'][k])])+' |\n'
        text+='\n有效bootstrap次数：'+json.dumps(r['bootstrap_valid'])+'；按构型保留下来的唯一对数95%范围 '+fmt(r['bootstrap_unique_pairs_95'])+'。\n\n'
        for key in ['slope','R2']:
            text+='按 |Δ'+key+'| 排序的前10个构型（删除该构型的所有关联对）：\n\n'
            text+='| 构型 | 删去对数 | 删除后斜率 | Δ斜率 | 删除后R² | ΔR² | 所关联对残差SSE份额 |\n|---|---|---|---|---|---|---|\n'
            for t in r['top10'][key]:
                text+='| '+' | '.join([t['configuration'],str(t['removed_pairs']),*[fmt(t[k]) for k in ['slope_without','delta_slope','R2_without','delta_R2','incident_residual_SSE_fraction']]])+' |\n'
        top=r['top10']['R2'][0]
        text+=f'\n最大R²影响构型为 {top["configuration"]}：关联 {top["removed_pairs"]} 对，贡献残差平方和 {100*top["incident_residual_SSE_fraction"]:.3g}%；删除后 R² 从 {r["regression"]["R2"]:.6g} 变为 {top["R2_without"]:.6g}。共享端点的异常对会随该构型整体进入或退出样本，导致低R²与高R²两种拟合状态，原按对重采样拆散了这种相关性；散点及逐构型删除结果用于区分异常响应与整体斜率偏差。\n\n'
        d=r['outlier_diagnostic']
        text+=f'最大残差对为 **{d["id1"]}→{d["id2"]}**，夹角差RMS {d["angle_rms_deg"]:.4g}°：DFT ΔE_relax={d["DFT_relax_meV"]:.6g} meV，模型={d["model_relax_meV"]:.6g} meV；该对比值分别为 {d["DFT_ratio"]:.6g} 和 {d["model_ratio"]:.6g}。它占总残差SSE的 {100*d["residual_SSE_fraction"]:.4g}%，是中位数比值无法揭示的局部模型大误差。按构型bootstrap中该对入样比例为 {d["configuration_bootstrap_pair_present_fraction"]:.4g}，原按对为 {d["pair_bootstrap_pair_present_fraction"]:.4g}。\n\n'
        text+='| 按构型bootstrap子集 | 重复次数 | R²中位数 | R²的95%分位区间 |\n|---|---|---|---|\n'
        for label,v in d['conditional_configuration_R2'].items():
            text+='| '+' | '.join([label,str(v['replicates']),fmt(v['R2_median']),fmt(v['R2_CI95'])])+' |\n'
        text+='\n以上是影响诊断，不从主回归删掉异常对，不根据诊断重新筛样；现有标量结果不能定位这对误差的Hamiltonian块来源。\n\n'
        text+='![DFT与模型自洽响应，按磁矩方向夹角差RMS着色]('+r['scatter']+')\n\n'
    text+='### DFT一阶块归因及未完成项\n\n'
    text+='DFT ΔE_relax 的一阶块归因为 **NA，未完成**：已保存的配对统计只有完整/冻结能量标量，没有冻结态密度矩阵或 TrρδH 的逐块收缩。原第3步的 energy-block-contributions.csv 是模型扰动路径归因，不能充作DFT同构型对归因。因此无法确认 DFT 是否也由 NiBr2 Br p / Ni d、CrI3 Cr p 的自旋无关 onsite 标量主导；在本次禁止重新对角化的条件下不能补齐。\n\n'
    if pending:
        text+='CrI3等尚未齐全的阶段仅登记等待，不分析运行中子集：\n\n'
        for p in pending:
            text+='- '+p['material']+' '+str(p['stage'])+'对：'+json.dumps(p['missing'],ensure_ascii=False)+'（各模型缺少的完整可用对数）。\n'
    text+='\n机器可读结果、全部逐构型删除表、能量明细、bootstrap样本及开始/结束SHA256均在 supplementary/。未导入旧科研pipeline，未读取图或checkpoint，未推理、未对角化、未训练、未运行DFT、未修改HANDOFF或已有能量结果。\n'
    if (O/'followup-process.json').exists():
        text+='\n已启动独立的只读补充分析跟随进程（记录见 supplementary/followup-process.json）：不提交或修改Slurm作业；完整CrI3配对及原计划扩样的能量保存齐后，以同样方法追加结果。原协调器若重写report/completion，跟随进程从本任务独立保存的补充结果恢复追加节和supplementary字段；DFT块归因仍保持NA。\n'
    return text


def publish():
    text=(O/'report-section.md').read_text()
    extension=O/'followup-v2/report-section.md'
    if extension.exists():
        text+=extension.read_text()
    report=E/'report.md'
    current=report.read_text()
    if text not in current:
        # Replace only this task's generated suffix; retain the main report verbatim.
        marker='\n\n## 补充分析\n\n'
        prefix=current.split(marker,1)[0] if marker in current else current
        temporary=O/'report-publication.tmp'
        temporary.write_text(prefix+text)
        if report.read_text()==current:
            os.replace(temporary,report)
    cp=E/'completion.json'
    original=cp.read_text()
    completion=json.loads(original)
    supplementary=json.loads((O/'completion.json').read_text())
    extension_status=O/'followup-v2/completion.json'
    if extension_status.exists():
        supplementary['posthoc_v2']=json.loads(extension_status.read_text())
    if completion.get('supplementary') != supplementary:
        completion['supplementary']=supplementary
        temporary=O/'completion-publication.tmp'
        save(temporary,completion)
        # Avoid publishing a stale top-level state when the main job just finalized.
        if cp.read_text()==original:
            os.replace(temporary,cp)


def run():
    results, pending=[] ,[]
    for stage in [500,2000]:
        for mat in MODELS:
            stamp=O/f'{mat}-{stage}-input-sha256-before.json'
            if stamp.exists():
                results.extend(json.loads((O/f'{m}-{stage}-summary.json').read_text()) for m in MODELS[mat])
                continue
            # Do not scan the unlaunched 2000 phase on each follow-up poll.
            if stage==2000 and not (E/'pairs-2000'/MODELS[mat][0]).exists():
                continue
            rows, waiting, hashes=load_pairs(mat,stage)
            if waiting:
                pending.append(waiting)
                continue
            hashes[str(Path(__file__))]=sha(Path(__file__))
            hashes[str(C/'predeclared.md')]=sha(C/'predeclared.md')
            save(O/f'{mat}-{stage}-input-sha256-start.json',dict(time=now(),files=hashes))
            batch=[analyze(model,mat,stage,rows[model]) for model in MODELS[mat]]
            after={p:sha(Path(p)) for p in hashes}
            changed=[p for p in hashes if hashes[p]!=after[p]]
            save(O/f'{mat}-{stage}-input-sha256-after.json',dict(time=now(),files=after,changed=changed,all_unchanged=not changed))
            if changed:
                raise RuntimeError('Input changed during supplementary analysis: '+str(changed))
            save(stamp,dict(time=now(),files=hashes,all_unchanged=True))
            results.extend(batch)
    # Every completed pass also checks protected code and HANDOFF against session start.
    initial=json.loads((O/'sha256-start.json').read_text())
    authorized={str(C/'predeclared.md'),str(E/'report.md'),str(E/'completion.json')}
    live_outputs={str(E/'DFT-summary.json')}
    final={p:sha(Path(p)) for p in initial['files']}
    changed=[p for p in final if p not in authorized|live_outputs and final[p]!=initial['files'][p]]
    save(O/'sha256-end.json',dict(time=now(),files=final,authorized_append_or_field_update=sorted(authorized),
                                main_job_owned_live_outputs=sorted(live_outputs),
                                protected_changes=changed,all_protected_unchanged=not changed))
    if changed:
        raise RuntimeError('Protected input changed: '+str(changed))
    for r in results:
        if 'outlier_diagnostic' not in r:
            diagnose(r)
    section=render(results,pending)
    section_path=O/'report-section.md'
    if section_path.exists() and section_path.read_text()!=section:
        # Keep old snapshots when a subsequent completed stage becomes available.
        history=O/f'report-section-{len(list(O.glob("report-section-history-*.md"))):03d}.md'
        if any(r['material']=='CrI3' for r in results):
            history=O/f'report-section-history-{len(results):02d}.md'
            if not history.exists():
                history.write_text(section_path.read_text())
    section_path.write_text(section)
    used=sum(p.stat().st_size for p in O.rglob('*') if p.is_file())+Path(__file__).stat().st_size
    # Conservative upper bound: charge entire edited documents, plus the small
    # Matplotlib fallback cache created by the first invocation, to this task.
    used+=sum(p.stat().st_size for p in [C/'predeclared.md',E/'report.md',E/'completion.json'])
    fallback=E.parents[1]/'tmp/matplotlib-vl1ucjaz'
    used+=sum(p.stat().st_size for p in fallback.rglob('*') if p.is_file())
    if used>2*2**30:
        raise RuntimeError('Supplementary 2 GiB limit exceeded')
    status=dict(checked_at=now(),done=False,status='partial_saved_energy_analysis',
                completed=[dict(model=r['model'],stage=r['stage'],pairs=r['pairs']) for r in results],
                pending=pending,DFT_block_attribution='unavailable_without_new_diagonalization',
                source_hashes_unchanged=True,share_added_bytes=used,share_limit_bytes=2*2**30,
                share_free_bytes=shutil.disk_usage('/share').free,training=False,new_DFT=False,
                inference=False,diagonalization=False,report=str(O/'report-section.md'),
                followup_script=str(Path(__file__)))
    status['share_accounting']='conservative upper bound, including whole appended documents and first-run Matplotlib fallback cache'
    if (O/'followup-process.json').exists():
        status['followup']=json.loads((O/'followup-process.json').read_text())
    save(O/'completion.json',status)
    refresh_extension()
    publish()
    print(json.dumps(dict(time=now(),completed=status['completed'],pending=pending,bytes=used),ensure_ascii=False),flush=True)
    return pending


def refresh_extension():
    script=C/'supplementary_followup_v2.py'
    if script.exists():
        import subprocess
        subprocess.run([os.sys.executable,'-B',str(script)],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true',help='Read saved results periodically; never submit or modify jobs')
    args=parser.parse_args()
    run()
    if args.follow:
        deadline=time.monotonic()+7*86400
        polls=0
        while time.monotonic()<deadline:
            time.sleep(60)
            # A detached follower only updates on newly complete inputs or erased publication.
            publish()
            polls+=1
            if polls%5:
                continue
            refresh_extension()
            publish()
            todo=[]
            for stage in [500,2000]:
                for mat in MODELS:
                    if not (O/f'{mat}-{stage}-input-sha256-before.json').exists() and (stage==500 or (E/'pairs-2000'/MODELS[mat][0]).exists()):
                        todo.append((mat,stage))
            ready=False
            for mat,stage in todo:
                _,waiting,_=load_pairs(mat,stage)
                if waiting is None:
                    ready=True
            if ready:
                run()
            # Coordinator state remains authoritative for completion of its own work.
            state=json.loads((E/'completion.json').read_text())
            if state.get('scientific_complete') and not any(stage==500 for mat,stage in todo):
                run()
                save(O/'followup-finished.json',dict(time=now(),reason='main scientific analysis complete; all available saved stages processed'))
                break
