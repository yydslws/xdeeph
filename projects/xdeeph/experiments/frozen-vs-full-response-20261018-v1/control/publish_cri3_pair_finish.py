"""Publish the audited CrI3 pair stage without rewriting NiBr2 results."""
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone, timedelta

E=Path(__file__).resolve().parents[1]
C=E/'control';O=E/'cri3-pair-finish'

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()

def save(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.new')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def fmt(v):
    return f'{v:.6g}'

def interval(v):
    return '['+', '.join(map(fmt,v))+']'

def main():
    results=json.loads((O/'results-500.json').read_text())
    decision=json.loads((C/'cri3-configuration-stage-decision.json').read_text())
    assert not decision['CrI3_expand'],'CrI3 requires expansion; do not publish final 500-only conclusion'
    assert json.loads((O/'sha256-end.json').read_text())['all_unchanged']
    cr=[r for r in results if r['model'].startswith('CrI3')]
    assert len(cr)==2 and all(r['pairs']==500 for r in cr)
    descriptions=[]
    for r in cr:
        reg=r['relax']['regression'];ci=r['relax']['configuration_CI95']['slope']
        judge=('达到斜率区间含1且R²>0.8的判据' if ci[0]<=1<=ci[1] and reg['R2']>.8
               else '低估自洽响应' if ci[1]<1 else '未达到斜率区间含1且R²>0.8的判据')
        descriptions.append(f"{r['model']}：relax斜率{fmt(reg['slope'])}、R²={fmt(reg['R2'])}、斜率95%区间{interval(ci)}，{judge}")
    text='\n\n## CrI3 结构对\n\n'+'在本次固定能带能量口径下，两个CrI3模型均学到了DFT的自洽relax响应（'+ '；'.join(descriptions)+'）。\n'
    ni=[r for r in results if r['model'].startswith('NiBr2')]
    text+='与NiBr2相比，CrI3的relax斜率更接近1、R²更高，但两材料的relax与frozen均接近反向抵消，CrI3净差斜率反而偏高且R²较低，不能据relax拟合良好认定磁能量差准确（NiBr2 '+ '；'.join(
        f"{r['model']} relax斜率{fmt(r['relax']['regression']['slope'])}、R²={fmt(r['relax']['regression']['R2'])}" for r in ni)+ '），两材料均比较固定电子数的占据能带响应；NiBr2仅单几何，CrI3覆盖'+str(cr[0]['geometry_groups'])+'个几何组，不能把NiBr2区间解释为跨几何泛化证据。\n\n'
    text+='两个CrI3模型均为500/500完整样本，无越界磁矩构型，未剔除任何构型或结构对；依据moment-range-audit-20261018-v1的全数据核验。无训练、无新DFT、无新推理或对角化，CPU/fp64/bs=1。\n\n'
    text+='| 材料/模型 | 对数 | relax斜率 [构型95% CI] | relax R² [构型95% CI] | 净差斜率 [构型95% CI] | 净差R² [构型95% CI] |\n|---|---:|---|---|---|---|\n'
    for r in results:
        vals=[]
        for target in ['relax','net']:
            for metric in ['slope','R2']:
                vals.append(fmt(r[target]['regression'][metric])+' '+interval(r[target]['configuration_CI95'][metric]))
        text+='| '+' | '.join([r['model'],str(r['pairs']),*vals])+' |\n'
    text+='\nR=E_full(m2)−E_frozen(m1→m2)，F=E_frozen(m1→m2)−E_full(m1)，净差N=R+F=E_full(m2)−E_full(m1)。OLS含截距，以DFT为x、模型为y；2000次、seed=20261018、95% percentile。按全部参与构型有放回抽取相同数量构型，结构对权重为两端重复数乘积n_i×n_j；入样对只保留一次的敏感性区间另存每模型JSON。能带能量不是DFT总能量，也不将净差OLS等同交换参数J。\n\n'
    text+='| 材料/模型 | DFT带符号R/F：Q1 / 中位数 / Q3 | 模型带符号R/F：Q1 / 中位数 / Q3 | DFT负/正/零/零分母 | 模型负/正/零/零分母 |\n|---|---|---|---|---|\n'
    for r in results:
        ds=[r['signed_relax_over_frozen'][s] for s in ['DFT','model']]
        qs=[' / '.join(fmt(d[k]) for k in ['Q1','median','Q3']) for d in ds]
        ns=[' / '.join(str(d[k]) for k in ['negative','positive','zero','zero_denominator']) for d in ds]
        text+='| '+' | '.join([r['model'],*qs,*ns])+' |\n'
    text+='\n**扩样口径（本次用户明确修订）**：只按relax斜率的构型bootstrap 95%区间宽度>0.1判断，不用按对区间或R²宽度触发。本次CrI3两模型宽度分别为'+ '、'.join(fmt(d['slope_CI_width']) for d in decision['decisions'] if d['model'].startswith('CrI3'))+'，均未触发，因此停止于500对。NiBr2保持已有500对结果，不重新执行或改写；其并列表仅从原能量重读计算同口径统计。NiBr2两模型在该口径下宽度约0.220/0.212，会触发其自身扩样条件，已如实登记；本次仅修复CrI3，不执行NiBr2扩样。此口径替代原文“按对且斜率或R²宽度”的触发方式，明确属于本次授权的事后修订，不宣称顺序设计严格覆盖率。\n\n'
    rec=json.loads((O/'recovery-summary-500.json').read_text())
    text+='**收尾核验**：两个历史预设版本均为当前文件逐字节前缀；所有运行时预设版本也核对为当前文件前缀，重设基线原因是“仅追加事后 amendment，原预设未变”。G160-long恢复99对、B16-long恢复77对；213个失败端点任务中另有仅用于完整端点缓存的零配对任务，均逐项核验。统计与run副本逐字节对应的JSON内容一致，端点缓存键、源端点完整能量、目标端点缓存、图/模型/split/S及代码输入哈希均核对。原临时派生图的收据哈希与推理来源记录一致；其持久原图已重新计算SHA256，已清理的临时图不能重新读回。失败原收据与节点本地scratch保留，独立recovery-acceptance.json记录重新接受；不伪报scratch已删除。没有缺失或损坏能量，因此没有重新计算。\n\n'
    text+='首次收尾作业30043因核验器试图在控制节点读取已清理的节点本地派生图而退出；修正派生图来源核验后，仅重试一次（30044），无静默重试。数值、输入开始/结束哈希、逐任务核验、扩样决定及复现代码见cri3-pair-finish/与control/cri3_pair_finish.py。原sampled_pair_aggregate.decide()失败记录保留，本次通过独立收尾路径完成，不重跑会改写NiBr2结果的旧汇总器。\n\n'
    text+='**范围与限制**：本节CrI3结构对已收尾；原实验其它局部任务及早先导入副作用事件不在本次修复范围，整体completion不冒报全部实验完成。先前补充节中的CrI3等待状态是当时快照，以本节及completion.cri3_structure_pairs为准。\n'
    (O/'report-section.md').write_text(text)
    # Refresh only CrI3 entries in shared summaries; retain every NiBr2 object.
    for name in ['DFT-summary-500.json','DFT-summary.json']:
        path=E/name
        old_summary=json.loads(path.read_text())
        ni_before=[r for r in old_summary if r.get('material')=='NiBr2']
        (O/('before-'+name)).write_bytes(path.read_bytes())
        by_model={r['model']:r for r in cr}
        for i,row in enumerate(old_summary):
            if row.get('model') not in by_model:
                continue
            r=by_model[row['model']]
            old_summary[i]=dict(model=r['model'],material='CrI3',included=True,complete=True,
                stage=500,pairs=500,geometry_groups=r['geometry_groups'],confirmatory_eligible=True,
                regression=r['relax']['regression'],CI95=r['relax']['configuration_CI95'],
                bootstrap_unit='configuration; endpoint multiplicity product',
                net=r['net'],signed_relax_over_frozen=r['signed_relax_over_frozen'],
                judgement='模型学到了DFT的自洽relax响应；净差拟合较弱',
                recovery_evidence=str(O/'verified-tasks-500.json'))
        assert [r for r in old_summary if r.get('material')=='NiBr2']==ni_before
        save(path,old_summary)
    report=E/'report.md';current=report.read_text()
    if not (O/'report-before-publication.md').exists():
        (O/'report-before-publication.md').write_text(current)
    assert '\n## CrI3 结构对\n' not in current,'Already published; avoid duplicate section'
    marker='\n\n## 补充分析\n\n'
    if marker in current:
        before,after=current.split(marker,1);new=before+text+marker+after
    else:
        new=current+text
    assert report.read_text()==current,'Report changed concurrently; rerun publication only'
    report.write_text(new)
    cp=E/'completion.json';old=cp.read_text()
    (O/'completion-before-publication.json').write_text(old)
    comp=json.loads(old)
    comp['checked_at']=now()
    comp['status']='cri3_pairs_complete_other_execution_incomplete'
    comp['DFT_models_completed']=4
    comp['cri3_structure_pairs']=dict(done=True,status='complete_500_no_expansion',models={r['model']:500 for r in cr},
        checked_at=now(),source_hashes_unchanged=True,append_only_check=str(C/'predeclared-append-only-check.json'),
        baseline=str(C/'cri3-pair-rebaseline.json'),recovery=rec,bootstrap='configuration multiplicity product; 2000; seed 20261018',
        expansion=False,decision=str(C/'cri3-configuration-stage-decision.json'),results=str(O/'results-500.json'),
        no_magnitude_exclusions=True,CPU=True,float_type='fp64',batch_size=1,training=False,new_DFT=False,
        numerical_recomputation=False,attempts=[dict(job_id='30043',status='failed_verifier_transient_graph_path'),dict(job_id='30044',status='done')],
        old_failures_preserved=True,other_local_tasks_repaired=False)
    assert cp.read_text()==old,'Completion changed concurrently; rerun publication only'
    save(cp,comp)
    size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());assert size<10*2**30
    save(O/'publication.json',dict(checked_at=now(),done=True,report=str(report),completion=str(cp),
        experiment_total_bytes=size,share_limit_bytes=10*2**30,share_free_bytes=shutil.disk_usage('/share').free))
    print(text)

if __name__=='__main__':
    main()
