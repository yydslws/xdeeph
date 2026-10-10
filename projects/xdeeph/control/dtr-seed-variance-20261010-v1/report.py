"""Render the requested single table, using only completed task artifacts."""
import csv, json, math, os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from bootstrap import seed_count, digest

ROOT=Path('/share/lws/projects/xdeeph')
OUT=ROOT/'results/CrI3/dtr-seed-variance-20261010-v1'
def rows(p):return list(csv.DictReader(Path(p).open()))
def scaled(x):return f'{float(x)*1e6:.3g}'
def interval(r):return f'[{scaled(r["CI95_low"])}, {scaled(r["CI95_high"])}]'
def main():
    model=rows(OUT/'model-bootstrap.csv')
    configs=rows(OUT/'configuration-summary.csv')
    paired=rows(OUT/'paired-seed-comparisons.csv')
    wide=rows(OUT/'wide-pilot/seed-summary.csv')
    done=json.loads((OUT/'wide-pilot/completion.json').read_text());assert done['done']
    definition=json.loads((OUT/'analysis-definition.json').read_text())
    assert all(digest(p)==h for p,h in definition['source_hashes'].items())
    assert len(model)==12 and len(wide)==3
    assert all(int(r['direction_scores'])==640 for r in wide)
    lines=['| 配置 | 95%区间：seed42／43／44（DTR×10⁻⁶；在对数尺度取分位数后还原） | 区间宽度（倍；同序） | 区间重叠／配对可辨（各3对） | 多seed几何均值 [最小, 最大]（×10⁻⁶） | seed最大/最小 | 区分2倍所需seed/组（粗估） |',
           '|---|---|---|---|---|---:|---:|']
    for c in configs:
        rr=[r for r in model if r['basis']==c['basis'] and r['stage']==c['stage']]
        pp=[r for r in paired if r['basis']==c['basis'] and r['stage']==c['stage']]
        overlap=int(c['marginal_overlapping_pairs']);dist=sum(r['paired_ratio_excludes_one']=='True' for r in pp)
        lines.append(f'| {c["basis"]} {c["stage"]}（原DTR） | '+ '／'.join(interval(r) for r in rr)+' | '+ '／'.join(f'{float(r["CI_width_factor"]):.1f}' for r in rr)+f' | {overlap}/3 重叠；{dist}/3 配对可辨 | {scaled(c["geometric_mean_DTR"])} [{scaled(c["min_DTR"])}, {scaled(c["max_DTR"])}] | {float(c["seed_max_min_factor"]):.2f}× | {c["seeds_per_independent_group_for_2x"]} |')
    wide_sd=float(np.std(np.log([float(r['geometric_DTR']) for r in wide]),ddof=1))
    n,power=seed_count(wide_sd)
    overlap=sum(max(float(a['CI95_low']),float(b['CI95_low']))<=min(float(a['CI95_high']),float(b['CI95_high'])) for i,a in enumerate(wide) for b in wide[i+1:])
    pp=rows(OUT/'wide-pilot/paired-seed-ratios.csv')
    distinct=sum(float(r['CI95_low'])>1 or float(r['CI95_high'])<1 for r in pp)
    lines.append('| G160 short wide（20结构×8原子×4方向；对数平均） | '+ '／'.join(interval(r) for r in wide)+' | '+ '／'.join(f'{float(r["CI_width_factor"]):.1f}' for r in wide)+f' | {overlap}/3 重叠；{distinct}/3 配对可辨 | {scaled(done["seed_geometric_mean_DTR"])} [{scaled(done["seed_range"][0])}, {scaled(done["seed_range"][1])}] | {done["wide_seed_max_min_factor"]:.2f}× | {n} |')
    verdict='达到' if done['pilot_within_1p5'] else '未达到'
    conclusion=(f'结论：区间重叠不能证明采样主导，G128 long 有明确模型差异，G160 short 的旧算术平均受单一结构主导；wide 试点将 seed 差距由 8.00×（旧8方向改用对数平均为2.84×）变为 {done["wide_seed_max_min_factor"]:.2f}×，点估计{verdict}1.5×目标；全部bootstrap为2000次、wide按结构成簇重采样，seed数按双侧α=0.05、80%功效及三seed的log标准差粗估，旧结果与HANDOFF未改。')
    text='\n'.join(lines)+'\n\n'+conclusion+'\n'
    with (OUT/'results.md').open('x') as f:f.write(text)
    with (OUT/'report-verification.json').open('x') as f:json.dump(dict(done=True,models=12,bootstrap_per_model=2000,original_direction_residuals=96,wide_residuals=1920,wide_seeds=3,wide_log_seed_SD=wide_sd,wide_power_seed_count_per_group=n,wide_estimated_power=power,point_estimate_target_met=done['pilot_within_1p5'],source_integrity_verified=done['old_results_and_HANDOFF_unchanged']),f,indent=2)
    print(text)
if __name__=='__main__':main()
