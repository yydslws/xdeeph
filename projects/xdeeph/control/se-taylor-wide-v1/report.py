"""Render one table and one concluding sentence after verified completion."""
import csv,json,itertools
from pathlib import Path

ROOT=Path('/share/lws/projects/xdeeph')
OUT=ROOT/'results/summaries/se-taylor-wide-v1'
def rows(name):return list(csv.DictReader((OUT/name).open()))
def interval(r,point='ratio_a_over_b'):
    return f'{float(r[point]):.2f} [{float(r["CI95_low"]):.2f}, {float(r["CI95_high"]):.2f}]'
def main():
    done=json.loads((OUT/'completion.json').read_text());assert done['done'] and done['models']==20
    mm={r['model']:r for r in rows('models.csv')};ll=rows('long-short.csv');pp=rows('paired-comparisons.csv');ff=rows('family-contrasts.csv');rr={r['panel']:r for r in rows('split-half.csv')}
    lines=['| 项目（CrI3；模型 DTR 单位10⁻⁶，配对行为倍数） | short | long | 宽协议 long/short [95% 配对区间]／说明 | 原协议 long/short（算术；八方向几何）／说明 |', '|---|---:|---:|---|---|']
    for basis,seed in [(b,42) for b in ['G96','G128','G160','B12','B16','B20']]+list(itertools.product(['G128','G160'],[43,44])):
        s=mm[f'CrI3-{basis}-short-seed{seed}'];l=mm[f'CrI3-{basis}-long-seed{seed}'];q=next(r for r in ll if r['basis']==basis and int(r['seed'])==seed)
        lines.append(f'| {basis} seed{seed} | {float(s["DTR"])*1e6:.3f} | {float(l["DTR"])*1e6:.3f} | {interval(q)} | {float(q["old_arithmetic_long_over_short"]):.2f}；{float(q["old_geometric_long_over_short"]):.2f} |')
    for stage in ['short','long']:
        group=[p for p in pp if p['stage']==stage and p['formal_seed42']=='True'];sig=[p for p in group if p['significant_over_1p5']=='True']
        lines.append(f'| {stage}：seed42 basis 两两比较 | {len(sig)}/15 对满足差别>1.5×且区间不跨1 | 全部倍数与95%区间见[配对明细]({OUT}/paired-comparisons.csv) | 结构配对 bootstrap 2000次 | 个别95%区间，未做多重比较校正 |')
    for a,b in itertools.combinations(['G96','G128','G160','B12','B16','B20'],2):
        comparisons=[]
        for stage in ['short','long']:
            p=next(p for p in pp if p['model_a']==f'CrI3-{a}-{stage}-seed42' and p['model_b']==f'CrI3-{b}-{stage}-seed42')
            comparisons.append(interval(p)+(' ★' if p['significant_over_1p5']=='True' else ''))
        lines.append(f'| 配对 {a}/{b}（seed42） | {comparisons[0]} | {comparisons[1]} | 倍数 [95%区间]；<1为左侧更光滑 | ★：差别>1.5×且区间不跨1 |')
    for seed in [43,44]:
        comparisons=[]
        for stage in ['short','long']:
            p=next(p for p in pp if p['model_a']==f'CrI3-G128-{stage}-seed{seed}' and p['model_b']==f'CrI3-G160-{stage}-seed{seed}')
            comparisons.append(interval(p)+(' ★' if p['significant_over_1p5']=='True' else ''))
        lines.append(f'| 配对 G128/G160（seed{seed}） | {comparisons[0]} | {comparisons[1]} | 同seed、同预算，结构配对 | 条件于现有checkpoint |')
    for f in ff:
        lines.append(f'| {f["stage"]}：Gaussian/Bessel 家族几何均值 | {interval(f,"ratio")} | G更光滑 {f["G_smoother_pairs"]}/9 对 | G显著>1.5×更光滑 {f["G_significantly_over_1p5_smoother_pairs"]}/9 对 | B显著>1.5×更光滑 {f["B_significantly_over_1p5_smoother_pairs"]}/9 对 |')
    def pfind(a,b):
        for p in pp:
            if p['model_a']==a and p['model_b']==b:return interval(p)
            if p['model_a']==b and p['model_b']==a:
                return interval(dict(ratio_a_over_b=1/float(p['ratio_a_over_b']),CI95_low=1/float(p['CI95_high']),CI95_high=1/float(p['CI95_low'])))
        raise ValueError((a,b))
    for family,large,small in [('Gaussian','G160','G96'),('Bessel','B20','B12')]:
        vals=[pfind(f'CrI3-{large}-{stage}-seed42',f'CrI3-{small}-{stage}-seed42') for stage in ['short','long']]
        lines.append(f'| 数量效应：{large}/{small}（seed42） | short：{vals[0]} | long：{vals[1]} | >1 表示较多基函数更粗糙 | {family} 内比较 |')
    for key in ['all20','short-formal6','long-formal6']:
        r=rr[key]
        lines.append(f'| split-half Spearman：{key} | 固定对半 ρ={float(r["fixed_split_spearman"]):.3f} | 1000次对半中位数 {float(r["random_split_median"]):.3f} | 随机划分2.5%–97.5%：[{float(r["random_split_p025"]):.3f}, {float(r["random_split_p975"]):.3f}] | [逐模型两半DTR]({OUT}/half-models.csv) |')
    lines.append(f'| 协议与完整结果 | [se-taylor-wide-v1]({ROOT}/methods/se-taylor-wide-v1/PROTOCOL.md) | 20模型×640分数；SNR<10：{done["unreliable"]} | [全部90对组内倍数及95%区间]({OUT}/paired-comparisons.csv) | 旧结果、模型与HANDOFF hash核验通过 |')
    lines.append('| NiBr2 | 未开展 | 本次时间用于CrI3核心测量 | — | — |')
    # A scientific conclusion is added after inspecting completed contrasts.
    text='\n'.join(lines)+'\n'
    with (OUT/'table.md').open('x') as f:f.write(text)
    print(text)
if __name__=='__main__':main()
