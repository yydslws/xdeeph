"""Add the preregistered band-window diagnosis to the original A/C finalizer."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import json
import traceback
import numpy as np
import finish_core as base

E, C, V = base.E, base.C, base.V
load, save = base.load, base.save


def windows(m):
    ids = sorted(load(m['split'])['validate'])
    rows = []
    for sid in ids:
        with np.load(E/'models'/m['id']/'validation'/f'{sid}.npz') as a:
            rows.append({k: a[k].copy() for k in a.files})
    names = list(map(str, rows[0]['b_names']))
    variants = list(map(str, rows[0]['variants']))
    window_names = list(map(str, rows[0]['b_windows']))
    x = np.stack([r['x'] for r in rows]).reshape(len(ids), -1)
    geo = np.array([str(r['geometry'].item()) for r in rows])
    energy = np.stack([r['b_window_energies'] for r in rows])
    linear = np.stack([r['b_window_linear'] for r in rows])
    direct = np.stack([r['b_window_direct'] for r in rows])
    assert np.max(abs(energy[:, 0]-energy[:, 1]-energy[:, 2])) < 1e-8
    assert np.max(abs(linear[:, 0]-linear[:, 1]-linear[:, 2])) < 1e-8
    # Each window: main variants, first-order interventions, exact interventions,
    # and the sum of first-order interventions for the closure check.
    y = np.concatenate([energy, energy[:, :, 2, None]+linear, direct,
                        energy[:, :, 2, None]+linear.sum(axis=2, keepdims=True)], axis=2)
    n, nw, nc = y.shape
    beta = base.v1.coefficients(x, y.reshape(n, -1), geo, 'CrI3').reshape(nw, nc)
    rng = np.random.default_rng(20261017)
    draws = rng.integers(0, n, size=(2000, n))
    bs, failures = [], []
    for i, draw in enumerate(draws):
        try:
            bs.append(base.v1.coefficients(x[draw], y[draw].reshape(n, -1),
                                          geo[draw], 'CrI3').reshape(nw, nc))
        except (ValueError, AssertionError, np.linalg.LinAlgError) as exc:
            failures.append(dict(replicate=i, error=str(exc)))
    assert len(bs) >= 1900
    bs = np.array(bs)
    assert np.max(abs(beta[0]-beta[1]-beta[2])) < 1e-6
    np.savez_compressed(E/'models'/m['id']/'band-window-bootstrap.npz',
                        coefficients=bs, draws=draws, structures=np.array(ids))
    save(E/'models'/m['id']/'band-window-bootstrap-failures.json', failures)
    def interval(a):
        return [float(v) for v in np.quantile(a, [.025, .975])]
    main, cats = [], []
    nv, nk = len(variants), len(names)
    for w, window in enumerate(window_names):
        residual = beta[w, 2]-beta[w, 0]
        residual_bs = bs[:, w, 2]-bs[:, w, 0]
        for j, variant in enumerate(variants):
            ratio = beta[w, j]/beta[w, 0]
            lo, hi = interval(bs[:, w, j]/bs[:, w, 0])
            elo, ehi = interval(bs[:, w, j]-bs[:, w, 0])
            main.append(dict(model=m['id'], window=window, variant=variant,
                             J1_meV=float(beta[w, j]), DFT_J1_meV=float(beta[w, 0]),
                             ratio=float(ratio), ratio_ci95_low=lo, ratio_ci95_high=hi,
                             excess_J1_meV=float(beta[w, j]-beta[w, 0]),
                             excess_ci95_low=elo, excess_ci95_high=ehi,
                             bootstrap_valid=len(bs)))
        for j, category in enumerate(names):
            il, ix = nv+j, nv+nk+j
            dlo, dhi = interval(bs[:, w, ix]-bs[:, w, 2])
            llo, lhi = interval(bs[:, w, il]-bs[:, w, 2])
            cats.append(dict(model=m['id'], window=window, category=category,
                             oracle_excess_J1_meV=float(residual),
                             linear_delta_J1_meV=float(beta[w, il]-beta[w, 2]),
                             linear_ci95_low=llo, linear_ci95_high=lhi,
                             direct_delta_J1_meV=float(beta[w, ix]-beta[w, 2]),
                             direct_ci95_low=dlo, direct_ci95_high=dhi,
                             direct_ratio=float(beta[w, ix]/beta[w, 0]),
                             absolute_excess_reduction_meV=float(abs(residual)-abs(beta[w, ix]-beta[w, 0]))))
    save(E/'models'/m['id']/'band-window-closure.json', {
        w: dict(linear_total_delta_J1_meV=float(beta[i, -1]-beta[i, 2]),
                exact_delta_J1_meV=float(beta[i, 0]-beta[i, 2]))
        for i, w in enumerate(window_names)})
    return main, cats


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'CPU Slurm only'
    models = load(V/'control/models.json')
    entries, categories, errors = [], [], []
    for m in models:
        if m['material'] != 'CrI3':
            continue
        try:
            a, b = windows(m)
            entries.extend(a); categories.extend(b)
            print('WINDOWS_AGGREGATED', m['id'], flush=True)
        except Exception as exc:
            errors.append(dict(model=m['id'], error=repr(exc), traceback=traceback.format_exc()))
            traceback.print_exc()
    base.csvout(E/'band-window-J1.csv', entries)
    base.csvout(E/'band-window-categories.csv', categories)
    base_error = None
    try:
        base.main()
    except SystemExit as exc:
        base_error = repr(exc)
    complete = load(E/'completion.json')
    supplemental = load(C/'sha256-supplement-before.json')
    changed = [p for p, h in supplemental.items() if not base.Path(p).is_file() or base.sha(p) != h]
    save(C/'sha256-supplement-after.json', dict(all_unchanged=not changed, changed=changed, protected_files=len(supplemental)))
    complete['supplement_protection_all_unchanged'] = not changed
    if changed:
        errors.append(dict(changed_supplemental_sources=changed))
    complete['band_window_errors'] = errors
    complete['band_window_models_completed'] = len({r['model'] for r in entries})
    complete['primary_CrI3_window'] = '1-280 all occupied'
    complete['done'] = bool(complete['done'] and not errors and complete['band_window_models_completed'] == 4)
    complete['status'] = 'complete' if complete['done'] else 'incomplete'
    if base_error:
        complete['base_finalizer_error'] = base_error
    report = (E/'report.md').read_text().splitlines()
    by = {(r['model'], r['window'], r['variant']): r for r in entries}
    if complete['done']:
        supported = sum(v['supports_unpredictable_current_invariants'] for v in load(E/'judgements.json')['A'].values())
        report[0] = f'A：{supported}/4 个 CrI3 模型满足“几何内 oracle 解释≥80%改善且三类别 CV R²<0.1”的预设判读；逐模型限定结论。'
        details = []
        for mid in sorted({r['model'] for r in entries}):
            deep = by[mid, 'deep_1_112', 'oracle']['excess_J1_meV']
            val = by[mid, 'valence_113_280', 'oracle']['excess_J1_meV']
            details.append(f'{mid}：1–112 为 {deep:.4f}、113–280 为 {val:.4f} meV')
        report[1] = 'B：主判据固定为全部占据带1–280；oracle 后剩余 ΔJ1（模型−DFT）的能带来源为'+'；'.join(details)+'。'
    else:
        report[1] = 'B：分能带诊断尚未完整；主判据预先固定为全部占据带1–280，不能作数值结论。'
    report += ['', '原CrI3 pilot的20结构仅覆盖17几何，固定效应设计不满秩；其失败记录原样保留。替代pilot使用含较多几何内重复磁构型的20结构，必须通过1e-8门槛。仅在替代审计H与统计核验通过后，单独清理本轮原pilot生成的20份H，清单与释放空间见control/superseded-pilot-cleanup.json；其他scratch内容保留。', '', 'B：窗口选择及其适用范围', '',
        '后续 onsite 校正统一以 CrI3 全部占据带1–280为主判据，113–280为辅助诊断。该选择在本轮新增数值结果之前固定：沿用v1主判据并纳入所有占据态，避免根据校正成功率挑选窗口。1–112的自旋响应是否显著必须实测，不能预设半芯无贡献。',
        '两窗口的J1都是指定Kohn–Sham带能量的有效拟合系数；DFT约24.6与5.38 meV的差异不证明哪一个等于物理交换。真正的DFT总能量交换还需要含双计数修正的一致总能量映射；不能用本次窗口选择替代该验证。',
        '这里的 ΔJ1=oracle−DFT；类别干预 ΔJ1=替换后−oracle，负值表示降低J1。三窗口采用同一结构、同一固定效应设计和相同bootstrap抽样，1–280=1–112+113–280逐结构及拟合均检查闭合。', '',
        '| 模型 | 窗口 | 方案 | DFT J1 (meV) | J1/DFT [95% CI] | 超额 ΔJ1 [95% CI] (meV) |',
        '|---|---|---|---:|---|---|']
    for r in entries:
        if r['variant'] not in ['uncorrected', 'oracle', 'full']:
            continue
        report.append(f"| {r['model']} | {r['window']} | {r['variant']} | {r['DFT_J1_meV']:.6f} | {r['ratio']:.6f} [{r['ratio_ci95_low']:.6f}, {r['ratio_ci95_high']:.6f}] | {r['excess_J1_meV']:.6f} [{r['excess_ci95_low']:.6f}, {r['excess_ci95_high']:.6f}] |")
    report += ['', 'B：oracle后各窗口前三个降低超额最明显的类别；全部类别含I s、Cr s/p半芯和非标量onsite，保存在band-window-categories.csv。', '',
               '| 模型 | 窗口 | 类别 | 一阶 ΔJ1 (meV) | 直接替换 ΔJ1 [95% CI] (meV) |',
               '|---|---|---|---:|---|']
    for mid in sorted({r['model'] for r in entries}):
        for window in ['all_occupied', 'deep_1_112', 'valence_113_280']:
            top = sorted([r for r in categories if r['model'] == mid and r['window'] == window],
                         key=lambda r: r['absolute_excess_reduction_meV'], reverse=True)[:3]
            for r in top:
                report.append(f"| {mid} | {window} | {r['category']} | {r['linear_delta_J1_meV']:.6f} | {r['direct_delta_J1_meV']:.6f} [{r['direct_ci95_low']:.6f}, {r['direct_ci95_high']:.6f}] |")
    if errors:
        report += ['', 'B 缺失/错误：', '```json', json.dumps(errors, indent=2, ensure_ascii=False), '```']
    (E/'report.md').write_text('\n'.join(report)+'\n')
    save(E/'completion.json', complete)
    if not complete['done']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
