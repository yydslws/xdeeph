"""Aggregate compact validation statistics; never read or regenerate raw H."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import csv
import json
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parents[1]
R = E.parents[1]
sys.path.insert(0, str(R/'control/robust-implied-exchange-20261010-v1'))
from regression import regress

VARIANTS = ['DFT', 'uncorrected', 'full', 'without_magnetic', 'without_bond', 'without_onsite', 'oracle']
EXPECTED = ['NiBr2-G96-long', 'NiBr2-G96-long-seed43', 'NiBr2-G96-long-seed44',
            'NiBr2-G160-long', 'NiBr2-B16-long', 'NiBr2-B20-long',
            'CrI3-G160-short-seed42', 'CrI3-G160-long-seed42',
            'CrI3-B16-short-seed42', 'CrI3-B16-long-seed42']


def coefficients(x, y, geometry, material):
    if material == 'NiBr2':
        return -regress(x, y, huber=True)[0][0, 0]/27
    # Exact old CrI3 definition: geometry-specific E0, OLS, unit-vector
    # design, all occupied bands 1--280, coefficients in meV.
    xc, yc = x.copy(), y.copy()
    for g in np.unique(geometry):
        a = geometry == g
        xc[a] -= xc[a].mean(axis=0)
        yc[a] -= yc[a].mean(axis=0)
    if np.linalg.matrix_rank(xc) != xc.shape[1]:
        raise ValueError('rank deficient geometry-demeaned J design')
    return np.linalg.lstsq(xc, yc*1000, rcond=None)[0][0]


def aggregate(model, files):
    rows = []
    for p in files:
        with np.load(p, allow_pickle=False) as a:
            rows.append({k: a[k].copy() for k in a.files})
    rows.sort(key=lambda r: str(r['structure'].item()))
    ids = np.array([str(r['structure'].item()) for r in rows])
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate validation structure IDs')
    material = str(rows[0]['material'].item())
    if any(str(r['material'].item()) != material for r in rows):
        raise ValueError('mixed materials')
    n = 100 if material == 'NiBr2' else 196
    if len(rows) != n:
        raise ValueError(f'expected {n} validation structures, found {len(rows)}')
    x = np.stack([r['x'] for r in rows]).reshape(n, -1).astype(float)
    y = np.stack([r['energies'] for r in rows]).astype(float)
    mae = np.stack([r['mae'] for r in rows]).astype(float)
    gap = np.stack([r['onsite_gap'] for r in rows]).astype(float)
    geometry = np.array([str(r['geometry'].item()) for r in rows])
    if y.shape != (n, 7) or mae.shape != (n, 7) or gap.shape != (n, 7):
        raise ValueError('statistics must have seven ordered variants')
    if not all(np.isfinite(v).all() for v in [x,y,mae,gap]):
        raise ValueError('nonfinite compact statistics')
    # Check exactly the existing validation IDs, never validation+test.
    splitpath = (R/'checkpoints'/material/('capacity-scan-gaussian-n96' if material == 'NiBr2' else 'capacity-scan-gaussian-n160')/'dataset_split.json')
    expected = set(map(str, json.loads(splitpath.read_text())['validate']))
    if set(ids) != expected:
        raise ValueError('validation ID set differs from protected original split')
    beta = coefficients(x, y, geometry, material)
    if abs(beta[0]) < 1e-12:
        raise ValueError('DFT coefficient is zero')
    ratio = beta/beta[0]
    draws = np.random.default_rng(20261017).integers(0,n,size=(2000,n))
    sampled = []
    failures = []
    # Individual fits preserve the existing Huber convergence checks and
    # recompute each geometry's intercept after structure resampling.
    for b, draw in enumerate(draws):
        try:
            sampled.append(coefficients(x[draw], y[draw], geometry[draw], material))
        except (ValueError, np.linalg.LinAlgError, AssertionError) as exc:
            failures.append({'replicate': b, 'reason': str(exc)})
    sampled = np.asarray(sampled)
    if len(sampled) < 1900:
        raise ValueError(f'only {len(sampled)}/2000 valid bootstrap replicates')
    bratio = sampled/sampled[:,0,None]
    ci = np.quantile(bratio, [.025,.975], axis=0)
    denominator_crossing = bool(sampled[:,0].min() <= 0 <= sampled[:,0].max())
    entries = []
    for j, variant in enumerate(VARIANTS):
        row = dict(model=model, material=material, variant=variant, J=float(beta[j]), J_DFT=float(beta[0]),
                   J_unit='eV' if material == 'NiBr2' else 'meV', ratio=float(ratio[j]), ci95_low=float(ci[0,j]), ci95_high=float(ci[1,j]),
                   MAE_eV=float(mae[:,j].mean()), onsite_gap_RMS_eV=float(np.sqrt(np.mean(gap[:,j]**2))),
                   MAE_over_uncorrected=float(mae[:,j].mean()/mae[:,1].mean()), structures=n,
                   bootstrap_replicates=2000, valid_bootstrap_replicates=len(sampled), DFT_denominator_crosses_zero=denominator_crossing)
        if material == 'NiBr2':
            row['meets_threshold'] = bool(ratio[j] >= .9 and row['MAE_over_uncorrected'] <= 1.05)
            row['excess_removed_fraction'] = None
        else:
            removed = float((ratio[1]-ratio[j])/(ratio[1]-1)) if ratio[1] > 1 else None
            row['excess_removed_fraction'] = removed
            row['meets_threshold'] = bool(removed is not None and removed >= .5)
        if denominator_crossing:
            row['meets_threshold'] = False
        entries.append(row)
    np.savez_compressed(E/'models'/model/'bootstrap.npz', coefficients=sampled, ratios=bratio, draws=draws, structures=ids)
    (E/'models'/model/'bootstrap-failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    return entries


def main():
    missing = []; errors = []; entries = []; learning = {}
    for model in EXPECTED:
        d = E/'models'/model
        files = sorted((d/'validation').glob('*.npz'))
        required = 100 if model.startswith('NiBr2') else 196
        if len(files) != required:
            missing.append(dict(model=model, expected=required, found=len(files)))
            continue
        learn = d/'learning/learning.json'
        if not learn.exists():
            missing.append(dict(model=model, missing_file=str(learn)))
            continue
        try:
            entries += aggregate(model, files)
            learning[model] = json.loads(learn.read_text())
        except Exception as exc:
            errors.append(dict(model=model,error=repr(exc)))
    full = [r for r in entries if r['variant']=='full']
    complete = not missing and not errors and len(full)==10
    passed = complete and all(r['meets_threshold'] for r in full)
    judgement = {r['model']: r['meets_threshold'] for r in full}
    completion = dict(done=complete, status='complete' if complete else 'incomplete', all_models_pass=passed,
                      models_completed=len(full), expected_models=EXPECTED, per_model_pass=judgement,
                      missing=missing, errors=errors, bootstrap_seed=20261017, bootstrap_unit='structure',
                      bootstrap_replicates=2000, source_hash_verification='managed by pipeline final monitor')
    (E/'completion.json').write_text(json.dumps(completion,indent=2,ensure_ascii=False)+'\n')
    if entries:
        with (E/'corrected-J-ratios.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
    if not complete:
        opening='实验尚未完成，不能判断 onsite 平移校正是否通过预设标准。'
    elif passed:
        opening='全部 10 个模型的 onsite 平移校正均通过对应材料的预设标准。'
    else:
        opening=f'Onsite 平移校正在 {sum(judgement.values())}/10 个模型上通过预设标准，未达到全模型通过。'
    lines=[opening, '', '主表使用原 validation split（NiBr2 100、CrI3 196），不含 test；CI 为 2000 次按结构配对 bootstrap。NiBr2 为原价带109–288 Huber J13/(-27) 定义；CrI3 为原全部占据带1–280、几何固定效应 OLS J1、meV 单位，不将旧 392 个 validate+test 结果当本轮 196 个 validation 点估计。', '',
           '| 模型 | 校正 | J/DFT [95% CI] | 全矩阵 MAE (meV) | MAE/未校正 | onsite RMS (meV) | 过门槛 |',
           '|---|---|---|---:|---:|---:|---|']
    for row in entries:
        if row['variant']=='DFT':continue
        lines.append(f"| {row['model']} | {row['variant']} | {row['ratio']:.6f} [{row['ci95_low']:.6f}, {row['ci95_high']:.6f}] | {row['MAE_eV']*1000:.6g} | {row['MAE_over_uncorrected']:.6f} | {row['onsite_gap_RMS_eV']*1000:.6g} | {'是' if row['meets_threshold'] else '否'} |")
    lines += ['', '预设标准：NiBr2 J13/DFT ≥0.9 且 MAE ≤未校正的1.05倍；CrI3 比值超额至少消除50%。oracle 直接使用该结构 DFT 标量平移，仅作为对照。报告的 full 按训练内五折 MSE 在 ridge、RBF kernel ridge、两层64宽 MLP 中选择，validation 不参与算法或超参数选择。', '',
              '| 模型 | 特征 | 类别 | 所选算法 | 嵌套结构 CV R² |', '|---|---|---|---|---:|']
    for model, variants in learning.items():
        for variant, cats in variants.items():
            for category, v in cats.items():
                lines.append(f"| {model} | {variant} | {category} | {v['selected']} | {v['nested_CV_R2']:.6f} |")
    lines += ['', '特征消融分别删除 magnetic、bond、onsite 组，均重新在训练结构内选择超参数；各算法训练内 MSE 与嵌套 R² 保存于每模型 learning/learning.json。onsite gap 为每结构对应 onsite 块残差 RMS 的跨结构 RMS。DFT bootstrap 分母跨零会标记为不通过，并需谨慎解释区间。', '', '能带窗口在生成本轮新验证结果前明确：CrI3 背景中的旧 J1/DFT 约5–7倍来自全部占据带1–280；旧价带113–280比值约11–17倍，二者不能混用。主判据因此使用原全部占据带；每结构 energies_valence 保留价带七种能量作为辅助数据，本轮不额外对其 bootstrap。', '']
    if missing or errors:
        lines += ['缺失或失败清单：', '', '```json', json.dumps(dict(missing=missing,errors=errors),indent=2,ensure_ascii=False), '```', '']
    (E/'report.md').write_text('\n'.join(lines))
    print(json.dumps(completion,indent=2,ensure_ascii=False))
    return 0 if complete else 1


if __name__=='__main__':
    raise SystemExit(main())
