"""CPU S5 analysis of complete S4 tables; detection-censored rho stays missing."""
from __future__ import annotations
import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import spearmanr
from evaluation.spectral import aggregate_curves, paired_compare
from evaluation.spectral_s4 import csv_write, save_json, FIELDS, model_plan, model_root, ROOT


def read_results(path):
    path = Path(path)
    with path.open() as h:
        reader = csv.DictReader(h)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError('Unsupported S4 results.csv schema')
        rows = list(reader)
    if len(rows) != 36:
        raise ValueError('Expected complete 36-row S4 table')
    converted = []
    strings = {'protocol_id', 'row_type', 'material', 'model_id', 'stage', 'basis_type', 'structure_id', 'path_id',
               'partition', 'status', 'reason', 'rho_status', 'gamma_reason', 'checkpoint_sha256', 'validation_reference_sha256'}
    integers = {'budget', 'absolute_basis_num', 'K', 'plateau_start', 'plateau_end', 'curve_count', 'bootstrap_samples', 'bootstrap_seed', 'checkpoint_epoch'}
    booleans = {'detected', 'plateau_flag'}
    for row in rows:
        if row['protocol_id'] != 'spec-rough-v1' or row['row_type'] not in ('curve', 'aggregate'):
            raise ValueError('Invalid protocol or row type')
        value = {}
        for key, text in row.items():
            if key in strings:
                value[key] = text or None
            elif text == '':
                value[key] = None
            elif key in booleans:
                if text not in ('True', 'False'):
                    raise ValueError('Invalid boolean')
                value[key] = text == 'True'
            else:
                value[key] = int(text) if key in integers else float(text)
                if not np.isfinite(value[key]):
                    raise ValueError('Nonfinite spectral table')
        value['plateau_band'] = (value['plateau_start'], value['plateau_end'])
        converted.append(value)
    identities = {(r['material'], r['model_id'], r['stage'], r['budget'], r['checkpoint_sha256'], r['validation_reference_sha256']) for r in converted}
    if len(identities) != 1:
        raise ValueError('Mixed model identities')
    curves = [r for r in converted if r['row_type'] == 'curve']
    summaries = [r for r in converted if r['row_type'] == 'aggregate']
    if len(curves) != 32 or len(summaries) != 4 or {r['partition'] for r in summaries} != {'full', 'onsite', 'hopping', 'near-target'}:
        raise ValueError('Incomplete partitions')
    # Recompute aggregation as a consistency check. Never accept forged detections or filled-in censored rho.
    counts = {(r['bootstrap_samples'], r['bootstrap_seed']) for r in summaries}
    if len(counts) != 1:
        raise ValueError('Inconsistent bootstrap settings')
    samples, seed = next(iter(counts))
    recomputed = {r['partition']: r for r in aggregate_curves(curves, samples=samples, seed=seed)}
    for row in summaries:
        actual = recomputed[row['partition']]
        if row['detected'] != actual['detected'] or row['rho_status'] != actual['rho_status'] or row['status'] != actual['status']:
            raise ValueError('Inconsistent detection metadata')
        for key in ('E', 'rho', 'rho_candidate'):
            a, b = row[key], actual[key]
            if (a is None) != (b is None) or (a is not None and not np.isclose(a, b, rtol=1e-12, atol=0)):
                raise ValueError('Aggregate value inconsistent with curves')
            interval = actual.get(key + '_ci')
            for suffix, expected in zip(('low', 'high'), interval or (None, None)):
                value = row.get(key + '_ci_' + suffix)
                if (value is None) != (expected is None) or (value is not None and not np.isclose(value, expected, rtol=1e-12, atol=0)):
                    raise ValueError('Aggregate CI inconsistent with curves')
    for row in curves:
        summary = recomputed[row['partition']]
        expected = row['rho_candidate'] if summary['detected'] else None
        if row['rho_status'] != summary['rho_status'] or row['rho'] != expected:
            raise ValueError('Curve rho violates model detection gate')
    return curves, summaries


def rank_and_pareto(rows):
    detected = [r for r in rows if r['rho'] is not None and r['detected']]
    ranks = {r['model_id']: 1 + sum(other['rho'] < r['rho'] for other in detected) for r in detected}
    out = []
    for row in rows:
        valid = row in detected
        dominated = valid and any(other['validation_mae'] <= row['validation_mae'] and other['rho'] <= row['rho']
                                 and (other['validation_mae'] < row['validation_mae'] or other['rho'] < row['rho']) for other in detected)
        out.append({**row, 'rho_rank': ranks.get(row['model_id']),
                    'pareto_status': ('dominated' if dominated else 'pareto') if valid else 'not_ranked',
                    'pareto_interpretation': 'descriptive_detected_subset; assess paired CI separately'})
    return out


def compare(first, second, curves, *, samples, seed):
    key_a, key_b = (first['material'], first['model_id']), (second['material'], second['model_id'])
    partition = first['partition']
    a = [r for r in curves[key_a] if r['partition'] == partition]
    b = [r for r in curves[key_b] if r['partition'] == partition]
    paired = paired_compare(a, b, samples=samples, seed=seed)
    result = {k: v for k, v in paired.items() if k not in ('summary_a', 'summary_b', 'rho_candidate_difference', 'rho_candidate_difference_ci')}
    for key in ('E_difference_ci', 'rho_difference_ci'):
        ci = result.pop(key)
        result[key + '_low'], result[key + '_high'] = ci or (None, None)
    result.update(material=first['material'], stage_a=first['stage'], stage_b=second['stage'],
                  budget_a=first['budget'], budget_b=second['budget'], multiplicity='unadjusted_pairwise_95pct_CI')
    return result


def analyze(paths, output, *, validation=False, samples=10000, seed=42, make_plots=True):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    curves, all_summaries, sources = {}, [], []
    from common.paths import file_sha256
    for path in paths:
        c, s = read_results(path)
        identity = s[0]['material'], s[0]['model_id']
        if identity in curves:
            raise ValueError('Duplicate model table')
        curves[identity] = c
        all_summaries.extend(s)
        sources.append({'path': str(Path(path).resolve()), 'sha256': file_sha256(path)})
    if not validation and set(curves) != set(model_plan()):
        raise ValueError('Formal S5 requires all 24 canonical models; partial data use --validation')
    groups = {}
    for row in all_summaries:
        groups.setdefault((row['material'], row['stage'], row['budget'], row['partition']), []).append(row)
    ranked, detection, paired_rows, correlations = [], [], [], []
    for (material, stage, budget, partition), rows in sorted(groups.items()):
        if len({(r['K'], r['plateau_band']) for r in rows}) != 1:
            raise ValueError('Group contains incompatible spectral parameters')
        ranked.extend(rank_and_pareto(rows))
        usable = [r for r in rows if r['status'] == 'available']
        detection.append({'material': material, 'stage': stage, 'budget': budget, 'partition': partition,
                          'model_count': len(rows), 'available_count': len(usable),
                          'detected_count': sum(r['detected'] for r in rows),
                          'below_detection_limit_count': sum(r['rho_status'] == 'below_detection_limit' for r in rows),
                          'unavailable_count': len(rows)-len(usable)})
        for a, b in itertools.combinations(sorted(rows, key=lambda r: r['model_id']), 2):
            paired_rows.append(compare(a, b, curves, samples=samples, seed=seed))
        valid = [r for r in rows if r['rho'] is not None and r['dtr'] is not None]
        coefficient = None
        reason = 'insufficient_detected_models'
        if len(valid) >= 2:
            if len({r['rho'] for r in valid}) > 1 and len({r['dtr'] for r in valid}) > 1:
                coefficient = float(spearmanr([r['rho'] for r in valid], [r['dtr'] for r in valid]).statistic)
                reason = None
            else:
                reason = 'constant_rank_variable'
        correlations.append({'material': material, 'stage': stage, 'budget': budget, 'partition': partition,
                             'detected_models_used': len(valid), 'spearman_rho_dtr': coefficient,
                             'reason': reason, 'interpretation': 'descriptive_detected_subset_only'})
    longitudinal = []
    indexed = {(r['material'], r['model_id'], r['partition']): r for r in all_summaries}
    for short in all_summaries:
        if short['stage'] != 'short':
            continue
        long = indexed.get((short['material'], short['model_id'] + '-long', short['partition']))
        if long is None:
            continue
        if short['basis_type'] != long['basis_type'] or short['absolute_basis_num'] != long['absolute_basis_num']:
            raise ValueError('Longitudinal basis mismatch')
        pair = compare(long, short, curves, samples=samples, seed=seed)
        delta_dtr = long['dtr'] - short['dtr']
        rho = pair['rho_difference']
        pair.update(comparison='long_minus_short', dtr_difference=delta_dtr,
                    direction_agrees_with_dtr=bool(np.sign(rho) == np.sign(delta_dtr)) if rho is not None else None)
        longitudinal.append(pair)
    output.mkdir(parents=True)
    csv_write(output / 'models.csv', ranked)
    csv_write(output / 'detectability.csv', detection)
    csv_write(output / 'paired-comparisons.csv', paired_rows, fields=list(paired_rows[0]) if paired_rows else ['status'])
    csv_write(output / 'rank-correlations.csv', correlations)
    csv_write(output / 'short-long.csv', longitudinal, fields=list(longitudinal[0]) if longitudinal else ['status'])
    save_json(output / 'provenance.json', {'validation_only': validation, 'sources': sources, 'model_count': len(curves),
              'bootstrap_samples': samples, 'bootstrap_seed': seed, 'primary_partition': 'near-target',
              'rho_censoring': 'Missing below detection limit; never replaced by zero',
              'limits': 'Four structures, one training seed; unadjusted pairwise intervals; deterministic shared inference bias not estimated'})
    if make_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for (material, stage, budget, partition), rows in sorted(groups.items()):
            if partition != 'near-target':
                continue
            valid = [r for r in rows if r['rho'] is not None]
            fig, ax = plt.subplots(figsize=(6, 4))
            if valid:
                ax.errorbar([r['validation_mae'] for r in valid], [r['rho'] for r in valid],
                            yerr=np.array([[r['rho']-r['rho_ci_low'] for r in valid], [r['rho_ci_high']-r['rho'] for r in valid]]), fmt='o')
                for r in valid:
                    ax.annotate(f"{r['basis_type'][0].upper()}{r['absolute_basis_num']}", (r['validation_mae'], r['rho']))
            else:
                ax.text(.5, .5, 'No reportable rho', ha='center', transform=ax.transAxes)
            ax.set(xlabel='Validation MAE (eV)', ylabel='Detected spectral roughness rho', title=f'{material} {stage} {budget}')
            fig.tight_layout()
            fig.savefig(output / f'{material}-{stage}-mae-rho.png', dpi=160)
            fig.savefig(output / f'{material}-{stage}-mae-rho.svg')
            plt.close(fig)
    text = ['# S5 spectral analysis' + (' — validation only' if validation else ''), '',
            'Primary partition: near-target. All comparisons are grouped by material × stage × budget.',
            'Missing rho remains missing. Pareto points and ranks describe only the detected subset; pairwise CI excludes zero before interpreting a difference.', '',
            '| Material | Stage | Models | Detected | Below detection limit | Unavailable |', '|---|---|---:|---:|---:|---:|']
    for row in detection:
        if row['partition'] == 'near-target':
            text.append(f"| {row['material']} | {row['stage']} | {row['model_count']} | {row['detected_count']} | {row['below_detection_limit_count']} | {row['unavailable_count']} |")
    text += ['', 'Tables: models.csv, detectability.csv, paired-comparisons.csv, rank-correlations.csv, short-long.csv.',
             'Spearman is descriptive and uses detected models only. Pairwise 95% intervals are not corrected for multiple comparisons.',
             'Bootstrap resamples four structures with both paths together; it does not cover shared deterministic inference bias or all inference noise uncertainty.',
             'A0/A2 mechanism conclusions are not automatically inferred from correlations; A2 in this preparation has inputs only.', '']
    (output / 'results.md').write_text('\n'.join(text))
    return {'models': len(curves), 'groups': len(groups), 'pairwise_comparisons': len(paired_rows), 'longitudinal_comparisons': len(longitudinal)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation', action='store_true')
    a = parser.parse_args()
    paths = a.inputs or [model_root(m, r) / 'results.csv' for m, r in model_plan()]
    analyze(paths, a.output, validation=a.validation)


if __name__ == '__main__':
    main()
