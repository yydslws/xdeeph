#!/usr/bin/env python3
"""Opt-in S3c review aid: unfrozen K candidates and plots. No freeze operation.

This command is deliberately not invoked by S3a/S3b. It cannot write CURRENT.md,
select a plateau band or compute E/rho. The primary partition remains near-target.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from evaluation.spectral_s3 import ROOT, METHOD, PARTITIONS, curve_plan
from evaluation.spectral_s2 import plot_noise, save_json, write_csv


def validate_rows(rows):
    """Require precisely the aligned 20 pilot curves × 4 partitions × 37 bins."""
    expected = {(c['material'], c['model_id'], c['structure_id'], c['circle'], p, k)
                for c in curve_plan() for p in PARTITIONS for k in range(37)}
    seen = set()
    for row in rows:
        key = (row['material'], row['model_id'], row['structure_id'], int(row['circle']),
               row['partition'], int(row['abs_k']))
        if key in seen:
            raise ValueError(f'Duplicate spectral bin: {key}')
        if key not in expected:
            raise ValueError(f'Unexpected spectral bin: {key}')
        seen.add(key)
        for field in ('P', 'N'):
            value = float(row[field])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {field}: {key}')
    if seen != expected:
        raise ValueError(f'Incomplete pilot spectra: missing {len(expected - seen)} bins')


def crossing_candidate(P, N):
    """First median(P) < 10 median(N), separately across aligned curves.

    DC excluded. Inspect 1..36 as in the plan. A first crossing at Nyquist is
    retained as a diagnostic, but is not a usable K (it would leave no tail).
    Zero noise never receives an epsilon or manufactured finite ratio.
    """
    P, N = np.asarray(P, dtype=float), np.asarray(N, dtype=float)
    if P.ndim != 2 or P.shape != N.shape or P.shape[1] != 37 or not len(P):
        raise ValueError('Expected aligned nonempty (curves,37) spectra')
    if np.any(~np.isfinite(P)) or np.any(~np.isfinite(N)) or np.any(P < 0) or np.any(N < 0):
        raise ValueError('Invalid spectrum')
    mp, mn = np.median(P, axis=0), np.median(N, axis=0)
    crossings = np.flatnonzero(mp[1:] / 10 < mn[1:]) + 1
    first = int(crossings[0]) if crossings.size else None
    if not np.any(mn[1:] > 0):
        reason = 'noise_not_estimated'
    elif first is None:
        reason = 'no_crossing'
    elif first == 36:
        reason = 'nyquist_crossing_leaves_no_high_order_tail'
    else:
        reason = None
    return {'first_crossing_order': first, 'K_candidate': first if reason is None else None,
            'reason': reason, 'frozen': False, 'curve_count': len(P)}, mp, mn


def review(rows, output):
    validate_rows(rows)
    output = Path(output)
    # Always a new, explicitly review-only output directory; cannot overwrite
    # protocol files, inference results or an earlier review.
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    for row in rows:
        key = (row['material'], row['partition'])
        curve = (row['model_id'], row['structure_id'], int(row['circle']))
        groups.setdefault(key, {}).setdefault(curve, {'P': np.zeros(37), 'N': np.zeros(37)})
        for name in ('P', 'N'):
            groups[key][curve][name][int(row['abs_k'])] = float(row[name])
    candidates = []
    for (material, part), curves in sorted(groups.items()):
        order = sorted(curves)
        result, mp, mn = crossing_candidate(np.stack([curves[c]['P'] for c in order]),
                                           np.stack([curves[c]['N'] for c in order]))
        candidates.append({'material': material, 'partition': part,
                           'primary_partition': part == 'near-target', **result})
        plot_noise(output / 'figures' / f'{material}-{part}-medians', f'{material}/{part}: pilot medians (unfrozen)', mp, {'median': mn})
        for curve in order:
            model, sid, circle = curve
            plot_noise(output / 'figures' / material / model / sid / f'circle{circle}-{part}',
                       f'{material}/{model}/{sid}/circle{circle}/{part}', curves[curve]['P'], {'ab': curves[curve]['N']})
    write_csv(output / 'K_candidates.csv', candidates)
    save_json(output / 'review.json', {'status': 'unfrozen_candidates_only', 'rule': 'first median(P) < 10*median(N), orders 1..36',
              'candidates': candidates, 'plateau_band': None, 'primary_partition': 'near-target',
              'CURRENT_written': False, 'formal_metrics_computed': False})
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New review-only directory (must not exist)')
    args = parser.parse_args()
    rows = []
    for material in ('CrI3', 'NiBr2'):
        with (ROOT / 'results' / material / METHOD / 'pilot_spectra.csv').open() as handle:
            rows.extend(csv.DictReader(handle))
    print(json.dumps(review(rows, args.output), indent=2))


if __name__ == '__main__':
    main()
