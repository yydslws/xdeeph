"""Input-only invariant features and structure-grouped correction learning.

Run fitting on a CPU allocation: python learn.py TRAIN_ROWS.npz OUTPUT_DIR.
Rows contain X, y, categories, groups; optional feature_groups_json.
"""
import json
import itertools
import time
from pathlib import Path
import numpy as np

SEED = 20261017
# 75 distance bins, two moments, two bond descriptors, 3 scalar invariants,
# and up to 6 eigenvalues of the spatial spin-scalar onsite block.
FEATURE_GROUPS = {"magnetic": list(range(150)), "bond": [150, 151],
                  "onsite": list(range(152, 161))}


def features(rec, pred, onsites):
    pos = np.asarray(rec['pos'], float)
    lat = np.asarray(rec['lattice'], float).reshape(3, 3)
    mag = np.asarray(rec['magmom'], np.float64)
    theta, phi = np.deg2rad(mag[:, 2]), np.deg2rad(mag[:, 3])
    directions = np.c_[np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)]
    atoms = np.asarray(rec['x'])
    magnetic = np.flatnonzero(np.isin(atoms, [24, 28]))
    # Reciprocal-vector bounds guarantee completeness even for skew cells.
    extent = np.ceil(7.5*np.linalg.norm(np.linalg.inv(lat), axis=0)).astype(int)+1
    shifts = np.array(list(itertools.product(*[range(-int(n), int(n)+1) for n in extent]))) @ lat
    result = []
    for site in onsites:
        atom, edge = int(site['atom']), int(site['edge'])
        ix = np.asarray(site['ix'], int)
        row = np.zeros(161, float)
        distance = np.linalg.norm(pos[magnetic][None] + shifts[:, None] - pos[atom], axis=-1)
        valid = (distance > 1e-7) & (distance <= 7.5+1e-9)
        image, neighbor = np.where(valid)
        ds = distance[image, neighbor]
        us = directions[magnetic[neighbor]]
        # Nearest 0.1 A shell; periodic images remain distinct neighbors.
        bins = np.clip(np.floor(ds*10+0.5).astype(int)-1, 0, 74)
        if atoms[atom] in (24, 28):
            dot = us @ directions[atom]
            row[:75] = np.bincount(bins, weights=dot, minlength=75)
            row[75:150] = np.bincount(bins, weights=dot*dot, minlength=75)
        elif len(ds):
            # A halogen has no central spin direction. Use pairwise direction
            # dots among all magnetic neighbors within each radial shell.
            # This definition is locked before correction results are seen.
            for shell in np.unique(bins):
                near = us[bins == shell]
                dots = (near @ near.T)[np.triu_indices(len(near), k=1)]
                row[shell] = dots.sum()
                row[75+shell] = np.sum(dots*dots)
            bonded = us[ds <= ds.min()+0.15]
            pairs = [bonded[i]@bonded[j] for i in range(len(bonded)) for j in range(i)]
            row[150] = np.mean(pairs) if pairs else 0.
            row[151] = np.linalg.norm(bonded.sum(axis=0))
        block = np.asarray(pred[edge], np.complex128)
        n = block.shape[0]//2
        h0 = (block[:n, :n]+block[n:, n:])/2
        h0 = h0[np.ix_(ix, ix)]
        h0 = (h0+h0.conj().T)/2
        eigen = np.linalg.eigvalsh(h0)
        if len(eigen)>6:
            raise ValueError('onsite spatial block exceeds six eigenvalues')
        row[152:155] = [np.trace(h0).real, np.linalg.norm(h0), np.sum(eigen*eigen)]
        row[155:155+len(eigen)] = eigen
        result.append(row)
    return np.asarray(result).reshape(-1, 161), FEATURE_GROUPS.copy()


def fit(rows_path, out):
    """Fit each category; return JSON summary and persist deployable pipelines.

    models.joblib: {'models': {variant: {category: estimator}},
                   'columns': {variant: column_indices}, 'feature_groups': ...}.
    Estimators take X[:, columns[variant]]. Feature/target scaling is fit only
    inside each training fold. The target scaler preserves original eV units.
    """
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import Ridge
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.neural_network import MLPRegressor
    from sklearn.model_selection import GroupKFold, GridSearchCV
    from sklearn.metrics import r2_score

    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    timing = []
    def record_time(phase, family, nrows, seconds):
        timing.append(dict(category=category, variant=variant, phase=phase,
                           family=family, nrows=int(nrows), seconds=float(seconds),
                           scaling_group='krr' if family=='krr' and phase=='grid_search_including_refit' else 'non_krr'))
        elapsed = time.perf_counter()-started
        krr = sum(t['seconds'] for t in timing if t['scaling_group']=='krr')
        (out/'timing.json').write_text(json.dumps(dict(events=timing,
            elapsed_seconds=elapsed, krr_seconds=krr, non_krr_seconds=max(0.,elapsed-krr)),indent=2)+'\n')
    with np.load(rows_path, allow_pickle=False) as a:
        X = a['X']; y = a['y']; categories = a['categories'].astype(str); groups = a['groups'].astype(str)
        fgroups = json.loads(str(a['feature_groups_json'].item())) if 'feature_groups_json' in a else FEATURE_GROUPS
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('nonfinite training rows')
    all_columns = list(range(X.shape[1]))
    columns = {'full': all_columns}
    columns.update({'without_'+name: [i for i in all_columns if i not in indices] for name, indices in fgroups.items()})
    def estimator(model):
        return TransformedTargetRegressor(regressor=Pipeline([('scale', StandardScaler()), ('model', model)]), transformer=StandardScaler())
    candidates = {
        'ridge': (Ridge(), {'alpha': [1e-6, 1e-4, 1e-2, 1., 100.]}),
        'krr': (KernelRidge(kernel='rbf'), {'alpha': [1e-6, 1e-4, 1e-2, 1.], 'gamma': [.01, .1, 1.]}),
        'mlp': (MLPRegressor(hidden_layer_sizes=(64,64), max_iter=1000, random_state=SEED, early_stopping=False), {'alpha': [1e-4, 1e-2]})}
    def search(x, target, gg):
        splits = GroupKFold(n_splits=5)
        results = {}; best = None
        for name, (model, grid) in candidates.items():
            params = {'regressor__model__'+k: v for k,v in grid.items()}
            gs = GridSearchCV(estimator(model), params, cv=splits, scoring='neg_mean_squared_error', n_jobs=1, error_score='raise')
            began = time.perf_counter()
            gs.fit(x, target, groups=gg)
            record_time('grid_search_including_refit',name,len(target),time.perf_counter()-began)
            results[name] = {'cv_MSE_eV2': -float(gs.best_score_), 'parameters': gs.best_params_}
            if best is None or gs.best_score_ > best.best_score_:
                best = gs; winner = name
        return best, winner, results
    models = {}; summary = {}; predictions = {}
    for variant, cols in columns.items():
        models[variant] = {}; summary[variant] = {}; predictions[variant] = np.zeros(len(y))
        for category in sorted(set(categories)):
            mask = categories == category; x = X[mask][:,cols]; target = y[mask]; gg = groups[mask]
            if len(set(gg)) < 7:
                raise ValueError('nested five-fold CV needs >=7 structure groups')
            cvpred = np.empty(len(target)); family_predictions = {k: np.empty(len(target)) for k in candidates}
            for train, test in GroupKFold(5).split(x, target, gg):
                gs, winner, family = search(x[train], target[train], gg[train])
                began = time.perf_counter()
                cvpred[test] = gs.predict(x[test])
                record_time('selected_outer_predict',winner,len(train),time.perf_counter()-began)
                # Each candidate also gets a fair nested validation R2.
                for name, (model, grid) in candidates.items():
                    est = estimator(model).set_params(**family[name]['parameters'])
                    began = time.perf_counter()
                    est.fit(x[train], target[train]); family_predictions[name][test] = est.predict(x[test])
                    record_time('candidate_outer_fit_predict',name,len(train),time.perf_counter()-began)
            best, winner, scores = search(x, target, gg)
            models[variant][category] = best.best_estimator_
            predictions[variant][mask] = cvpred
            summary[variant][category] = {'selected': winner, 'rows': len(target), 'structure_groups': len(set(gg)),
                'nested_CV_R2': float(r2_score(target, cvpred)), 'nested_CV_MSE_eV2': float(np.mean((target-cvpred)**2)),
                'candidate_nested_CV_R2': {k: float(r2_score(target,v)) for k,v in family_predictions.items()},
                'train_only_search': scores}
            (out/'learning-progress.json').write_text(json.dumps(summary, indent=2)+'\n')
    began = time.perf_counter()
    joblib.dump({'models': models, 'columns': columns, 'feature_groups': fgroups}, out/'models.joblib', compress=3)
    record_time('serialize_models','other',len(y),time.perf_counter()-began)
    np.savez_compressed(out/'cv-predictions.npz', y=y, categories=categories, groups=groups, **predictions)
    (out/'learning.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def apply(model_path, X, categories, variant='full'):
    import joblib
    saved = joblib.load(model_path); categories = np.asarray(categories).astype(str)
    result = np.empty(len(X)); cols = saved['columns'][variant]
    for category in sorted(set(categories)):
        mask = categories == category
        result[mask] = saved['models'][variant][category].predict(np.asarray(X)[mask][:, cols])
    return result


if __name__ == '__main__':
    import sys
    fit(sys.argv[1], sys.argv[2])
