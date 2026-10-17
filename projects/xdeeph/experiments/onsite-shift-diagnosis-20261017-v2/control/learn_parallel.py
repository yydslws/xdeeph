"""Exact v1 nested-CV search, split by variant/category/outer fold on Slurm."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import sys
import json
import tempfile
from pathlib import Path
import diagnosis_parallel as d
import numpy as np


def read_rows(m):
    with np.load(d.dest(m)/'train.npz') as a:
        return {k: a[k].copy() for k in a.files}


def columns(a):
    allcols = list(range(a['X'].shape[1]))
    groups = json.loads(str(a['feature_groups_json'].item()))
    return dict(full=allcols, **{'without_'+k: [i for i in allcols if i not in v]
                               for k, v in groups.items()})


def prepare(m):
    d.dataset(m, 'train')
    a = read_rows(m)
    tasks = [dict(variant=v, category=str(cat), fold=fold)
             for v in columns(a) for cat in sorted(set(a['categories']))
             for fold in range(6)]  # 0..4 outer folds; 5 full train-only refit
    d.save(d.dest(m)/'learning-tasks.json', tasks)
    print('PREPARED', m['id'], len(tasks), flush=True)


def shard(m, index):
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import Ridge
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.neural_network import MLPRegressor
    from sklearn.model_selection import GroupKFold, GridSearchCV
    task = d.load(d.dest(m)/'learning-tasks.json')[index]
    variant, category, fold = task['variant'], task['category'], task['fold']
    out = d.dest(m)/'learning-shards'/f'{index:03d}'
    out.mkdir(parents=True, exist_ok=False)
    protect = d.p.Protection(out/'protection')
    protect.add(d.dest(m)/'train.npz', d.dest(m)/'learning-tasks.json', Path(__file__))
    a = read_rows(m)
    cols = columns(a)[variant]
    mask = a['categories'].astype(str) == category
    x, target, groups = a['X'][mask][:, cols], a['y'][mask], a['groups'][mask].astype(str)
    assert np.isfinite(x).all() and np.isfinite(target).all()
    if fold == 5:
        train, test = np.arange(len(target)), np.array([], dtype=int)
    else:
        train, test = list(GroupKFold(5).split(x, target, groups))[fold]
    assert not len(test) or not set(groups[train]) & set(groups[test])
    candidates = {
        'ridge': (Ridge(), {'alpha': [1e-6, 1e-4, 1e-2, 1., 100.]}),
        'krr': (KernelRidge(kernel='rbf'), {'alpha': [1e-6, 1e-4, 1e-2, 1.], 'gamma': [.01, .1, 1.]}),
        'mlp': (MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=1000,
                             random_state=20261017, early_stopping=False), {'alpha': [1e-4, 1e-2]})}
    def estimator(model):
        return TransformedTargetRegressor(regressor=Pipeline([('scale', StandardScaler()), ('model', model)]),
                                          transformer=StandardScaler())
    mon = d.p.Monitor(out)
    scratch = Path(tempfile.mkdtemp(prefix='onsite-v2-parallel-learn-', dir='/tmp'))
    os.environ['JOBLIB_TEMP_FOLDER'] = str(scratch)
    passed = False
    try:
        scores, predictions = {}, {}
        best, winner = None, None
        for name, (model, grid) in candidates.items():
            gs = GridSearchCV(estimator(model), {'regressor__model__'+k: v for k, v in grid.items()},
                              cv=GroupKFold(5), scoring='neg_mean_squared_error', n_jobs=1, error_score='raise')
            gs.fit(x[train], target[train], groups=groups[train])
            scores[name] = dict(cv_MSE_eV2=-float(gs.best_score_), parameters=gs.best_params_)
            if len(test):
                # This refit is equivalent to the candidate refit in v1 learn.fit.
                predictions[name] = gs.predict(x[test])
            if best is None or gs.best_score_ > best.best_score_:
                best, winner = gs, name
            print('SEARCHED', m['id'], task, name, flush=True)
        if fold == 5:
            joblib.dump(best.best_estimator_, out/'model.joblib', compress=3)
        else:
            np.savez_compressed(out/'predictions.npz', test=test, selected=predictions[winner],
                                **predictions)
        d.save(out/'result.json', dict(**task, selected=winner, train_only_search=scores,
                                      columns=cols, rows=len(target), structure_groups=len(set(groups))))
        protect.finish()
        passed = True
    finally:
        mon.close(out/'resources.json', passed)
        scratch.rmdir()
    d.save(out/'completion.json', dict(done=True, **task))


def merge(m):
    import joblib
    from sklearn.metrics import r2_score
    a = read_rows(m)
    cols = columns(a)
    tasks = d.load(d.dest(m)/'learning-tasks.json')
    models, summary, predictions = {}, {}, {}
    for variant in cols:
        models[variant], summary[variant] = {}, {}
        predictions[variant] = np.zeros(len(a['y']))
        for category in sorted(set(a['categories'].astype(str))):
            mask = a['categories'].astype(str) == category
            target = a['y'][mask]
            cv = np.full(len(target), np.nan)
            families = {name: np.full(len(target), np.nan) for name in ['ridge', 'krr', 'mlp']}
            coverage = np.zeros(len(target), dtype=int)
            final = None
            for index, task in enumerate(tasks):
                if task['variant'] != variant or task['category'] != category:
                    continue
                out = d.dest(m)/'learning-shards'/f'{index:03d}'
                assert d.load(out/'completion.json')['done']
                result = d.load(out/'result.json')
                if task['fold'] == 5:
                    final = result
                    models[variant][category] = joblib.load(out/'model.joblib')
                else:
                    with np.load(out/'predictions.npz') as p:
                        test = p['test'];coverage[test] += 1;cv[test] = p['selected']
                        for name in families:
                            families[name][test] = p[name]
            assert final is not None and np.all(coverage == 1) and np.isfinite(cv).all()
            predictions[variant][mask] = cv
            summary[variant][category] = dict(
                selected=final['selected'], rows=len(target), structure_groups=final['structure_groups'],
                nested_CV_R2=float(r2_score(target, cv)), nested_CV_MSE_eV2=float(np.mean((target-cv)**2)),
                candidate_nested_CV_R2={name: float(r2_score(target, pred)) for name, pred in families.items()},
                train_only_search=final['train_only_search'])
    out = d.dest(m)/'learning';out.mkdir(exist_ok=True)
    joblib.dump(dict(models=models, columns=cols,
                     feature_groups=json.loads(str(a['feature_groups_json'].item()))), out/'models.joblib', compress=3)
    np.savez_compressed(out/'cv-predictions.npz', y=a['y'], categories=a['categories'], groups=a['groups'], **predictions)
    d.save(out/'learning.json', summary)
    d.save(out/'completion.json', dict(done=True, train_only=True, parallel_shards=len(tasks),
                                      grouping='geometry' if m['material'] == 'CrI3' else 'structure'))
    print('MERGED', m['id'], len(tasks), flush=True)


if __name__ == '__main__':
    assert os.environ.get('SLURM_JOB_ID'), 'CPU Slurm only'
    command, index = sys.argv[1], int(sys.argv[2])
    m = d.MS[index]
    if command == 'prepare':
        prepare(m)
    elif command == 'shard':
        shard(m, int(os.environ['SLURM_ARRAY_TASK_ID']))
    elif command == 'merge':
        merge(m)
    else:
        raise ValueError(command)
