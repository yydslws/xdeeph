"""Check split-CV against v1 on real train rows, on one CPU allocation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import json
from pathlib import Path
import learn_parallel as parallel
import numpy as np


def main():
    assert os.environ.get('SLURM_JOB_ID')
    d = parallel.d
    m = d.MS[0]
    out = d.E/'parallel-check';out.mkdir(exist_ok=False)
    protect = d.p.Protection(out/'protection')
    protect.add(Path(__file__), d.C/'learn_parallel.py', d.C/'diagnosis_parallel.py',
                d.V/'control/learn.py', Path(m['split']))
    ids = d.rows(m, 'train')[:12]
    xx, yy = [], []
    for sid in ids:
        source = d.V/'models'/m['id']/'train'/f'{sid}.npz'
        protect.add(source)
        with np.load(source) as a:
            mask = a['categories'].astype(str) == 'Ni_d'
            xx.append(a['X'][mask][:1]);yy.append(a['y'][mask][:1])
    np.savez_compressed(out/'train.npz', X=np.concatenate(xx), y=np.concatenate(yy),
                        categories=np.array(['Ni_d']*len(ids)), groups=np.array(ids),
                        feature_groups_json=np.array(json.dumps({'onsite_probe': [152, 153, 154]})))
    # Redirect only this process's new test artifacts. Old experiment files stay read-only.
    d.dest = lambda unused: out
    a = parallel.read_rows(m)
    tasks = [dict(variant=v, category='Ni_d', fold=fold)
             for v in parallel.columns(a) for fold in range(6)]
    d.save(out/'learning-tasks.json', tasks)
    d.learn.fit(out/'train.npz', out/'sequential')
    for index in range(len(tasks)):
        parallel.shard(m, index)
    parallel.merge(m)
    seq = d.load(out/'sequential/learning.json')
    par = d.load(out/'learning/learning.json')
    assert seq.keys() == par.keys()
    for variant in seq:
        s, p = seq[variant]['Ni_d'], par[variant]['Ni_d']
        assert s['selected'] == p['selected'] and s['train_only_search'] == p['train_only_search']
        assert abs(s['nested_CV_R2']-p['nested_CV_R2']) < 1e-10
        for family in ['ridge', 'krr', 'mlp']:
            assert abs(s['candidate_nested_CV_R2'][family]-p['candidate_nested_CV_R2'][family]) < 1e-10
    with np.load(out/'sequential/cv-predictions.npz') as s, np.load(out/'learning/cv-predictions.npz') as p:
        difference = max(float(np.max(abs(s[v]-p[v]))) for v in seq)
    assert difference < 1e-10
    for variant in seq:
        s = d.learn.apply(out/'sequential/models.joblib', a['X'], a['categories'], variant)
        p = d.learn.apply(out/'learning/models.joblib', a['X'], a['categories'], variant)
        assert np.max(abs(s-p)) < 1e-10
    protect.finish()
    d.save(out/'completion.json', dict(done=True, real_train_structures=len(ids), variants=len(seq),
           shards=len(tasks), max_CV_prediction_difference=difference, tolerance=1e-10,
           hyperparameters_and_selected_families_identical=True))
    print('PARALLEL_EQUIVALENCE_PASSED', difference, flush=True)


if __name__ == '__main__':
    main()
