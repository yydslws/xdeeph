"""Recover exact cached atom IDs for Ni train labels; never infer row identity from edge order."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import sys
import zipfile
from pathlib import Path
import learn_parallel as learning
import numpy as np

d = learning.d


def prepare(m):
    assert m['material'] == 'NiBr2'
    out = d.dest(m)
    assert not (out/'train.npz').exists(), 'Do not overwrite a completed train dataset'
    protection = d.p.Protection(out/'label-alignment/protection')
    protection.add(d.p.GRAPHS['NiBr2'], Path(m['split']), Path(__file__))
    xs, ys, groups, slots, geometries, mappings = [], [], [], [], [], []
    max_x_error, max_y_error = 0., 0.
    ids = d.rows(m, 'train')
    with zipfile.ZipFile(d.p.GRAPHS['NiBr2']) as z:
        lookup = {str(s): i for i, s in enumerate(d.p.rd(z, '__info__:all_structure_id'))}
        for sid in ids:
            compact = d.V/'models'/m['id']/'train'/f'{sid}.npz'
            original = d.p.NI/'retry2/models'/m['id']/'onsite'/f'{sid}.npz'
            protection.add(compact, original)
            with np.load(compact) as a:
                mask = a['categories'].astype(str) == 'Ni_d'
                x, y = a['X'][mask].copy(), a['y'][mask].copy()
            with np.load(original) as a:
                atoms = a['Ni_atom'].astype(int)
                pred, dft, overlap = a['Ni_model'], a['Ni_DFT'], a['Ni_Sdd']
            rec = {key: d.p.rd(z, f'{lookup[sid]}:{key}') for key in ['x', 'pos', 'lattice', 'magmom']}
            assert len(atoms) == len(y) == len(set(atoms))
            assert np.all(rec['x'][atoms] == 28)
            sites = [dict(atom=int(atom), edge=i, ix=np.arange(len(s)), S=s, category='Ni_d')
                     for i, (atom, s) in enumerate(zip(atoms, overlap))]
            check_x, _ = d.learn.features(rec, pred, sites)
            check_y = d.p.labels(pred, dft, sites)
            xe, ye = float(np.max(abs(x-check_x))), float(np.max(abs(y-check_y)))
            assert xe < 1e-12 and ye < 1e-12, (sid, xe, ye)
            max_x_error, max_y_error = max(max_x_error, xe), max(max_y_error, ye)
            xs.append(np.c_[x, d.extra(rec, atoms)])
            ys.append(y)
            groups.extend([sid]*len(y));geometries.extend([sid]*len(y))
            slots.extend([f'{atom}:Ni_d' for atom in atoms])
            mappings.append(dict(structure=sid, atoms=atoms.tolist(), source=str(original)))
    x, y = np.concatenate(xs), np.concatenate(ys)
    np.savez_compressed(out/'train.npz', X=x, y=y, categories=np.array(['Ni_d']*len(y)),
                        groups=np.array(groups), geometry=np.array(geometries), slots=np.array(slots),
                        original_y=y.copy(), geometric_means=np.zeros_like(y),
                        feature_groups_json=np.array(d.json.dumps(d.GROUPS)))
    variance = float(np.var(y))
    d.save(out/'train-variance.json', dict(Ni_d=dict(total=variance, between=0., within=variance,
           between_fraction=0., within_fraction=1.)))
    a = learning.read_rows(m)
    tasks = [dict(variant=v, category='Ni_d', fold=fold)
             for v in learning.columns(a) for fold in range(6)]
    assert len(tasks) == 30
    d.save(out/'learning-tasks.json', tasks)
    d.save(out/'label-alignment/atom-mappings.json', mappings)
    protection.finish()
    d.save(out/'label-alignment/completion.json', dict(done=True, structures=len(ids), rows=len(y),
           row_identity_source='exact Ni_atom from the onsite caches used to create v1 train labels',
           max_original_feature_error=max_x_error, max_original_label_error=max_y_error))
    print('NI_LABEL_ALIGNMENT_PASSED', m['id'], len(ids), max_x_error, max_y_error, flush=True)


if __name__ == '__main__':
    assert os.environ.get('SLURM_JOB_ID'), 'CPU Slurm only'
    prepare(d.MS[int(sys.argv[1])])
