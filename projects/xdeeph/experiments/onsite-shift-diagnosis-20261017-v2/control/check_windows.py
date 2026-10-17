"""CPU check using a retained v1 audit H; no inference or new raw H."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import zipfile
from pathlib import Path
import diagnosis_full as d
import numpy as np


def main():
    assert os.environ.get('SLURM_JOB_ID')
    m = d.MS[6]
    source = d.V/'models'/m['id']
    receipts = list(source.glob('validation-tasks/*/run/receipt.json'))
    found = [(p, d.load(p)) for p in receipts]
    found = [(p, r) for p, r in found if r.get('audit_files')]
    assert len(found) == 1, found
    receipt_path, receipt = found[0]
    sid = receipt['audit_structure']
    raw = [Path(q['path']) for q in receipt['audit_files'] if Path(q['path']).name == 'hamiltonian_pred.h5']
    assert len(raw) == 1
    out = d.E/'window-preflight';out.mkdir(exist_ok=True)
    protect = d.p.Protection(out/'protection')
    graph = d.p.GRAPHS['CrI3']
    reference = source/'validation'/f'{sid}.npz'
    protect.add(graph, receipt_path, raw[0], reference, Path(__file__), d.C/'diagnosis_full.py')
    with zipfile.ZipFile(graph) as z:
        allids = list(map(str, d.p.rd(z, '__info__:all_structure_id')))
        index = allids.index(sid)
        rec = d.p.record(z, index)
    counts, overlap = d.p.sb_for(rec, 'CrI3', protect)
    sites = d.p.onsite(rec, overlap)
    pred = d.p.pc.read_hdf5_blocks(raw[0], rec['edge_key'], counts)
    dft = d.p.pc.decode_graph_labels(rec['label'], rec['shape_mask'], rec['edge_key'], counts, 19)
    oracle = d.p.scalar_add(pred, sites, d.p.labels(pred, dft, sites))
    ctx = d.Context(rec, overlap, 'CrI3', graph, index)
    windows = np.array([ctx.energy_windows(h) for h in [dft, pred, oracle]])
    with np.load(reference) as a:
        old = a['energies'][[0, 1, 6]]
    reproduction = float(np.max(abs(windows[:, 0]-old)))
    assert reproduction < 1e-8, reproduction
    names, linear, direct, energy, orth = d.decompose(ctx, oracle, dft)
    assert np.max(abs(energy-windows[2])) < 1e-8
    assert np.isfinite(direct).all() and np.isfinite(linear).all()
    # Independent central finite difference checks the oracle HF derivative.
    eps = 1e-3
    delta = [a-b for a, b in zip(dft, oracle)]
    plus = ctx.energy_windows([a+eps*b for a, b in zip(oracle, delta)])
    minus = ctx.energy_windows([a-eps*b for a, b in zip(oracle, delta)])
    fd = (plus-minus)/(2*eps)
    contraction_error = float(np.max(abs(fd-linear.sum(axis=1))))
    assert np.allclose(fd, linear.sum(axis=1), rtol=1e-5, atol=1e-6), (fd, linear.sum(axis=1))
    np.savez_compressed(out/'statistics.npz', windows=windows, categories=np.array(names),
                        linear=linear, direct=direct, finite_difference=fd)
    protect.finish()
    d.save(out/'completion.json', dict(done=True, model=m['id'], structure=sid,
           v1_max_energy_difference=reproduction, oracle_HF_central_difference_max_error=contraction_error,
           S_orthogonality_max_error=orth, original_H_unchanged=True))
    print('WINDOW_PREFLIGHT_PASSED', reproduction, contraction_error, flush=True)


if __name__ == '__main__':
    main()
