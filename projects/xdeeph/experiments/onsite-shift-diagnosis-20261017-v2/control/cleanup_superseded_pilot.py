"""Delete only this task's raw H after the rank-corrected pilot passes."""
import os
import json
import hashlib
import socket
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parents[1]
M = E/'models/CrI3-G160-short-seed42'
C = E/'control'


def load(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8*2**20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert os.environ.get('SLURM_JOB_ID')
    passed = load(M/'pilot-rank-tasks/000/comparison.json')
    assert passed['passed'] and passed['max_J_difference'] <= 1e-8
    replacement = load(M/'pilot-rank-tasks/000/run/receipt.json')
    assert replacement['status'] == 'done' and replacement['audit_files']
    for item in replacement['audit_files']:
        p = Path(item['path'])
        assert p.stat().st_size == item['bytes'] > 0 and sha(p) == item['sha256']
    receipt_path = M/'pilot-tasks/000/run/receipt.json'
    old = load(receipt_path)
    assert old['status'] == 'failed' and 'rank deficient' in old['reason'], old
    assert old['hostname'] == socket.gethostname()
    scratch = Path(old['scratch'])
    assert scratch.parent == Path('/tmp') and scratch.name.startswith('storage-slim-25117-')
    assert scratch.is_dir() and not scratch.is_symlink() and (scratch/'.owned-task').is_file()
    plan = []
    for item in old['raw']:
        p = Path(item['path'])
        assert p.is_relative_to(scratch/'outputs') and not p.is_symlink()
        assert p.name == 'hamiltonian_pred.h5'
        stat = M/'pilot'/f"{item['state_id']}.npz"
        assert stat.is_file() and stat.stat().st_size > 0
        with np.load(stat, allow_pickle=False) as a:
            assert np.isfinite(a['energies']).all() and np.isfinite(a['x']).all()
            assert str(a['structure'].item()) == item['state_id']
        assert p.stat().st_size == item['bytes'] > 0 and sha(p) == item['sha256']
        plan.append(dict(path=str(p), bytes=item['bytes'], sha256=item['sha256'],
                         statistics=str(stat), statistics_sha256=sha(stat)))
    assert len(plan) == 20
    # Commit the exact deletion inventory first. Never traverse or remove the
    # scratch tree, model copies, input graphs, configs, logs or shared cache.
    manifest = dict(done=False, experiment=E.name, reason='rank-deficient pilot superseded',
                    original_receipt=str(receipt_path), original_receipt_sha256=sha(receipt_path),
                    replacement_receipt=str(M/'pilot-rank-tasks/000/run/receipt.json'),
                    node=socket.gethostname(), raw_files=plan)
    out = C/'superseded-pilot-cleanup.json'
    out.write_text(json.dumps(manifest, indent=2)+'\n')
    for item in plan:
        Path(item['path']).unlink()
    manifest.update(done=True, raw_bytes_freed=sum(item['bytes'] for item in plan),
                    configs_graphs_models_logs_preserved=True)
    out.write_text(json.dumps(manifest, indent=2)+'\n')
    print('SUPERSEDED_PILOT_RAW_CLEANUP', manifest['raw_bytes_freed'], flush=True)


if __name__ == '__main__':
    main()
