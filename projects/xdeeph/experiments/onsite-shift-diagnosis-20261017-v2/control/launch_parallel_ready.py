"""Resume submission after Slurm expired an already successful pilot's job ID."""
import hashlib
import json
import submit_parallel as s

original_submit = s.submit


def submit(name, script, args=(), dep=(), **kwargs):
    if name == 'osp-equivalence':
        # Already actually submitted before the expired-dependency rejection.
        record = s.load(s.C/'submission-25122.json')
        assert record['name'] == name and record['script'] == script
        return '25122'
    if name == 'osp-gate':
        ni = s.load(s.E/'models/NiBr2-G96-long/pilot-tasks/000/comparison.json')
        assert ni['passed'] and ni['max_J_difference'] <= 1e-8
        assert s.load(s.E/'window-preflight/completion.json')['done']
        # Gate rechecks the persisted successful receipts; old IDs need no
        # scheduler dependency after Slurm has purged their controller records.
        dep = [job for job in dep if job not in ['25116', '25121']]
    return original_submit(name, script, args, dep=dep, **kwargs)


if __name__ == '__main__':
    p = s.C/'sha256-parallel-before.json'
    inventory = s.load(p)
    source = s.C/'launch_parallel_ready.py'
    inventory[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    s.save(p, inventory)
    s.submit = submit
    s.launch()
