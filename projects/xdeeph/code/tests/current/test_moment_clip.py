"""Moment clipping regression. Slow CPU model test: RUN_MOMENT_CLIP_SLOW=1.

Default runner: PYTHONPATH=code python -B -m unittest code/tests/current/test_moment_clip.py
The slow test is opt-in, requires an allocated CPU Slurm job, fp64, bs=1.
"""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

import numpy as np
from common import moment_clip as mc

AUDIT = mc.TRAINING_RANGES.parent


def read(z, key):
    return np.load(io.BytesIO(z.read(key + '.npy')), allow_pickle=False)


def record(material, sid):
    with zipfile.ZipFile(mc.GRAPHS[material]) as z:
        ids = list(map(str, read(z, '__info__:all_structure_id')))
        i = ids.index(sid)
        return read(z, f'{i}:magmom').astype(np.float64), read(z, f'{i}:x')


class MomentClipTests(unittest.TestCase):
    def test_in_range_byte_identical_and_copy(self):
        m, x = record('NiBr2', '107')
        out, changes = mc.clip_magnetic_moments(m, x, 'NiBr2')
        self.assertEqual(m.tobytes(), out.tobytes())
        self.assertFalse(np.shares_memory(m, out))
        self.assertEqual(changes, [])

    def test_129_264_exact_lower_directions_flags_and_idempotence(self):
        for sid, atom in [('129', 2), ('264', 5)]:
            m, x = record('NiBr2', sid)
            before = m.tobytes()
            bounds = mc.load_training_range('NiBr2')
            report = mc.check_moments_in_range(m, x, 'NiBr2')
            out, changes = mc.clip_magnetic_moments(m, x, 'NiBr2')
            self.assertEqual(report, changes)
            self.assertEqual([r['atom_index'] for r in changes], [atom])
            self.assertEqual(out[atom, 1], bounds.lower)
            self.assertEqual(out[:, [0, 2, 3]].tobytes(), m[:, [0, 2, 3]].tobytes())
            self.assertEqual(before, m.tobytes())
            twice, second = mc.clip_magnetic_moments(out, x, 'NiBr2')
            self.assertEqual(out.tobytes(), twice.tobytes())
            self.assertEqual(second, [])
            raw, disabled = mc.clip_magnetic_moments(m, x, 'NiBr2', enabled=False)
            self.assertEqual(before, raw.tobytes())
            self.assertEqual(disabled, [])
            self.assertFalse(np.shares_memory(m, raw))

    def test_ligands_4_171_unchanged(self):
        for sid in ['4', '171']:
            m, x = record('NiBr2', sid)
            out, changes = mc.clip_magnetic_moments(m, x, 'NiBr2')
            self.assertEqual(m[x == 35].tobytes(), out[x == 35].tobytes())
            self.assertEqual(changes, [])

    def test_all_1480_graphs_exact_audit_atom_set(self):
        actual, expected, count = set(), set(), 0
        with (AUDIT / 'outside-atoms.csv').open() as f:
            for r in csv.DictReader(f):
                if int(r['atomic_number']) in (24, 28):
                    expected.add((r['material'], r['structure_id'], int(r['atom_index_0based'])))
        for material, path in mc.GRAPHS.items():
            bounds = mc.load_training_range(material)
            with zipfile.ZipFile(path) as z:
                for i, sid in enumerate(read(z, '__info__:all_structure_id')):
                    m, x = read(z, f'{i}:magmom'), read(z, f'{i}:x')
                    before = m.tobytes()
                    out, changes = mc.clip_magnetic_moments(m, x, material, training_range=bounds)
                    actual.update((material, str(sid), r['atom_index']) for r in changes)
                    self.assertEqual(before, m.tobytes())
                    self.assertEqual(out[:, [0, 2, 3]].tobytes(), m[:, [0, 2, 3]].tobytes())
                    if not changes:
                        self.assertEqual(before, out.tobytes())
                    count += 1
        self.assertEqual(count, 1480)
        self.assertEqual(actual, expected)

    def test_different_split_recomputed_not_reference_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp) / 'dataset_split.json'
            split.write_text(json.dumps({'train': ['264']}))
            bounds = mc.load_training_range('NiBr2', split)
            m, x = record('NiBr2', '264')
            self.assertEqual(bounds.lower, m[x == 28, 1].min())
            self.assertEqual(bounds.upper, m[x == 28, 1].max())
            self.assertFalse(bounds.provenance['split_matches'])
            self.assertEqual(bounds.provenance['ranges_csv_sha256'], mc.sha256(mc.TRAINING_RANGES))
            self.assertNotEqual(bounds.lower, mc.load_training_range('NiBr2').lower)

    def test_both_materials_upper_lower_ligand_and_validation(self):
        for material, (z, element) in mc.MAGNETIC.items():
            bounds = mc.load_training_range(material)
            m = np.array([[1., bounds.lower - .1, 43., -21.],
                          [1., bounds.upper + .1, 171., 91.],
                          [0., 50., -0., 0.]])
            out, changes = mc.clip_magnetic_moments(m, np.array([z,z,35]), material)
            np.testing.assert_array_equal(out[:,1], [bounds.lower,bounds.upper,50.])
            self.assertEqual([r['element'] for r in changes], [element, element])
            self.assertEqual(out[:,[0,2,3]].tobytes(), m[:,[0,2,3]].tobytes())
        with self.assertRaises(ValueError):
            mc.clip_magnetic_moments(np.ones((2,3)), [28,28], 'NiBr2')
        with self.assertRaises(ValueError):
            mc.clip_magnetic_moments(np.array([[1.,np.nan,0.,0.]]), [28], 'NiBr2')

    def test_new_entry_always_writes_records_and_raw_requires_reason(self):
        split = mc.load_training_range('NiBr2').provenance['model_split']
        with tempfile.TemporaryDirectory() as tmp:
            for sid, size in [('264', 1), ('107', 0)]:
                m, x = record('NiBr2', sid)
                out, changes = mc.prepare_moments(m, x, 'NiBr2', Path(tmp)/sid, split=split)
                self.assertEqual(len(changes), size)
                self.assertEqual(json.loads((Path(tmp)/sid/'clipped-moments.json').read_text()), changes)
            with self.assertRaises(ValueError):
                mc.prepare_moments(m, x, 'NiBr2', tmp, split=split, enabled=False)
            mc.prepare_moments(m, x, 'NiBr2', tmp, split=split, enabled=False,
                               raw_reason='Regression control for identical in-range H')
            self.assertEqual(json.loads((Path(tmp)/'clipped-moments.json').read_text()), [])


@unittest.skipUnless(os.environ.get('RUN_MOMENT_CLIP_SLOW') == '1',
                     'slow: set RUN_MOMENT_CLIP_SLOW=1 inside CPU Slurm allocation')
class MomentClipSlowTests(unittest.TestCase):
    slow = True

    def test_model_264_energy_and_107_hamiltonian(self):
        script = mc.ROOT/'experiments/moment-clip-code-20261019-v1/control/integration.py'
        subprocess.run(['/share/lws/environments/deeph/bin/python', '-B', str(script)], check=True)


if __name__ == '__main__':
    unittest.main()
