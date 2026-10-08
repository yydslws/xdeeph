"""CPU-only S2 pipeline checks, including byte copies and the pilot gate."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import h5py
import numpy as np

from evaluation import spectral_s2 as s2
from evaluation.directional_benchmark_inputs import npy_bytes, tangent_basis, to_cartesian


class S2Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.patch_root = patch.object(s2, 'ROOT', self.root)
        self.patch_root.start()
        self.addCleanup(self.patch_root.stop)
        self.material, self.run, self.sid = s2.TARGETS[0]
        self.keys = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
        magmom = np.array([[1, 2, 45, 30], [0, 0, 0, 0]], dtype=np.float32)
        source = self.root / 'experiments/v3-gated-evaluation-20261001/NiBr2/inputs-formal-preserved/zero/NiBr2-magnetic-smoothness-zero.infer-HSwithM.memory.npz'
        source.parent.mkdir(parents=True)
        arrays = {
            'structure_id': np.asarray(self.sid + '__zero-a'), 'magmom': magmom,
            'edge_index': self.keys[:, 3:].T, 'edge_key': self.keys,
            'edge_attr': np.array([[0.], [1.], [1.]]), 'shape_mask': np.ones((3, 4), dtype=bool),
            'x': np.array([1, 2]), 'pos': np.zeros((2, 3)), 'lattice': np.eye(3),
            'label': np.zeros((3, 4)), 'mask': np.ones((3, 4)), 'overlap': np.ones((3, 4)),
            'extra_field': np.array([1.234]),
        }
        with zipfile.ZipFile(source, 'w') as archive:
            archive.writestr('__info__:all_structure_id.npy', npy_bytes(np.asarray([self.sid + '__zero-a'])))
            archive.writestr('__num_graphs__.npy', npy_bytes(np.asarray(1)))
            for field, value in arrays.items():
                archive.writestr('0:' + field + '.npy', npy_bytes(value))
        self.old_root = self.root / 'results/NiBr2/directional-metric-benchmark-capacity-scan-20260930/capacity-scan'
        radial, tangent, _ = tangent_basis(to_cartesian(magmom)[0])
        s2.save_json(self.old_root / 'benchmark_manifest.json', {'structures': [{
            'structure_id': self.sid, 'target_index': 0, 'radial': radial.tolist(), 'tangent_1': tangent.tolist(),
            'moment_magnitude': float(np.linalg.norm(to_cartesian(magmom)[0]))}]})
        old_noise = self.old_root / 'models/capacity-scan-gaussian-n96/noise_robustness.csv'
        s2.write_csv(old_noise, [
            {'structure_id': self.sid, 'partition': p, 'diagnostic': diag, 'noise_floor': value}
            for p in ('full', 'onsite', 'hopping')
            for diag, value in (('rotation_closure_error', .006), ('', .001))])
        model = self.root / 'model'
        for kind in ('params', 'states'):
            (model / kind / 'best.pytree/epoch_10').mkdir(parents=True)
        self.binding = {'stage': 'long', 'budget': 202000, 'model_path': str(model),
                        'checkpoint_epoch': 10, 'checkpoint_sha256': 'fixture'}

    def prepare(self):
        with patch.object(s2, 'checkpoint_binding', return_value=self.binding), \
             patch.object(s2, 'compatible_model', return_value=Path(self.binding['model_path'])):
            return s2.prepare(self.material, self.run, self.sid)

    def test_all_fields_copied_and_byte_identical_pseudo_with_same_identifier(self):
        m = self.prepare()
        self.assertIn('extra_field', m['graph_fields'])
        with zipfile.ZipFile(m['graph']) as full, zipfile.ZipFile(m['pseudo_graph']) as pseudo:
            self.assertEqual(int(s2.read_npy(full, '__num_graphs__.npy')), 73)
            self.assertEqual(int(s2.read_npy(pseudo, '__num_graphs__.npy')), 1)
            for field in m['graph_fields']:
                self.assertEqual(full.read('0:' + field + '.npy'), pseudo.read('0:' + field + '.npy'))
            self.assertEqual(s2.read_npy(pseudo, '0:structure_id.npy').item(), self.sid + '__full-000')
            # The non-target atom's exact serialized magnetic moment is preserved.
            np.testing.assert_array_equal(s2.read_npy(full, '72:magmom.npy')[1], [0, 0, 0, 0])
        row = next(r for r in m['input_comparison'] if r['field'] == 'structure_id' and r['comparison'] == '0_vs_real_360')
        self.assertFalse(row['bytes_equal'])
        self.assertTrue(all(r['bytes_equal'] for r in m['input_comparison'] if r['comparison'] == '0_vs_pseudo_360'))
        self.assertEqual(self.prepare(), m)

    def test_serialized_difference_reports_numeric_magnitude(self):
        a = np.array([[1, 2]], dtype=np.float32)
        b = np.array([[1, 2.5]], dtype=np.float32)
        row = s2.field_comparison('magmom', npy_bytes(a), npy_bytes(b), 'test')
        self.assertFalse(row['bytes_equal'])
        self.assertEqual(row['different_elements'], 1)
        self.assertEqual(row['max_abs_difference'], .5)
        self.assertEqual(row['frobenius_difference'], .5)

    def test_full_three_repeat_analysis_closure_calibration_and_provenance(self):
        m = self.prepare()
        out = s2.model_root(self.material, self.run)
        rng = np.random.default_rng(3)
        for rep in ('a', 'b', 'c', 'pseudo'):
            records = m['records'] if rep != 'pseudo' else m['records'][:1]
            for i, record in enumerate(records):
                value = np.cos(np.deg2rad(i * 5)) + rng.normal(scale=.001)
                if i == 72:
                    value += .5
                path = out / 'jobs' / rep / 'outputs/date/dft' / record['state_id'] / 'hamiltonian_pred.h5'
                path.parent.mkdir(parents=True)
                with h5py.File(path, 'w') as handle:
                    handle['atom_pairs'] = self.keys
                    handle['entries'] = np.full(12, value, dtype=np.complex128)
                    handle['chunk_shapes'] = np.full((3, 2), 2)
                    handle['chunk_boundaries'] = np.arange(4) * 4
        result = s2.analyze(self.material, self.run)
        self.assertEqual(result['raw_prediction_count'], 220)
        self.assertFalse(result['formal_roughness_metrics_computed'])
        full = result['partitions']['full']
        self.assertGreater(full['closure']['closure_error_a'], 1)
        self.assertLess(full['closure']['pseudo_vs_zero_a'], .02)
        self.assertEqual(full['closure']['old_short_closure_error'], .006)
        self.assertIsNone(result['partitions']['near-target']['closure']['old_short_closure_error'])
        self.assertGreater(full['calibration']['non_dc_noise_power_ab'], 0)
        with (out / 'spectra.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 4 * 37)
        for p in s2.PARTITIONS:
            self.assertTrue((out / 'figures' / (p + '.png')).is_file())
            self.assertTrue((out / 'figures' / (p + '.svg')).is_file())
        self.assertTrue((out / 'prediction_provenance.csv').exists())
        self.assertEqual(s2.analyze(self.material, self.run), result)
        # Successful complete pilot permits only the other two models to submit.
        with patch.object(s2, 'submit_model') as submit:
            s2.advance()
            self.assertEqual(submit.call_count, 2)
            self.assertEqual(submit.call_args_list[0].args, s2.TARGETS[1])

    def test_pilot_gate_missing_outputs_and_duplicate_outputs_fail(self):
        with patch.object(s2, 'submit_model') as submit:
            with self.assertRaises(FileNotFoundError):
                s2.advance()
            submit.assert_not_called()
        m = self.prepare()
        with self.assertRaises(ValueError):
            s2.analyze(self.material, self.run)
        folder = self.root / 'fixture'
        for date in ('one', 'two'):
            p = folder / 'outputs' / date / 'state/hamiltonian_pred.h5'
            p.parent.mkdir(parents=True)
            p.touch()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            s2.output_index(folder, ['state'])

    def test_input_hash_mutation_and_malformed_packed_shapes_rejected(self):
        m = self.prepare()
        graph = Path(m['graph'])
        graph.write_bytes(graph.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            s2.verify_inputs(m)
        path = self.root / 'bad.h5'
        with h5py.File(path, 'w') as handle:
            handle['atom_pairs'] = self.keys
            handle['entries'] = np.zeros(12)
            handle['chunk_shapes'] = np.full((3, 2), 2)
            handle['chunk_boundaries'] = np.array([0, 3, 8, 12])
        geometry = (self.keys[:, 3:].T, np.zeros((3, 1)), self.keys, np.ones((3, 4), dtype=bool))
        with self.assertRaisesRegex(ValueError, 'chunk shapes'):
            s2.load_prediction(path, geometry)


if __name__ == '__main__':
    unittest.main()
