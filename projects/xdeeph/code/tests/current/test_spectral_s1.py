"""S1 packed-output adapter test; synthetic inputs, never a model inference."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import h5py
import numpy as np

from evaluation import spectral_s1 as s1
from evaluation.directional_benchmark_inputs import npy_bytes


class RePredictionAnalysisTests(unittest.TestCase):
    def test_packed_predictions_keep_closure_separate_and_N_blank(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(s1, 'ROOT', Path(temporary)):
            material, run = 'CrI3', s1.MODELS[1]
            root = s1.material_root(material)
            keys = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
            geometry = {'edge_key': keys, 'edge_index': keys[:, 3:].T,
                        'edge_attr': np.array([[0.], [1.], [1.]]),
                        'shape_mask': np.ones((3, 4), dtype=bool)}
            structures = []
            for si in range(4):
                sid = str(si)
                graph = root / 'reprediction/inputs' / sid / 'graph/test.npz'
                graph.parent.mkdir(parents=True)
                with zipfile.ZipFile(graph, 'w') as archive:
                    for field, array in geometry.items():
                        archive.writestr('0:' + field + '.npy', npy_bytes(array))
                records = []
                for i in range(73):
                    state = f'{sid}__full-{i}'
                    records.append({'state_id': state, 'angle_deg': i * 5.0})
                    output = root / 'reprediction/jobs' / run / sid / 'outputs/date/dft' / state / 'hamiltonian_pred.h5'
                    output.parent.mkdir(parents=True)
                    # Three 2x2 blocks, identical edge layout across every state.
                    signal = np.cos(np.deg2rad(i * 5)) if i < 72 else 10.0
                    entries = np.full(12, signal, dtype=np.complex128)
                    with h5py.File(output, 'w') as handle:
                        handle['atom_pairs'] = keys
                        handle['entries'] = entries
                        handle['chunk_boundaries'] = np.arange(4) * 4
                        handle['chunk_shapes'] = np.full((3, 2), 2)
                structures.append({'structure_id': sid, 'target_index': 0, 'graph_path': str(graph), 'records': records})
            s1.save_json(root / 'reprediction/manifest.json', {
                'structures': structures, 'models': [{'run_id': run, 'label': 'G128',
                                                     'historical_model_id': None,
                                                     'historical_checkpoint_comparable': False}]})
            s1.analyze(material, run)
            out = root / 'models' / run
            result = json.loads((out / 'analysis.json').read_text())
            self.assertEqual(result['states'], 292)
            self.assertEqual(result['curves'], 16)
            full = np.array(result['pointwise_median_P']['full'])
            self.assertAlmostEqual(full[1], 4.0)
            self.assertLess(full[2:].sum(), 1e-24)
            self.assertAlmostEqual(result['closure_comparison'][0]['closure_error'], 9 * np.sqrt(8))
            with (out / 'power_spectra.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4 * 4 * 37)
            self.assertTrue(all(row['N'] == '' for row in rows))
            self.assertTrue((out / 'power_spectra.png').is_file())
            self.assertTrue((out / 'power_spectra.svg').is_file())
            # Idempotency must preserve already recorded predictions/analysis.
            stamp = (out / 'analysis.json').stat().st_mtime_ns
            s1.analyze(material, run)
            self.assertEqual((out / 'analysis.json').stat().st_mtime_ns, stamp)


if __name__ == '__main__':
    unittest.main()
