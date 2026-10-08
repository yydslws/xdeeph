"""S3a CPU geometry, lossless serialization, candidate and submission-gate tests."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import h5py
from evaluation.directional_benchmark_inputs import npy_bytes, read_npy, to_cartesian, rotate_in_plane, tangent_basis
from evaluation.spectral.inputs import great_circle_moments, write_great_circle
from evaluation import spectral_s3 as s3
from evaluation.spectral_candidates import crossing_candidate, validate_rows


class GeometryTests(unittest.TestCase):
    def test_magnitude_axes_endpoints_and_historical_first_circle(self):
        for direction in ((45.123, 30.2), (90, 0), (0, 180), (179.99, -169)):
            original = np.array([[1, 2.345, *direction], [1, 1.2, 33, 77], [0, 0, 12, -4]], dtype=np.float32)
            circles = [great_circle_moments(original, 0, circle=c) for c in (1, 2)]
            self.assertAlmostEqual(np.dot(circles[0][1]['rotation_axis'], circles[1][1]['rotation_axis']), 0, places=12)
            base = to_cartesian(original)[0]
            _, tangent, _ = tangent_basis(base)
            for moments, geometry in circles:
                self.assertEqual(len(moments), 73)
                self.assertEqual(moments[0].tobytes(), original.tobytes())
                self.assertEqual(moments[72].tobytes(), original.tobytes())
                for moment in moments:
                    self.assertEqual(moment[:, :2].tobytes(), original[:, :2].tobytes())
                    self.assertEqual(moment[1:].tobytes(), original[1:].tobytes())
                    self.assertAlmostEqual(np.linalg.norm(to_cartesian(moment)[0]), float(original[0, 1]), places=12)
                    self.assertAlmostEqual(np.dot(to_cartesian(moment)[0], geometry['rotation_axis']), 0, delta=1e-6)
            for i, moment in enumerate(circles[0][0][:-1]):
                np.testing.assert_allclose(to_cartesian(moment)[0], rotate_in_plane(base, tangent, i * 5), atol=8e-7, rtol=0)

    def test_lossless_unknown_fields_original_zero_and_closure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, out = root / 'source.npz', root / 'out.npz'
            values = {'structure_id': np.asarray('structure__zero-a'),
                      'magmom': np.array([[1, 2, 48, 27]], dtype=np.float32),
                      'x': np.array([1]), 'edge_index': np.array([[0], [0]]),
                      'unknown_extra': np.array([1+2j, 3-4j]), 'shape_mask': np.ones((1, 4), bool)}
            with zipfile.ZipFile(source, 'w') as archive:
                archive.writestr('__num_graphs__.npy', npy_bytes(np.asarray(1)))
                archive.writestr('__info__:all_structure_id.npy', npy_bytes(np.asarray(['structure__zero-a'])))
                archive.writestr('__info__:custom.npy', npy_bytes(np.array([42])))
                for name, value in values.items():
                    archive.writestr(f'4:{name}.npy', npy_bytes(value))
            result = write_great_circle(source, out, 4, 0, circle=2)
            self.assertTrue(result['zero_all_fields_byte_identical'])
            with zipfile.ZipFile(source) as a, zipfile.ZipFile(out) as b:
                for name in values:
                    self.assertEqual(a.read(f'4:{name}.npy'), b.read(f'0:{name}.npy'))
                    if name != 'structure_id':
                        self.assertEqual(b.read(f'0:{name}.npy'), b.read(f'72:{name}.npy'))
                self.assertEqual(a.read('__info__:custom.npy'), b.read('__info__:custom.npy'))
                self.assertEqual(int(read_npy(b, '__num_graphs__.npy')), 73)
                self.assertEqual(read_npy(b, '__info__:all_structure_id.npy').tolist(), [r['state_id'] for r in result['records']])
            with self.assertRaises(FileExistsError):
                write_great_circle(source, out, 4, 0, circle=2)

    def test_invalid_moments(self):
        a = np.array([[1, 2, 0, 0.]], dtype=float)
        for index, circle in ((-1, 1), (1, 2), (0, 0), (0, True)):
            with self.assertRaises(ValueError):
                great_circle_moments(a, index, circle=circle)
        a[0, 1] = 0
        with self.assertRaises(ValueError):
            great_circle_moments(a, 0, circle=2)
        a[0, 1] = np.nan
        with self.assertRaises(ValueError):
            great_circle_moments(a, 0, circle=2)


class CandidateTests(unittest.TestCase):
    def test_first_crossing_medians_and_zeros(self):
        P = np.full((4, 37), 20.)
        N = np.ones_like(P)
        P[:, 7:] = 9
        P[:, 0] = 0
        result, mp, mn = crossing_candidate(P, N)
        self.assertEqual(result['K_candidate'], 7)
        self.assertFalse(result['frozen'])
        self.assertEqual(crossing_candidate(P, N*0)[0]['reason'], 'noise_not_estimated')
        self.assertEqual(crossing_candidate(P*0, N*0)[0]['reason'], 'noise_not_estimated')
        P[:, 1:] = 10
        self.assertEqual(crossing_candidate(P, N)[0]['reason'], 'no_crossing')
        P[:, 36] = 9
        self.assertEqual(crossing_candidate(P, N)[0]['reason'], 'nyquist_crossing_leaves_no_high_order_tail')
        self.assertIsNone(crossing_candidate(P, N)[0]['K_candidate'])
        P[0, 2] = np.nan
        with self.assertRaises(ValueError):
            crossing_candidate(P, N)

    def test_pilot_increment_counts_and_complete_coverage(self):
        curves = s3.curve_plan()
        self.assertEqual(len(curves), 20)
        self.assertEqual(sum(not c['reuse_s2'] for c in curves), 17)
        self.assertEqual({(c['material'], c['model_id'], c['structure_id']) for c in curves if c['reuse_s2']},
                         {(m, r, sid) for m, r, sid in s3.S2_TARGETS})
        rows = [{**c, 'partition': p, 'abs_k': k, 'P': 1, 'N': .1}
                for c in curves for p in s3.PARTITIONS for k in range(37)]
        validate_rows(rows)
        for malformed in (rows[:-1], rows+[rows[0]], [{**rows[0], 'N': float('inf')}] + rows[1:]):
            with self.assertRaises(ValueError):
                validate_rows(malformed)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, value in (('ROOT', self.root), ('CONTROL', self.root / 'control')):
            p = patch.object(s3, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_missing_pilot_cannot_submit_gpu_jobs(self):
        with patch.object(s3, 'submit_script') as submit:
            with self.assertRaises(FileNotFoundError):
                s3.submit()
            submit.assert_not_called()

    def fixture(self):
        for i, (mat, run, sid) in enumerate(s3.S2_TARGETS):
            out = s3.s2_root(mat, run)
            s3.save_json(out / 'submission.json', {'jobs': {r: {'job_id': str(i*10+j)} for j, r in enumerate(('a', 'b', 'c', 'pseudo'))}, 'analysis_job_id': str(100+i)})
        mat, run, _ = s3.S2_TARGETS[0]
        out = s3.s2_root(mat, run)
        s3.save_json(out / 'analysis.json', {'status': 'done', 'raw_prediction_count': 220,
            'full_replicates': 3, 'pseudo_inference': True, 'partitions': {p: {} for p in s3.PARTITIONS}})
        s3.save_json(out / 'manifest.json', {'records': [{'state_id': 'id'}], 'pseudo_state_id': 'pseudo'})
        s3.write_csv(out / 'spectra.csv', [{'partition': p, 'abs_k': k, 'P_ab': 1, 'N_ab': 1, 'N_ac': 1, 'N_bc': 1} for p in s3.PARTITIONS for k in range(37)])
        for p in s3.PARTITIONS:
            for suffix in ('.png', '.svg'):
                path = out / 'figures' / (p + suffix)
                path.parent.mkdir(exist_ok=True)
                path.touch()
        return out

    def test_continuation_must_finish_remaining_receipts_required(self):
        out = self.fixture()
        with patch.object(s3, 'job_succeeded', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'continuation'):
                s3.gate_s2()
        with patch.object(s3, 'job_succeeded', return_value=True), patch.object(s3, 'output_index'):
            self.assertEqual(s3.gate_s2(), ['100', '101', '102'])
            mat, run, _ = s3.S2_TARGETS[1]
            (s3.s2_root(mat, run) / 'submission.json').unlink()
            with self.assertRaises(FileNotFoundError):
                s3.gate_s2()

    def test_controller_requests_no_gpu_and_afterok_pilot(self):
        self.fixture()
        with patch.object(s3, 'submit_script', return_value='200') as submit:
            result = s3.arm()
            script, dependency = submit.call_args.args
            self.assertNotIn('--gres=gpu', script.read_text())
            self.assertEqual(dependency, 'afterok:100')
            self.assertFalse(result['gpu_requested'])
            s3.arm()
            self.assertEqual(submit.call_count, 1)

    def test_scheduler_gate_without_accounting_database(self):
        live = SimpleNamespace(returncode=0, stdout='JobId=100 JobState=COMPLETED ExitCode=0:0', stderr='')
        with patch.object(s3.subprocess, 'run', return_value=live) as run:
            self.assertTrue(s3.job_succeeded('100'))
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][0], 'scontrol')
        live.stdout = 'JobId=100 JobState=RUNNING ExitCode=0:0'
        with patch.object(s3.subprocess, 'run', return_value=live):
            self.assertFalse(s3.job_succeeded('100'))

    def test_new_curve_analysis_retains_raw_and_uses_absolute_orders(self):
        c = {'material': 'CrI3', 'model_id': 'model-long', 'structure_id': 'sid',
             'circle': 2, 'reuse_s2': False}
        out = s3.curve_root(c)
        graph = self.root / 'graph.npz'
        keys = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
        with zipfile.ZipFile(graph, 'w') as z:
            for name, value in {'edge_index': keys[:, 3:].T, 'edge_key': keys,
                'edge_attr': np.array([[0.], [1.], [1.]]), 'shape_mask': np.ones((3, 4), bool)}.items():
                z.writestr(f'0:{name}.npy', npy_bytes(value))
        records = [{'state_id': f'state{i}', 'angle_deg': i*5} for i in range(73)]
        s3.save_json(out / 'manifest.json', {'graph': str(graph), 'graph_sha256': s3.file_sha256(graph),
                     'target_index': 0, 'records': records, 'angles_deg': list(range(0, 361, 5))})
        raw = []
        for rep, noise in (('a', .001), ('b', -.001)):
            for i, record in enumerate(records):
                value = np.cos(np.deg2rad(record['angle_deg'])) + noise*np.sin(8*np.deg2rad(record['angle_deg']))
                path = out / 'jobs' / rep / 'outputs/date/dft' / record['state_id'] / 'hamiltonian_pred.h5'
                path.parent.mkdir(parents=True)
                with h5py.File(path, 'w') as handle:
                    handle['atom_pairs'] = keys
                    handle['entries'] = np.full(12, value, dtype=np.complex128)
                    handle['chunk_shapes'] = np.full((3, 2), 2)
                    handle['chunk_boundaries'] = np.arange(4)*4
                raw.append((path, s3.file_sha256(path)))
        with patch.object(s3, 'plot_noise') as plot:
            rows, closures = s3.analyze_new(c)
            self.assertEqual(plot.call_count, 4)
        self.assertEqual(len(rows), 148)
        full = {r['abs_k']: r for r in rows if r['partition'] == 'full'}
        self.assertAlmostEqual(full[1]['P'], 4., places=12)
        self.assertAlmostEqual(full[8]['N'], 8e-6, places=12)
        self.assertLess(sum(r['P'] for k, r in full.items() if k not in (1, 8)), 1e-20)
        self.assertTrue(all(s3.file_sha256(p)==hash_ for p, hash_ in raw))
        self.assertLess(closures[0]['closure_error_a'], 1e-12)
        self.assertIsNone(json.loads((out/'analysis.json').read_text())['K'])

    def test_each_repeat_independent_and_after_all_s2_jobs(self):
        c = {'material': 'CrI3', 'model_id': 'model-long', 'structure_id': 'sid',
             'circle': 2, 'reuse_s2': False}
        graph = self.root / 'graph.npz'
        graph.write_bytes(b'fixture')
        model = self.root / 'model'
        binding = {'model_path': str(model), 'checkpoint_epoch': 10, 'checkpoint_sha256': 'fixture'}
        out = s3.curve_root(c)
        s3.save_json(out / 'manifest.json', {'graph': str(graph), 'graph_sha256': s3.file_sha256(graph),
                     'checkpoint': {**binding, 'runtime_model_path': str(model)}})
        for rep in ('a', 'b'):
            directory = out / 'jobs' / rep
            directory.mkdir(parents=True)
            (directory / 'submit.sh').write_text('#!/bin/bash\n')
            (directory / 'config.toml').write_text('')
        with patch.object(s3, 'gate_s2', return_value=['100', '101', '102']), \
             patch.object(s3, 'curve_plan', return_value=[c]), \
             patch.object(s3, 'checkpoint_binding', return_value=binding), \
             patch.object(s3, 'compatible_model', return_value=model), \
             patch.object(s3.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='', stderr='')), \
             patch.object(s3, 'submit_script', side_effect=['200', '201', '202']) as submit:
            receipt = s3.submit()
            self.assertEqual(len(receipt['jobs']), 2)
            self.assertEqual(submit.call_args_list[0].args[1], 'afterok:100:101:102')
            self.assertEqual(submit.call_args_list[1].args[1], 'afterok:100:101:102:200')
            self.assertEqual(submit.call_args_list[2].args[1], 'afterany:100:101:102:200:201')
            self.assertNotEqual(submit.call_args_list[0].args[0], submit.call_args_list[1].args[0])
        with patch.object(s3, 'gate_s2', return_value=['100', '101', '102']), \
             patch.object(s3, 'curve_plan', return_value=[c]), \
             patch.object(s3, 'checkpoint_binding', return_value=binding), \
             patch.object(s3, 'compatible_model', return_value=model), \
             patch.object(s3, 'submit_script') as submit:
            s3.submit()
            submit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
