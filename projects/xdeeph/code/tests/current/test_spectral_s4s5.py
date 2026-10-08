"""CPU integration tests for S4/S5, including censored results and strict reuse."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import spectral_s4 as s4, spectral_s5 as s5
from evaluation.spectral_prep_validation import synthetic_curves, synthetic_manifest


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.high, cls.raw = synthetic_curves(cls.root / 'high')
        cls.low, _ = synthetic_curves(cls.root / 'low', amplitude=0.)
        cls.zero, _ = synthetic_curves(cls.root / 'zero', noise=0.)
        cls.empty, _ = synthetic_curves(cls.root / 'empty', empty_hopping=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.output = Path(tempfile.mkdtemp(dir=self.root))

    def test_formal_model_inventory_and_parameter_validation(self):
        self.assertEqual(len(s4.model_plan()), 24)
        self.assertEqual(len(set(s4.model_plan())), 24)
        for K, band in ((36, (20, 35)), (True, (20, 35)), (4, (20, 36)), (4, (25, 20))):
            with self.assertRaises(ValueError):
                s4.validate_parameters(K, band)

    def test_hdf5_to_csv_to_s5_with_detection_gate_and_longitudinal_pairing(self):
        paths = []
        for name, curves, kwargs in (
            ('g96', self.high, {}),
            ('g128', self.low, {'basis': 128, 'mae': .0008}),
            ('g96-long', self.high, {'stage': 'long', 'budget': 202000, 'mae': .0007})):
            out = self.output / name
            rows = s4.analyze_manifest(synthetic_manifest(name, **kwargs), curves, out,
                                      K=4, plateau_band=(20, 35), samples=200, validation=True)
            self.assertEqual(len(rows), 36)
            curves_read, summaries = s5.read_results(out / 'results.csv')
            self.assertEqual(len(curves_read), 32)
            self.assertTrue(all(r['detected'] == (name != 'g128') for r in summaries))
            if name == 'g128':
                self.assertTrue(all(r['rho'] is None for r in rows))
            paths.append(out / 'results.csv')
        result = s5.analyze(paths, self.output / 's5', validation=True, samples=200, make_plots=False)
        self.assertEqual(result['models'], 3)
        self.assertEqual(result['longitudinal_comparisons'], 4)
        with (self.output / 's5/models.csv').open() as handle:
            rank = list(csv.DictReader(handle))
        self.assertTrue(all(r['rho_rank'] == '' and r['pareto_status'] == 'not_ranked' for r in rank if r['model_id'] == 'g128'))
        self.assertTrue(all(s4.file_sha256(p) == h for p, h in self.raw))
        with self.assertRaises(ValueError):
            s5.analyze(paths, self.output / 'formal', validation=False, make_plots=False)

    def test_missing_curves_never_form_partial_aggregate(self):
        with self.assertRaises(ValueError):
            s4.analyze_manifest(synthetic_manifest(), self.high[:-1], self.output,
                                K=4, plateau_band=(20, 35))
        self.assertFalse((self.output / 'results.csv').exists())
        curve = copy.deepcopy(self.high[0])
        curve['records'] = curve['records'][:-1]
        with self.assertRaises(ValueError):
            s4.read_curve(curve, synthetic_manifest(), K=4, plateau_band=(20, 35))

    def test_zero_noise_and_empty_partition_remain_unavailable(self):
        for name, curves in (('zero', self.zero), ('empty', self.empty)):
            out = self.output / name
            rows = s4.analyze_manifest(synthetic_manifest(), curves, out, K=4, plateau_band=(20, 35), samples=100, validation=True)
            s5.read_results(out / 'results.csv')
            summaries = [r for r in rows if r['row_type'] == 'aggregate']
            if name == 'zero':
                self.assertTrue(all(r['status'] == 'unavailable' and r['rho'] is None for r in summaries))
            else:
                row = next(r for r in summaries if r['partition'] == 'hopping')
                self.assertEqual(row['reason'], 'empty_partition')
                self.assertIsNone(row['rho'])

    def test_reuse_accepts_identical_physics_but_rejects_checkpoint_input_and_settings(self):
        curve = copy.deepcopy(self.high[0])
        manifest = synthetic_manifest('same')
        source = Path(curve['graph']).parent
        old = {**curve, 'material': 'CrI3', 'model_id': 'same', 'checkpoint': manifest['checkpoint']}
        path = source / 'manifest.json'
        s4.save_json(path, old)
        desired = {'system': {'float_type': 'fp32', 'random_seed': 42, 'device': 'gpu*1'},
                   'model': {'load_model_epoch': 1, 'diffusion_iterations': 2},
                   'process': {'infer': {'target_symmetrize': True}}, 'data': {'dataloader': {'batch_size': 1}}}
        text = '[system]\nfloat_type="fp32"\nrandom_seed=42\ndevice="gpu*1"\n[model]\nload_model_epoch=1\ndiffusion_iterations=2\n[process.infer]\ntarget_symmetrize=true\n[data.dataloader]\nbatch_size=1\n'
        curve['jobs'] = {}
        for rep in ('a', 'b'):
            job = source / 'jobs' / rep
            (job / 'config.toml').write_text(text)
            (job / 'submit.sh').write_text(f"export XLA_FLAGS='{s4.FLAGS}'\n")
            curve['jobs'][rep] = {'config': str(job / 'config.toml')}
        reused = s4.validate_reuse(manifest, curve, path)
        self.assertEqual(reused['graph'], curve['graph'])
        altered = copy.deepcopy(old)
        altered['checkpoint']['checkpoint_sha256'] = 'wrong'
        s4.save_json(path, altered)
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            s4.validate_reuse(manifest, curve, path)
        s4.save_json(path, old)
        altered_curve = copy.deepcopy(curve)
        altered_curve['circle'] = 2
        with self.assertRaisesRegex(ValueError, 'path'):
            s4.validate_reuse(manifest, altered_curve, path)
        changed = source / 'jobs/b/config.toml'
        changed.write_text(text.replace('diffusion_iterations=2', 'diffusion_iterations=4'))
        with self.assertRaisesRegex(ValueError, 'settings'):
            s4.validate_reuse(manifest, curve, path)
        changed.write_text(text)
        with patch.object(s4, 'expected_payloads', return_value=({'magmom.npy': b'wrong'}, [])):
            with self.assertRaisesRegex(ValueError, 'field set|physical input'):
                s4.validate_reuse(manifest, curve, path)

    def test_s5_rejects_forged_public_rho(self):
        out = self.output / 'low'
        s4.analyze_manifest(synthetic_manifest(), self.low, out, K=4, plateau_band=(20, 35), samples=100, validation=True)
        path = out / 'results.csv'
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        rows[0]['rho'] = '0'
        s4.csv_write(path, rows, s4.FIELDS)
        with self.assertRaisesRegex(ValueError, 'detection gate'):
            s5.read_results(path)


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch_root = patch.object(s4, 'ROOT', self.root)
        self.patch_root.start()
        self.addCleanup(self.patch_root.stop)
        self.binding = {'model_path': str(self.root / 'model'), 'checkpoint_epoch': 1,
                        'checkpoint_sha256': 'fixture', 'split_sha256': 'split'}
        graph = self.root / 'input.npz'
        graph.write_bytes(b'fixture')
        curves = []
        for sid in ('a', 'b', 'c', 'd'):
            for circle in (1, 2):
                curve = {'structure_id': sid, 'circle': circle, 'path_id': f'circle{circle}',
                         'graph': str(graph), 'jobs': {}}
                for rep in ('a', 'b'):
                    job = s4.prep_root() / 'CrI3/model' / sid / f'circle{circle}/jobs/{rep}'
                    job.mkdir(parents=True)
                    config, script = job / 'config.toml', job / 'job.sh'
                    config.write_text('[model]\n')
                    script.write_text('#!/bin/bash\n')
                    curve['jobs'][rep] = {'directory': str(job), 'config': str(config), 'script': str(script),
                                          'config_sha256': s4.file_sha256(config), 'script_sha256': s4.file_sha256(script)}
                curves.append(curve)
        self.manifest = {'checkpoint': self.binding, 'runtime_model': self.binding['model_path'], 'curves': curves}
        s4.save_json(s4.prep_root() / 'CrI3/model/manifest.json', self.manifest)

    def test_batch_requires_successful_pilot_without_any_scheduler_call(self):
        with patch.object(s4.subprocess, 'run') as scheduler:
            with self.assertRaisesRegex(ValueError, 'pilot'):
                s4.submit_model('CrI3', 'model', K=4, plateau_band=(20, 35))
            scheduler.assert_not_called()

    def test_independent_serial_jobs_receipts_and_idempotent_resume(self):
        def resolve(manifest, curve):
            return {**curve, 'reuse': None, 'jobs': {rep: curve['jobs'][rep]['directory'] for rep in ('a', 'b')}}, []
        with patch.object(s4, 'bound_checkpoint', return_value=self.binding), \
             patch.object(s4, 'compatible_model', return_value=Path(self.binding['model_path'])), \
             patch.object(s4, 'verify_checkpoint'), patch.object(s4, 'resolve_curve', side_effect=resolve), \
             patch.object(s4.subprocess, 'run', side_effect=[SimpleNamespace(stdout=f'{100+i}\n') for i in range(17)]) as scheduler:
            receipt = s4.submit_model('CrI3', 'model', K=4, plateau_band=(20, 35), pilot=True, after='90')
            self.assertEqual(len(receipt['jobs']), 16)
            self.assertEqual(scheduler.call_count, 17)
            self.assertIn('--dependency=afterok:90', scheduler.call_args_list[0].args[0])
            self.assertIn('--dependency=afterok:100', scheduler.call_args_list[1].args[0])
            self.assertIn('--dependency=afterany:' + ':'.join(str(i) for i in range(100, 116)), scheduler.call_args_list[-1].args[0])
            s4.submit_model('CrI3', 'model', K=4, plateau_band=(20, 35), pilot=True)
            self.assertEqual(scheduler.call_count, 17)
            with self.assertRaisesRegex(ValueError, 'parameters'):
                s4.submit_model('CrI3', 'model', K=5, plateau_band=(20, 35), pilot=True)
            self.assertEqual(scheduler.call_count, 17)


if __name__ == '__main__':
    unittest.main()
