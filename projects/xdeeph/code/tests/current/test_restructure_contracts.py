import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common.paths import checkpoint_binding
from lifecycle.experiment_lifecycle import (
    bind_verified_checkpoint, create_evaluation_experiment, ensure_capacity_experiment,
    load_evaluation, migrate_history, register_checkpoint, run_evaluation_benchmark, write_json,
)
from evaluation import v3_gated_evaluation as gated


class RestructureContracts(unittest.TestCase):
    def test_reconcile_preserves_explicit_identity_with_multiple_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = {key: {'status': 'verified', 'model_path': str(root / key)} for key in ('a', 'b')}
            write_json(root / 'control/bindings/checkpoints.json', {
                'models': models, 'aliases': {'CrI3/run': ['a', 'b']}})
            index = root / 'code/CrI3/runs-v3.csv'
            index.parent.mkdir(parents=True)
            index.write_text('run_id,status,basis_type,basis_num\nrun,done,gaussian,0\n')
            write_json(root / 'control/runs/CrI3/run.json', {
                'material': 'CrI3', 'run_id': 'run',
                'training': {'checkpoint_identity': 'b', 'checkpoint_path': models['b']['model_path']}})
            records = migrate_history(root, 'CrI3')
            self.assertEqual(records[0]['training']['checkpoint_identity'], 'b')
            self.assertEqual(records[0]['training']['checkpoint_path'], models['b']['model_path'])
            ambiguous = {'material': 'CrI3', 'run_id': 'run', 'training': {'checkpoint_path': 'original'}}
            bind_verified_checkpoint(root, ambiguous)
            self.assertEqual(ambiguous['training']['checkpoint_path'], 'original')
            self.assertEqual(ambiguous['training']['checkpoint_binding_issue']['status'], 'ambiguous')
            with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
                checkpoint_binding('CrI3', 'run', root)

    def test_scientific_definition_is_immutable_during_planning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_evaluation_experiment(root, 'evaluation', material='CrI3', name='e', hypothesis='h')
            write_json(root / 'control/runs/CrI3/run.json', {
                'material': 'CrI3', 'run_id': 'run', 'display_name': 'run',
                'training': {'checkpoint_path': '/retained/model'}, 'directional_benchmark': {}})
            register_checkpoint(root, evaluation_id='evaluation', material='CrI3', run_id='run')
            path = root / 'experiments/evaluation/experiment.json'
            before = path.read_bytes()
            self.assertNotIn('checkpoint_path', json.loads(before)['core_checkpoints'][0])
            with patch('lifecycle.experiment_lifecycle.prepare_benchmark_plans', return_value=[]):
                run_evaluation_benchmark(root, 'evaluation')
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(load_evaluation(root, 'evaluation')['status'], 'unavailable')
            self.assertEqual(load_evaluation(root, 'evaluation')['core_checkpoints'][0]['checkpoint_path'], '/retained/model')

    def test_capacity_lookup_preserves_existing_scientific_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'experiments/cri3-capacity-scan-20260929/experiment.json'
            write_json(path, {'hypothesis': 'user hypothesis', 'experiment_id': 'cri3-capacity-scan-20260929'})
            before = path.read_bytes()
            ensure_capacity_experiment(root, 'CrI3')
            self.assertEqual(path.read_bytes(), before)

    def test_new_attempt_symlink_is_allowed_and_historical_output_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'profile/config.toml'
            path.parent.mkdir()
            path.touch()
            attempt = path.parent / 'attempts/resume/outputs'
            attempt.mkdir(parents=True)
            (path.parent / 'outputs').symlink_to(attempt, target_is_directory=True)
            record = {'model_id': 'run'}
            with patch.object(gated, 'config', return_value=path), patch.object(gated, 'model_root', return_value=root), \
                    patch.object(gated, 'outputs_complete', side_effect=[False, True]), \
                    patch.object(gated, 'stage_status') as status, patch.object(gated.subprocess, 'run') as run:
                gated.run_inference(record, 'formal', 'zero')
                run.assert_called_once()
                self.assertEqual(status.call_args.kwargs, {'reused': False})
            (path.parent / 'outputs').unlink()
            historical = root / 'historical'
            historical.mkdir()
            (path.parent / 'outputs').symlink_to(historical, target_is_directory=True)
            with patch.object(gated, 'config', return_value=path), patch.object(gated, 'model_root', return_value=root), \
                    patch.object(gated, 'outputs_complete', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'historical'):
                    gated.run_inference(record, 'formal', 'zero')


if __name__ == '__main__':
    unittest.main()
