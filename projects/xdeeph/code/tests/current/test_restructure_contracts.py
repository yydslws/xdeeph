import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from common.paths import checkpoint_binding
from lifecycle.experiment_lifecycle import (
    benchmark_script, bind_verified_checkpoint, create_evaluation_experiment, ensure_capacity_experiment,
    load_evaluation, migrate_history, register_checkpoint, run_evaluation_benchmark, write_json,
)
from evaluation import v3_gated_evaluation as gated
from evaluation import evaluate_all as inventory
from training import selected_long_training as selected


class RestructureContracts(unittest.TestCase):
    def test_gpu_recovery_removes_cpu_platform_environment(self):
        import importlib.util
        import os
        import sys
        recovery = Path(__file__).resolve().parents[3] / 'control/restructure'
        with patch.object(sys, 'path', [str(recovery), *sys.path]):
            spec = importlib.util.spec_from_file_location('restructure_finalize', recovery / 'finalize.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        with patch.dict(os.environ, {'JAX_PLATFORMS': 'cpu', 'JAX_PLATFORM_NAME': 'cpu', 'CUDA_VISIBLE_DEVICES': '0'}), \
                patch.object(module.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='123', stderr='')) as run:
            module.gpu_command(['sbatch', '--parsable', 'frozen.sh'])
            environment = run.call_args.kwargs['env']
            self.assertNotIn('JAX_PLATFORMS', environment)
            self.assertNotIn('JAX_PLATFORM_NAME', environment)
            self.assertEqual(environment['CUDA_VISIBLE_DEVICES'], '0')
            self.assertEqual(os.environ['JAX_PLATFORMS'], 'cpu')
        with patch.object(gated, 'plan', return_value={'concurrency': 8}):
            gpu_script = gated.script_text([1], pilot=False)
        for script in (gpu_script,
                       benchmark_script(Path('/share/work'), 'CrI3', 'run', 'qdd10nb24a10g1', 'deeph infer')):
            self.assertIn('unset JAX_PLATFORMS JAX_PLATFORM_NAME', script)

    def test_all_trained_execution_preserves_frozen_plan_and_requires_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            campaign = root / 'experiments/all-trained-evaluation-20261001'
            write_json(campaign / 'plan.json', {'records': [{'model_id': 'm'}]})
            write_json(campaign / 'tasks.json', [{'model_id': 'm'}])
            before = (campaign / 'plan.json').read_bytes()
            record = {'material': 'CrI3', 'model_id': 'm', 'model_path': '/original/model', 'checkpoint_epoch': 7}
            with patch.object(inventory, 'PROJECT', root), patch.object(inventory, 'CAMPAIGN', campaign), \
                    patch.object(inventory, 'report') as report:
                self.assertEqual(inventory.plan(), 1)
                self.assertEqual((campaign / 'plan.json').read_bytes(), before)
                report.assert_called_once()
                with self.assertRaisesRegex(RuntimeError, 'not verified'):
                    inventory.execution_record(record)
                write_json(root / 'control/bindings/checkpoints.json', {'models': {'CrI3/m': {
                    'status': 'verified', 'model_path': '/retained/model', 'checkpoint_epoch': 7, 'checkpoint_sha256': 'hash'}}})
                self.assertEqual(inventory.execution_record(record)['model_path'], '/retained/model')
                self.assertEqual(record['model_path'], '/original/model')
                with self.assertRaisesRegex(RuntimeError, 'paired epoch'):
                    inventory.execution_record({**record, 'checkpoint_epoch': 8})
                self.assertEqual(inventory.machine_root(), root / 'control/evaluations/all-trained-evaluation-20261001')
                self.assertEqual(inventory.summary_root(), root / 'results/summaries/all-trained-evaluation-20261001')

    def test_cancelled_array_recovery_retains_completed_and_excludes_other_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = {'plan_sha256': 'frozen', 'concurrency': 8, 'pilots': [], 'records': [
                {'index': i, 'material': 'CrI3', 'model_id': str(i), 'model_path': '/retained/model',
                 'checkpoint_sha256': 'identity'} for i in range(3)]}
            write_json(root / 'submission.json', {'job_id': '123', 'indices': [0, 1, 2]})
            write_json(root / 'restructure-interruption.json', {
                'plan_sha256': 'frozen', 'cancelled_job_ids': ['123'], 'indices': [0, 1]})
            for index, status in enumerate(('completed', 'interrupted', 'failed')):
                write_json(root / str(index) / 'status.json', {'status': status})
            responses = [SimpleNamespace(stdout='COMPLETED CANCELLED', stderr='', returncode=0),
                         SimpleNamespace(stdout='', stderr='', returncode=0, check_returncode=lambda: None),
                         SimpleNamespace(stdout='555\n', stderr='', returncode=0)]
            with patch.object(gated, 'plan', return_value=frozen), patch.object(gated, 'queue', return_value=[]), \
                    patch.object(gated, 'machine_root', return_value=root), \
                    patch.object(gated, 'model_root', side_effect=lambda row: root / row['model_id']), \
                    patch.object(gated, 'execution_record', side_effect=lambda row: row), \
                    patch.object(gated, 'validate') as validate, \
                    patch('lifecycle.experiment_lifecycle.capacity_storage_preflight', return_value={'submit_allowed': True}), \
                    patch.object(gated.subprocess, 'run', side_effect=responses) as submit:
                gated._submit(False)
                validate.assert_called_once_with([1])
                self.assertEqual(json.loads((root / 'submission.json').read_text())['indices'], [1])
                self.assertEqual(json.loads((root / 'submission-history/123.json').read_text())['indices'], [0, 1, 2])
                with patch.object(gated, 'queue', return_value=[('555_1', gated.JOB_NAME)]):
                    gated._submit(False)
                self.assertEqual(submit.call_count, 3)

    def test_selected_long_generator_preserves_existing_site_and_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / 'runs/CrI3/runs-v3/basis-gaussian-n32-long'
            existing.mkdir(parents=True)
            short = root / 'results/CrI3/evaluations-v3/basis-short-rerun-20260927/runs/basis-gaussian-n32'
            short.mkdir(parents=True)
            (short / 'config.toml').write_text('[data]\ninputs_dir="/historical/data"\noutputs_dir="/historical/output"\n[model.advanced]\nbasis_type="gaussian"\nbasis_num=32\n[process.train]\nmax_epoch=10000\n[process.train.scheduler]\nwcd_warmup_steps=1000\nwcd_decay_steps=44000\n')
            reference = root / 'reference.toml'
            reference.write_text('[process.train]\nmax_epoch=10000\n[process.train.scheduler]\nwcd_warmup_steps=4000\nwcd_decay_steps=202000\n')
            with patch.object(selected, 'PROJECT', root), patch.object(selected, 'SHORT_ROOT', root / 'results'):
                self.assertEqual(selected.target_dir('CrI3', 'basis-gaussian-n32'), existing)
                self.assertEqual(selected.target_dir('CrI3', 'new'), root / 'runs/CrI3/new-long')
                text = selected.config_for('CrI3', 'basis-gaussian-n32', reference, existing)
                self.assertIn('basis_num=32', text)
                self.assertIn('wcd_decay_steps = 202000', text)
                self.assertIn('wcd_warmup_steps = 4000', text)
                script = selected.submit_text('CrI3', 'basis-gaussian-n32', existing)
                for required in ('--partition=gpu', '--nodelist=qdd10nb24a10g1', '--gres=gpu:1', '--mem=48G', 'export TMPDIR='):
                    self.assertIn(required, script)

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
            actual = root / 'raw-profile'
            actual.mkdir()
            path.parent.symlink_to(actual, target_is_directory=True)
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
