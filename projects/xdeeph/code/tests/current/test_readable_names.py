import importlib
import tempfile
import unittest
from pathlib import Path

from run_management.experiment_manager import experiment_path, write_json


class ReadableNameTests(unittest.TestCase):
    def test_old_job_modules_forward_to_current_implementations(self):
        pairs = {
            'training.submit_capacity_scan': 'training.submit_basis_size_training',
            'training.submit_capacity_scan_long': 'training.submit_basis_size_long_training',
            'evaluation.capacity_metrics': 'evaluation.basis_size_metrics',
            'evaluation.capacity_infer_runtime': 'evaluation.basis_size_infer',
            'evaluation.submit_capacity_smoothness': 'evaluation.submit_basis_size_smoothness',
            'evaluation.submit_capacity_benchmark_scores': 'evaluation.submit_basis_size_benchmark',
            'evaluation.prepare_capacity_evaluation': 'evaluation.prepare_basis_size_evaluation',
            'analysis.sync_capacity_benchmark': 'analysis.build_basis_size_summary',
            'analysis.analyze_capacity_pareto': 'analysis.analyze_accuracy_smoothness_tradeoff',
            'lifecycle.experiment_lifecycle': 'run_management.experiment_manager',
        }
        for old, new in pairs.items():
            with self.subTest(module=old):
                self.assertIs(importlib.import_module(old), importlib.import_module(new))
        old_manager = importlib.import_module('lifecycle.experiment_lifecycle')
        self.assertIs(old_manager.capacity_storage_preflight, old_manager.check_storage)
        self.assertIs(old_manager.load_capacity_candidates, old_manager.load_basis_size_candidates)

    def test_historical_experiment_id_resolves_without_changing_scientific_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / 'control/mappings/experiment-id-aliases.json', {
                'capacity-scan-20260929': 'basis-size-comparison-20260929',
                'cri3-capacity-scan-20260929': 'basis-size-comparison-20260929',
            })
            path = root / 'experiments/basis-size-comparison-20260929/experiment.json'
            write_json(path, {'experiment_id': 'capacity-scan-20260929'})
            before = path.read_bytes()
            self.assertEqual(experiment_path(root, 'capacity-scan-20260929'), path)
            self.assertEqual(experiment_path(root, 'cri3-capacity-scan-20260929'), path)
            self.assertEqual(path.read_bytes(), before)
