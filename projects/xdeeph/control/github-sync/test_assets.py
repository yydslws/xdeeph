import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('asset_map', BASE / 'assets.py')
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


class AssetMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=BASE / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)

    def file(self, name, data=b'payload'):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_metadata_only_sizes_registry_and_unknown_symlink(self):
        weight = self.file('checkpoints/CrI3/run/model/params/epoch_1.pytree', b'weights')
        self.file('checkpoints/CrI3/run/model/states/epoch_1.pytree', b'states')
        self.file('runs/CrI3/run/outputs/model.bin', b'run-data')
        self.file('results/CrI3/se-taylor-v1/run/pred.h5', b'results')
        self.file('control/bindings/checkpoints.json', json.dumps({'models': {
            'CrI3/run': {'material': 'CrI3', 'run_id': 'run', 'model_path': str(weight.parents[1]),
                         'canonical_target': str(weight.parents[2]), 'status': 'verified'},
            'CrI3/missing': {'material': 'CrI3', 'run_id': 'missing', 'status': 'unavailable',
                            'model_path': str(self.project / 'missing/model'), 'reason': 'original missing'}
        }}).encode())
        dataset = self.project / 'datasets/CrI3-graph'
        dataset.parent.mkdir()
        dataset.symlink_to(self.project / 'external-graph', target_is_directory=True)
        original = Path.read_bytes
        def reject_payload(path):
            if path.suffix in assets.PAYLOAD_SUFFIXES:
                raise AssertionError('Payload content must never be read')
            return original(path)
        with patch.object(Path, 'read_bytes', reject_payload):
            inventory = assets.asset_inventory(self.project)
        rows = {r['relative_path']: r for r in inventory['assets']}
        self.assertEqual(rows['checkpoints/CrI3/run/model']['size_bytes'], 13)
        self.assertEqual(rows['runs/CrI3/run']['size_bytes'], 8)
        self.assertEqual(rows['results/CrI3/se-taylor-v1/run']['size_bytes'], 7)
        self.assertEqual(rows['datasets/CrI3-graph']['kind'], 'symlink')
        self.assertEqual(rows['datasets/CrI3-graph']['material'], 'CrI3')
        self.assertIsNone(rows['datasets/CrI3-graph']['size_bytes'])
        self.assertEqual(rows['missing/model']['registry_status'], 'unavailable')
        self.assertEqual(inventory, assets.asset_inventory(self.project))

    def test_private_cache_temp_and_mirrors_not_enumerated(self):
        for name in ('auth/token.log', 'tmp/payload.bin', 'cache/data.h5',
                     'control/github-sync/repository/private.bin', '.ssh/key.pem',
                     'environments/site-packages/internal.npz'):
            self.file(name)
        self.file('runs/CrI3/run/params/weights.bin', b'retained')
        self.file('runs/CrI3/run/auth/token.log', b'private')
        result = assets.asset_inventory(self.project)
        self.assertEqual([r['relative_path'] for r in result['assets']], ['runs/CrI3/run'])
        self.assertEqual(result['assets'][0]['size_bytes'], 8)


if __name__ == '__main__':
    unittest.main()
