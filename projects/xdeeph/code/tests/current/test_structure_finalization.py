import ast
from pathlib import Path
import unittest


CODE = Path(__file__).resolve().parents[2]
PROJECT = CODE.parent


class StructureFinalizationTests(unittest.TestCase):
    def test_current_code_has_no_dependency_on_deleted_trees(self):
        self.assertFalse(list(CODE.glob('*.py')))
        for name in ('control', 'smoothness-v3', 'se-pilot', 'legacy/implementation-snapshots'):
            self.assertFalse((CODE / name).exists(), name)
        for name in ('training', 'evaluation', 'run_management', 'analysis', 'common'):
            for path in (CODE / name).rglob('*.py'):
                text = path.read_text()
                self.assertNotIn('implementation-snapshots', text, str(path))
                self.assertNotIn('code/control/', text, str(path))
                ast.parse(text)

    def test_legacy_is_documentation_and_experiment_wrapper_forwards(self):
        self.assertEqual([p.name for p in (CODE / 'legacy').iterdir()], ['README.md'])
        self.assertFalse(list((CODE / 'compat').rglob('*.py')))
        historical = PROJECT / 'experiments/all-trained-evaluation-20261001/evaluate_all.py'
        tree = ast.parse(historical.read_text())
        self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in ast.walk(tree)))
        self.assertIn('evaluation.evaluate_all', historical.read_text())


if __name__ == '__main__':
    unittest.main()
