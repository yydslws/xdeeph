
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import evaluation.capacity_infer_runtime as runtime


class CapacityInferRuntimeTests(unittest.TestCase):
    def test_preserves_native_exit_and_reports_actual_cache_state(self):
        jax = SimpleNamespace(
            __version__="0.11.0",
            config=SimpleNamespace(
                jax_enable_compilation_cache=False,
                jax_compilation_cache_dir="/share/private/cache",
            ),
        )
        stderr = io.StringIO()

        def native_cli(path, *, run_name):
            self.assertEqual(path, runtime.DEEPh)
            self.assertEqual(run_name, "__main__")
            self.assertEqual(sys.argv, [runtime.DEEPh, "infer", "/share/config.toml"])
            raise SystemExit(7)

        with (
            patch.object(
                sys, "argv", ["capacity_infer_runtime.py", "/share/config.toml"]
            ),
            patch.dict(sys.modules, {"jax": jax}),
            patch.object(runtime.runpy, "run_path", side_effect=native_cli),
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit) as exit_status:
                runtime.main()
        self.assertEqual(exit_status.exception.code, 7)
        self.assertIn("cache_enabled=False", stderr.getvalue())
        self.assertIn("cache_dir=/share/private/cache", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
