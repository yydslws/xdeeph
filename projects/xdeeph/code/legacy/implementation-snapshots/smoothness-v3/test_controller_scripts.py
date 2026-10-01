import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONTROLLERS = tuple(sorted(ROOT.glob("after_*.sh")))
PYTHON = 'python="/share/lws/environments/deeph/bin/python"'
TARGETS = ("score.py", "basis.py", "basis_se.py")


class ControllerScriptTests(unittest.TestCase):
    def test_scoring_and_basis_programs_use_the_deeph_interpreter(self) -> None:
        for controller in CONTROLLERS:
            lines = controller.read_text(encoding="utf-8").splitlines()
            active = [line for line in lines if not line.lstrip().startswith("#")]
            target_lines = [line for line in active if any(target in line for target in TARGETS)]
            if not target_lines:
                continue
            self.assertIn(PYTHON, active, controller.name)
            self.assertNotIn("$root/software/env/DeepH-pack-v3/bin/python", "\n".join(active), controller.name)
            for line in target_lines:
                self.assertIn('"$python"', line, f"{controller.name}: {line}")


if __name__ == "__main__":
    unittest.main()
