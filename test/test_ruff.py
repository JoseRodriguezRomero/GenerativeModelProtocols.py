import subprocess
import sys
import unittest
from pathlib import Path


class TestRuff(unittest.TestCase):
    def test_wrapper_linting(self):
        repository_root = Path(__file__).resolve().parent.parent
        package = repository_root / "src" / "generative_model_protocols"

        result = subprocess.run(
            [sys.executable, "-m", "ruff", "check", str(package)],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=False,
        )

        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
