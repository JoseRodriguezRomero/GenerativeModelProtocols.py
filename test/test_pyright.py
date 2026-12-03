import subprocess
import sys
import unittest
from pathlib import Path


class TestPyright(unittest.TestCase):
    def test_wrapper_static_analysis(self):
        repository_root = Path(__file__).resolve().parent.parent
        package = repository_root / "src" / "generative_model_protocols"

        result = subprocess.run(
            [sys.executable, "-m", "pyright", str(package)],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=False,
        )

        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
