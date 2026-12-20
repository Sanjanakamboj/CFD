from pathlib import Path
import subprocess
import sys
import unittest


class DemoSummaryTests(unittest.TestCase):
    def test_demo_summary_recomputes_published_result(self):
        result = subprocess.run(
            [sys.executable, "scripts/demo_summary.py"],
            cwd=Path.cwd(),
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("63.42/100 (8/12 causes)", result.stdout)
        self.assertIn("98.48/100 (12/12 causes)", result.stdout)
        self.assertIn("+35.06 points", result.stdout)
        self.assertIn("12/12 causes; 41/42 citation addresses valid", result.stdout)
        self.assertIn("numerical_scheme_overshoot", result.stdout)
        self.assertNotIn("Traceback", result.stderr)
