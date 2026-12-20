from pathlib import Path
import unittest

from flowsleuth.baseline import diagnose
from flowsleuth.evaluation import evaluate


BENCHMARK = Path("evaluation/benchmark")


class BaselineTests(unittest.TestCase):
    def test_baseline_returns_bounded_structured_diagnosis(self):
        prediction = diagnose(BENCHMARK / "cases" / "case-01-courant")
        self.assertEqual(prediction["root_cause"], "courant_instability")
        self.assertGreaterEqual(prediction["confidence"], 0.0)
        self.assertLessEqual(prediction["confidence"], 1.0)
        self.assertTrue(prediction["evidence_ids"])
        self.assertIs(prediction["human_approval_required"], True)

    def test_evaluation_has_fixed_case_count_and_bounded_score(self):
        result = evaluate(BENCHMARK, diagnose)
        self.assertEqual(result["case_count"], 12)
        self.assertGreaterEqual(result["mean_score"], 0.0)
        self.assertLessEqual(result["mean_score"], 100.0)


if __name__ == "__main__":
    unittest.main()
