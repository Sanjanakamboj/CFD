from pathlib import Path
import tempfile
import unittest

from flowsleuth.web import (
    _case_path,
    _diagnosis_response,
    _materialize_uploaded_case,
    _read_metrics,
)


BENCHMARK = Path("evaluation/benchmark")


class WebTests(unittest.TestCase):
    def test_case_path_rejects_traversal(self):
        with self.assertRaisesRegex(ValueError, "invalid case id"):
            _case_path(BENCHMARK, "../ground_truth.json")

    def test_metrics_match_published_results(self):
        metrics = _read_metrics(Path("evaluation/results"))
        self.assertEqual(metrics, {"baseline": 63.42, "agent": 98.48})

    def test_uploaded_case_is_diagnosed_from_a_temporary_copy(self):
        files = [
            {"path": "system/fvSchemes", "content": "div(phi,U) Gauss linear;\n"},
            {"path": "solver.log", "content": "boundedness check failed: velocity overshoot\n"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            case_dir = _materialize_uploaded_case(Path(directory), files)
            response = _diagnosis_response(case_dir, "upload")
            self.assertEqual(response["prediction"]["root_cause"], "numerical_scheme_overshoot")
            self.assertEqual(response["input_source"], "upload")
            self.assertEqual(len(response["evidence"]), 2)

    def test_uploaded_case_can_abstain_safely(self):
        files = [{"path": "solver.log", "content": "Time = 1\nExecution completed\n"}]
        with tempfile.TemporaryDirectory() as directory:
            case_dir = _materialize_uploaded_case(Path(directory), files)
            response = _diagnosis_response(case_dir, "upload")
            self.assertEqual(response["prediction"]["root_cause"], "insufficient_evidence")
            self.assertEqual(response["evidence"], [])

    def test_uploaded_case_rejects_path_traversal(self):
        files = [{"path": "../outside.log", "content": "Courant Number max: 99\n"}]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unsafe uploaded"):
                _materialize_uploaded_case(Path(directory), files)

    def test_uploaded_case_ignores_untrusted_case_metadata(self):
        files = [
            {"path": "case.json", "content": '{"case_id":"attacker-controlled"}'},
            {"path": "solver.log", "content": "Courant Number mean: 1 max: 12\n"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            case_dir = _materialize_uploaded_case(Path(directory), files)
            metadata = (case_dir / "case.json").read_text(encoding="utf-8")
            self.assertIn("uploaded-case", metadata)
            self.assertNotIn("attacker-controlled", metadata)


if __name__ == "__main__":
    unittest.main()
