from pathlib import Path
import tempfile
import unittest

from flowsleuth.agent import diagnose
from flowsleuth.evaluation import evaluate
from flowsleuth.verifier import verify
from flowsleuth.evidence import extract_evidence


BENCHMARK = Path("evaluation/benchmark")


class AgentTests(unittest.TestCase):
    def test_agent_finds_initiating_cause_in_cascade_case(self):
        case_dir = BENCHMARK / "cases" / "case-12-cascade"
        with tempfile.TemporaryDirectory() as directory:
            trajectory = Path(directory) / "trajectory.jsonl"
            result = diagnose(case_dir, trajectory_path=trajectory)
            self.assertEqual(result["root_cause"], "numerical_scheme_overshoot")
            self.assertIn("system/fvSchemes:L3", result["evidence_ids"])
            self.assertIn("solver.log:L5", result["evidence_ids"])
            self.assertGreaterEqual(trajectory.read_text(encoding="utf-8").count("\n"), 5)

    def test_verifier_rejects_invented_evidence(self):
        case_dir = BENCHMARK / "cases" / "case-01-courant"
        evidence = extract_evidence(case_dir)
        prediction = diagnose(case_dir)
        prediction["evidence_ids"] = ["solver.log:L999"]
        result = verify(prediction, evidence)
        self.assertFalse(result.accepted)
        self.assertIn("invented", result.errors[0])

    def test_verifier_rejects_real_but_irrelevant_evidence(self):
        case_dir = BENCHMARK / "cases" / "case-12-cascade"
        evidence = extract_evidence(case_dir)
        prediction = diagnose(case_dir)
        prediction["evidence_ids"] = ["solver.log:L2"]
        result = verify(prediction, evidence)
        self.assertFalse(result.accepted)
        self.assertIn("does not support", result.errors[0])

    def test_verifier_caps_unsupported_certainty(self):
        case_dir = BENCHMARK / "cases" / "case-01-courant"
        evidence = extract_evidence(case_dir)
        prediction = diagnose(case_dir)
        prediction["confidence"] = 1.0
        result = verify(prediction, evidence)
        self.assertFalse(result.accepted)
        self.assertTrue(any("external validation" in error for error in result.errors))

    def test_agent_materially_beats_fixed_baseline(self):
        result = evaluate(BENCHMARK, diagnose)
        self.assertGreaterEqual(result["mean_score"], 90.0)

    def test_agent_abstains_when_case_has_no_supported_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            case_dir = Path(directory)
            (case_dir / "case.json").write_text('{"case_id":"unknown"}', encoding="utf-8")
            (case_dir / "solver.log").write_text("Time = 1\nExecution completed\n", encoding="utf-8")
            result = diagnose(case_dir)
            self.assertEqual(result["root_cause"], "insufficient_evidence")
            self.assertEqual(result["confidence"], 0.0)
            self.assertEqual(result["evidence_ids"], [])
            self.assertTrue(result["human_approval_required"])

    def test_verifier_rejects_causal_claim_without_evidence(self):
        case_dir = BENCHMARK / "cases" / "case-01-courant"
        evidence = extract_evidence(case_dir)
        prediction = diagnose(case_dir)
        prediction["evidence_ids"] = []
        result = verify(prediction, evidence)
        self.assertFalse(result.accepted)
        self.assertTrue(any("at least one evidence" in error for error in result.errors))

    def test_agent_abstains_when_only_signal_is_causally_ambiguous(self):
        with tempfile.TemporaryDirectory() as directory:
            case_dir = Path(directory)
            (case_dir / "case.json").write_text('{"case_id":"ambiguous"}', encoding="utf-8")
            (case_dir / "solver.log").write_text("Floating point exception\n", encoding="utf-8")
            result = diagnose(case_dir)
            self.assertEqual(result["root_cause"], "insufficient_evidence")
            self.assertIn("courant_instability", result["alternatives_considered"])

    def test_verifier_rejects_unnecessary_abstention(self):
        case_dir = BENCHMARK / "cases" / "case-01-courant"
        evidence = extract_evidence(case_dir)
        prediction = {
            "root_cause": "insufficient_evidence",
            "confidence": 0.0,
            "evidence_ids": [],
            "recommended_actions": ["collect_full_solver_log"],
            "summary": "Abstain.",
            "human_approval_required": True,
        }
        result = verify(prediction, evidence)
        self.assertFalse(result.accepted)
        self.assertTrue(any("abstention is not supported" in error for error in result.errors))

    def test_verifier_rejects_nonwinning_supported_cause(self):
        case_dir = BENCHMARK / "cases" / "case-12-cascade"
        evidence = extract_evidence(case_dir)
        prediction = {
            "root_cause": "courant_instability",
            "confidence": 0.5,
            "evidence_ids": ["solver.log:L2"],
            "recommended_actions": ["reduce_time_step"],
            "summary": "Incorrectly follows a downstream symptom.",
            "human_approval_required": True,
        }
        result = verify(prediction, evidence)
        self.assertFalse(result.accepted)
        self.assertTrue(any("causal winner" in error for error in result.errors))

    def test_case_bundle_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case_dir = root / "case"
            case_dir.mkdir()
            (case_dir / "case.json").write_text('{"case_id":"unsafe"}', encoding="utf-8")
            target = root / "outside.log"
            target.write_text("Courant Number mean: 1 max: 99", encoding="utf-8")
            (case_dir / "solver.log").symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symlinks are not allowed"):
                diagnose(case_dir)

    def test_case_directory_itself_cannot_be_a_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_case = root / "real-case"
            real_case.mkdir()
            (real_case / "case.json").write_text('{"case_id":"unsafe-root"}', encoding="utf-8")
            linked_case = root / "linked-case"
            linked_case.symlink_to(real_case, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "case directory must be a real directory"):
                diagnose(linked_case)


if __name__ == "__main__":
    unittest.main()
