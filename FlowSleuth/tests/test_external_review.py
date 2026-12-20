import csv
from pathlib import Path
import tempfile
import unittest

from flowsleuth.external_review import (
    REVIEW_FIELDS,
    ReviewValidationError,
    evaluate_external_review,
    expand_evidence_ids,
)


ROOT = Path(__file__).resolve().parents[1]


class ExternalReviewTests(unittest.TestCase):
    def test_expands_line_spans_and_rejects_traversal(self):
        self.assertEqual(
            expand_evidence_ids("solver.log:L1-L2;system/controlDict:L3"),
            ["solver.log:L1", "solver.log:L2", "system/controlDict:L3"],
        )
        with self.assertRaisesRegex(ReviewValidationError, "unsafe evidence path"):
            expand_evidence_ids("../secret:L1")

    def test_locked_review_matches_sealed_truth(self):
        review_dir = ROOT / "evaluation" / "external-review" / "reviewer-01"
        result = evaluate_external_review(
            review_dir / "review-form.csv",
            review_dir / "post-review-mapping.json",
            ROOT / "evaluation" / "benchmark",
            ROOT / "evaluation" / "results" / "agent-v2.json",
            reviewer_id="reviewer-01",
        )
        self.assertEqual(result["root_cause_agreement_with_sealed_truth"]["count"], 12)
        self.assertEqual(result["root_cause_agreement_with_flowsleuth"]["count"], 12)
        self.assertEqual(result["sealed_minimum_evidence_coverage"], {"count": 21, "total": 21})
        self.assertEqual(result["citation_address_validity"], {"count": 41, "total": 42})
        self.assertEqual(result["disagreements"], [])
        self.assertEqual(
            result["evidence_address_discrepancies"],
            [
                {
                    "review_id": "review-b4d47f76",
                    "case_id": "case-11-pressure-reference",
                    "invalid_evidence_ids": ["system/fvSolution:L2"],
                }
            ],
        )

    def test_rejects_duplicate_review_ids(self):
        review_dir = ROOT / "evaluation" / "external-review" / "reviewer-01"
        rows = list(csv.DictReader((review_dir / "review-form.csv").open(encoding="utf-8")))
        rows[1]["review_id"] = rows[0]["review_id"]
        with tempfile.TemporaryDirectory() as directory:
            form = Path(directory) / "review.csv"
            with form.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ReviewValidationError, "unknown or duplicate"):
                evaluate_external_review(
                    form,
                    review_dir / "post-review-mapping.json",
                    ROOT / "evaluation" / "benchmark",
                    ROOT / "evaluation" / "results" / "agent-v2.json",
                    reviewer_id="reviewer-01",
                )


if __name__ == "__main__":
    unittest.main()
