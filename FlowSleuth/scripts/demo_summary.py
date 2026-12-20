#!/usr/bin/env python3
"""Print the concise, recomputed proof used in the judge demo."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowsleuth.agent import diagnose as agent_diagnose  # noqa: E402
from flowsleuth.baseline import diagnose as baseline_diagnose  # noqa: E402
from flowsleuth.evaluation import evaluate  # noqa: E402
from flowsleuth.external_review import evaluate_external_review  # noqa: E402


def correct_count(result: dict[str, object]) -> int:
    scores = result["scores"]
    if not isinstance(scores, list):
        raise ValueError("evaluation result does not contain case scores")
    return sum(1 for score in scores if isinstance(score, dict) and score.get("diagnosis") == 50.0)


def main() -> int:
    benchmark = ROOT / "evaluation" / "benchmark"
    baseline = evaluate(benchmark, baseline_diagnose)
    agent = evaluate(benchmark, agent_diagnose)
    cascade = benchmark / "cases" / "case-12-cascade"
    baseline_cascade = baseline_diagnose(cascade)
    agent_cascade = agent_diagnose(cascade)
    baseline_score = float(baseline["mean_score"])
    agent_score = float(agent["mean_score"])
    review_dir = ROOT / "evaluation" / "external-review" / "reviewer-01"
    external_review = evaluate_external_review(
        review_dir / "review-form.csv",
        review_dir / "post-review-mapping.json",
        benchmark,
        ROOT / "evaluation" / "results" / "agent-v2.json",
        reviewer_id="reviewer-01",
    )

    print("FlowSleuth reproducible judge proof")
    print(f"Fixed benchmark:       {agent['case_count']} cases")
    print(f"Keyword baseline:      {baseline_score:.2f}/100 ({correct_count(baseline)}/12 causes)")
    print(f"Verified agent:        {agent_score:.2f}/100 ({correct_count(agent)}/12 causes)")
    print(f"Measured improvement:  +{agent_score - baseline_score:.2f} points")
    truth_agreement = external_review["root_cause_agreement_with_sealed_truth"]
    citations = external_review["citation_address_validity"]
    minimum_evidence = external_review["sealed_minimum_evidence_coverage"]
    print(
        "Locked CFD review:    "
        f"{truth_agreement['count']}/{truth_agreement['total']} causes; "
        f"{citations['count']}/{citations['total']} citation addresses valid; "
        f"{minimum_evidence['count']}/{minimum_evidence['total']} minimum evidence lines covered"
    )
    print("")
    print("Challenging cascade case")
    print(f"Baseline follows symptom: {baseline_cascade['root_cause']}")
    print(f"Agent finds initiator:    {agent_cascade['root_cause']}")
    print(f"Evidence:                 {', '.join(agent_cascade['evidence_ids'])}")
    print(f"Human approval required:  {str(agent_cascade['human_approval_required']).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
