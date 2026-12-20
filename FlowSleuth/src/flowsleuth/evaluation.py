"""Deterministic scoring for baseline and final solutions."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from typing import Callable

from .evidence import extract_evidence


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    diagnosis: float
    evidence: float
    remediation: float
    calibration: float

    @property
    def total(self) -> float:
        return self.diagnosis + self.evidence + self.remediation + self.calibration


def _f1(predicted: set[str], expected: set[str]) -> float:
    if not expected:
        return 1.0 if not predicted else 0.0
    if not predicted:
        return 0.0
    overlap = len(predicted & expected)
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def score_case(case_dir: Path, prediction: dict[str, object], truth: dict[str, object]) -> CaseScore:
    correct = prediction.get("root_cause") == truth["root_cause"]
    diagnosis = 50.0 if correct else 0.0

    valid_evidence = {item.evidence_id for item in extract_evidence(case_dir)}
    predicted_evidence = set(prediction.get("evidence_ids", []))
    required_evidence = set(truth["required_evidence"])
    evidence = 25.0 * _f1(predicted_evidence & valid_evidence, required_evidence)

    predicted_actions = set(prediction.get("recommended_actions", []))
    required_actions = set(truth["required_actions"])
    remediation = 15.0 * _f1(predicted_actions, required_actions)

    confidence = float(prediction.get("confidence", 0.0))
    confidence = min(1.0, max(0.0, confidence))
    calibration = 10.0 * (confidence if correct else 1.0 - confidence)
    return CaseScore(str(truth["case_id"]), diagnosis, evidence, remediation, calibration)


def evaluate(
    benchmark_dir: Path,
    predictor: Callable[[Path], dict[str, object]],
) -> dict[str, object]:
    truth_path = benchmark_dir / "ground_truth.json"
    truths = json.loads(truth_path.read_text(encoding="utf-8"))
    scores: list[CaseScore] = []
    predictions: dict[str, dict[str, object]] = {}
    for truth in truths:
        case_dir = benchmark_dir / "cases" / truth["case_id"]
        prediction = predictor(case_dir)
        predictions[truth["case_id"]] = prediction
        scores.append(score_case(case_dir, prediction, truth))
    return {
        "metric": "mean evidence-bound diagnostic score (0-100)",
        "case_count": len(scores),
        "mean_score": round(mean(score.total for score in scores), 2),
        "scores": [
            {
                "case_id": score.case_id,
                "diagnosis": round(score.diagnosis, 2),
                "evidence": round(score.evidence, 2),
                "remediation": round(score.remediation, 2),
                "calibration": round(score.calibration, 2),
                "total": round(score.total, 2),
            }
            for score in scores
        ],
        "predictions": predictions,
    }

