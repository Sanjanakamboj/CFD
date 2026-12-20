"""Causal diagnostic agent with explicit tools and replayable state transitions."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable

from .evidence import MAX_FILE_BYTES, Evidence, extract_evidence
from .reasoning import MIN_DIAGNOSTIC_MARGIN, MIN_DIAGNOSTIC_SCORE, rank_hypotheses
from .taxonomy import ROOT_CAUSES, SUPPORT_SIGNALS
from .verifier import Verification, verify


@dataclass
class Trajectory:
    case_id: str
    events: list[dict[str, object]] = field(default_factory=list)

    def record(self, stage: str, payload: dict[str, object]) -> None:
        self.events.append({"sequence": len(self.events) + 1, "stage": stage, **payload})

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(event, sort_keys=True) for event in self.events) + "\n",
            encoding="utf-8",
        )


def _supporting_evidence(code: str, evidence: list[Evidence]) -> list[Evidence]:
    preferred = SUPPORT_SIGNALS[code]
    selected: list[Evidence] = []
    for signal in preferred:
        matches = [item for item in evidence if signal in item.signals and item not in selected]
        if signal in {"relaxation_high", "residual_oscillation", "solver_stalled"}:
            matches = list(reversed(matches))
        limit = 2 if signal in {"dimension_error", "pressure_singular"} else 1
        selected.extend(matches[:limit])
    return selected[:3]


def _confidence(ranking: list[tuple[str, float, list[str]]]) -> float:
    top = ranking[0][1]
    runner_up = ranking[1][1]
    margin = max(0.0, top - runner_up)
    return round(min(0.95, max(0.35, 0.58 + 0.045 * margin)), 2)


def _candidate(code: str, ranking: list[tuple[str, float, list[str]]], evidence: list[Evidence]) -> dict[str, object]:
    root = ROOT_CAUSES[code]
    supporting = _supporting_evidence(code, evidence)
    alternatives = [item[0] for item in ranking[1:3] if item[1] > 0]
    return {
        "root_cause": code,
        "title": root.title,
        "confidence": _confidence(ranking),
        "evidence_ids": [item.evidence_id for item in supporting],
        "recommended_actions": list(root.recommended_actions[:2]),
        "alternatives_considered": alternatives,
        "summary": (
            "The available evidence most strongly supports this as the initiating cause. "
            "The workflow separately down-ranked downstream symptoms."
        ),
        "human_approval_required": True,
    }


def _abstention(ranking: list[tuple[str, float, list[str]]]) -> dict[str, object]:
    alternatives = [item[0] for item in ranking[:3] if item[1] > 0]
    root = ROOT_CAUSES["insufficient_evidence"]
    return {
        "root_cause": root.code,
        "title": root.title,
        "confidence": 0.0,
        "evidence_ids": [],
        "recommended_actions": list(root.recommended_actions),
        "alternatives_considered": alternatives,
        "summary": (
            "FlowSleuth abstained because the supported hypotheses were too weak or too close "
            "to distinguish safely. Collect more solver and configuration evidence before acting."
        ),
        "human_approval_required": True,
    }


def diagnose(
    case_dir: Path,
    *,
    trajectory_path: Path | None = None,
    verifier: Callable[[dict[str, object], list[Evidence]], Verification] = verify,
) -> dict[str, object]:
    if not case_dir.is_dir() or case_dir.is_symlink():
        raise ValueError("case directory must be a real directory, not a symlink")
    metadata_path = case_dir / "case.json"
    if not metadata_path.is_file() or metadata_path.is_symlink():
        raise ValueError("case metadata must be a real file, not a symlink")
    if metadata_path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("case metadata exceeds the input safety limit")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    case_id = metadata.get("case_id")
    if not isinstance(case_id, str) or not case_id or len(case_id) > 200:
        raise ValueError("case metadata must contain a bounded string case_id")
    trajectory = Trajectory(case_id)

    evidence = extract_evidence(case_dir)
    trajectory.record(
        "tool:evidence_extraction",
        {"evidence_count": len(evidence), "evidence": [item.to_dict() for item in evidence]},
    )

    ranking = rank_hypotheses(evidence)
    trajectory.record(
        "agent:hypothesis_ranking",
        {
            "ranking": [
                {"root_cause": code, "score": score, "reasoning": notes}
                for code, score, notes in ranking
                if score != 0
            ]
        },
    )

    top_score = ranking[0][1]
    margin = top_score - ranking[1][1]
    if top_score < MIN_DIAGNOSTIC_SCORE or margin < MIN_DIAGNOSTIC_MARGIN:
        prediction = _abstention(ranking)
    else:
        prediction = _candidate(ranking[0][0], ranking, evidence)
    trajectory.record("agent:candidate", {"prediction": prediction})
    result = verifier(prediction, evidence)
    trajectory.record("tool:verification", {"accepted": result.accepted, "errors": list(result.errors)})

    if not result.accepted and prediction["root_cause"] != "insufficient_evidence":
        trajectory.record("agent:feedback_retry", {"feedback": list(result.errors)})
        prediction = _candidate(ranking[1][0], ranking[1:] + ranking[:1], evidence)
        result = verifier(prediction, evidence)
        trajectory.record(
            "tool:verification_retry", {"accepted": result.accepted, "errors": list(result.errors)}
        )
    if not result.accepted:
        raise ValueError(f"diagnosis failed verification: {result.errors}")

    trajectory.record("agent:final", {"prediction": prediction})
    if trajectory_path:
        trajectory.write(trajectory_path)
    return prediction
