"""Reasonable deterministic baseline for comparison with the agent workflow."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .evidence import Evidence, extract_evidence
from .taxonomy import ROOT_CAUSES


SIGNAL_TO_CAUSE = {
    "high_courant": "courant_instability",
    "non_orthogonal": "mesh_non_orthogonality",
    "mesh_failure": "mesh_non_orthogonality",
    "mass_error": "mass_imbalance",
    "reverse_flow": "boundary_condition_inconsistency",
    "wall_function": "turbulence_wall_treatment_mismatch",
    "high_y_plus": "turbulence_wall_treatment_mismatch",
    "solver_stalled": "linear_solver_stagnation",
    "residual_oscillation": "under_relaxation_instability",
    "negative_state": "invalid_thermophysical_state",
    "steady_solver": "steady_transient_mismatch",
    "transient_signal": "steady_transient_mismatch",
    "dimension_error": "initialization_inconsistency",
    "pressure_singular": "reference_pressure_missing",
    "unbounded_scheme": "numerical_scheme_overshoot",
    "overshoot": "numerical_scheme_overshoot",
    "relaxation_high": "under_relaxation_instability",
}


def diagnose(case_dir: Path) -> dict[str, object]:
    evidence = extract_evidence(case_dir)
    votes: Counter[str] = Counter()
    cited: dict[str, list[Evidence]] = {}
    for item in evidence:
        for signal in item.signals:
            cause = SIGNAL_TO_CAUSE.get(signal)
            if cause:
                votes[cause] += 1
                cited.setdefault(cause, []).append(item)

    if not votes:
        cause = "linear_solver_stagnation"
        confidence = 0.2
        supporting: list[Evidence] = []
    else:
        cause, count = votes.most_common(1)[0]
        confidence = min(0.85, 0.35 + 0.1 * count)
        supporting = cited[cause][:2]

    root = ROOT_CAUSES[cause]
    return {
        "root_cause": cause,
        "title": root.title,
        "confidence": confidence,
        "evidence_ids": [item.evidence_id for item in supporting],
        "recommended_actions": list(root.recommended_actions[:2]),
        "summary": f"Baseline keyword triage selected {root.title.lower()}.",
        "human_approval_required": True,
    }

