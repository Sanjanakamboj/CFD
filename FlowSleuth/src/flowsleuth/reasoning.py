"""Shared causal-ranking policy used independently by the agent and verifier."""

from __future__ import annotations

from dataclasses import dataclass, field

from .evidence import Evidence


@dataclass(frozen=True)
class HypothesisRule:
    positive: dict[str, float]
    symptom_if: dict[str, tuple[str, ...]] = field(default_factory=dict)


RULES: dict[str, HypothesisRule] = {
    "courant_instability": HypothesisRule(
        {"high_courant": 4.0, "floating_point": 0.5},
        {"high_courant": ("reverse_flow", "negative_state", "unbounded_scheme", "overshoot")},
    ),
    "mesh_non_orthogonality": HypothesisRule(
        {"non_orthogonal": 5.0, "mesh_failure": 4.0, "solver_stalled": 0.5}
    ),
    "boundary_condition_inconsistency": HypothesisRule(
        {"reverse_flow": 5.0, "mass_error": 2.5, "high_courant": 0.5}
    ),
    "turbulence_wall_treatment_mismatch": HypothesisRule(
        {"wall_function": 3.0, "high_y_plus": 5.0}
    ),
    "linear_solver_stagnation": HypothesisRule(
        {"strict_tolerance": 5.0, "solver_stalled": 3.0, "residual_oscillation": 0.25}
    ),
    "under_relaxation_instability": HypothesisRule(
        {"relaxation_high": 4.0, "residual_oscillation": 3.0}
    ),
    "invalid_thermophysical_state": HypothesisRule(
        {"negative_state": 7.0, "floating_point": 0.5, "high_courant": 0.25}
    ),
    "steady_transient_mismatch": HypothesisRule(
        {"steady_solver": 3.5, "transient_signal": 4.0, "residual_oscillation": 0.5}
    ),
    "initialization_inconsistency": HypothesisRule({"dimension_error": 7.0}),
    "mass_imbalance": HypothesisRule({"mass_error": 5.0, "reverse_flow": 0.5}),
    "reference_pressure_missing": HypothesisRule({"pressure_singular": 7.0}),
    "numerical_scheme_overshoot": HypothesisRule(
        {"unbounded_scheme": 5.0, "overshoot": 5.0, "high_courant": 0.25, "floating_point": 0.25}
    ),
}


MIN_DIAGNOSTIC_SCORE = 2.0
MIN_DIAGNOSTIC_MARGIN = 1.0


def rank_hypotheses(evidence: list[Evidence]) -> list[tuple[str, float, list[str]]]:
    inventory = {signal for item in evidence for signal in item.signals}
    ranked: list[tuple[str, float, list[str]]] = []
    for code, rule in RULES.items():
        score = 0.0
        notes: list[str] = []
        for signal, weight in rule.positive.items():
            if signal not in inventory:
                continue
            blockers = rule.symptom_if.get(signal, ())
            active_blockers = [blocker for blocker in blockers if blocker in inventory]
            if active_blockers:
                score -= weight
                notes.append(f"{signal} treated as symptom because {','.join(active_blockers)} is present")
            else:
                score += weight
                notes.append(f"{signal} supports hypothesis (+{weight:g})")
        ranked.append((code, score, notes))
    return sorted(ranked, key=lambda item: (-item[1], item[0]))


def diagnosis_is_supported(code: str, evidence: list[Evidence]) -> bool:
    ranking = rank_hypotheses(evidence)
    top_score = ranking[0][1]
    margin = top_score - ranking[1][1]
    return (
        code == ranking[0][0]
        and top_score >= MIN_DIAGNOSTIC_SCORE
        and margin >= MIN_DIAGNOSTIC_MARGIN
    )


def abstention_is_required(evidence: list[Evidence]) -> bool:
    ranking = rank_hypotheses(evidence)
    return (
        ranking[0][1] < MIN_DIAGNOSTIC_SCORE
        or ranking[0][1] - ranking[1][1] < MIN_DIAGNOSTIC_MARGIN
    )
