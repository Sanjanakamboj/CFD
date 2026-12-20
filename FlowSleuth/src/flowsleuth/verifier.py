"""Deterministic safety and evidence checks for agent diagnoses."""

from __future__ import annotations

from dataclasses import dataclass

from .evidence import Evidence
from .reasoning import abstention_is_required, diagnosis_is_supported
from .taxonomy import ROOT_CAUSES, SUPPORT_SIGNALS


@dataclass(frozen=True)
class Verification:
    accepted: bool
    errors: tuple[str, ...]


def verify(prediction: dict[str, object], evidence: list[Evidence]) -> Verification:
    errors: list[str] = []
    root_code = prediction.get("root_cause")
    if root_code not in ROOT_CAUSES:
        errors.append(f"unknown root cause: {root_code!r}")
        return Verification(False, tuple(errors))

    valid_ids = {item.evidence_id for item in evidence}
    cited_ids = prediction.get("evidence_ids", [])
    is_abstention = root_code == "insufficient_evidence"
    if is_abstention and not abstention_is_required(evidence):
        errors.append("abstention is not supported because one causal hypothesis clears the decision threshold")
    elif not is_abstention and not diagnosis_is_supported(str(root_code), evidence):
        errors.append("diagnosed cause is not the independently verified causal winner")
    if not isinstance(cited_ids, list):
        errors.append("evidence citations must be a list")
    elif is_abstention and cited_ids:
        errors.append("an insufficient-evidence result must not cite causal evidence")
    elif not is_abstention and not cited_ids:
        errors.append("at least one evidence citation is required")
    else:
        invented = sorted(set(cited_ids) - valid_ids)
        if invented:
            errors.append(f"invented or unavailable evidence: {invented}")
        else:
            evidence_by_id = {item.evidence_id: item for item in evidence}
            allowed_signals = set(SUPPORT_SIGNALS[str(root_code)])
            unsupported = [
                evidence_id
                for evidence_id in cited_ids
                if not (set(evidence_by_id[evidence_id].signals) & allowed_signals)
            ]
            if unsupported:
                errors.append(f"evidence does not support the diagnosed cause: {unsupported}")

    allowed_actions = set(ROOT_CAUSES[str(root_code)].recommended_actions)
    actions = prediction.get("recommended_actions", [])
    if not isinstance(actions, list) or not actions:
        errors.append("at least one bounded remediation action is required")
    else:
        unknown_actions = sorted(set(actions) - allowed_actions)
        if unknown_actions:
            errors.append(f"actions outside the approved taxonomy: {unknown_actions}")

    try:
        confidence = float(prediction.get("confidence", -1))
    except (TypeError, ValueError):
        confidence = -1
    if not 0.0 <= confidence <= 1.0:
        errors.append("confidence must be between 0 and 1")
    elif confidence > 0.95:
        errors.append("confidence above 0.95 requires external validation")
    elif is_abstention and confidence != 0.0:
        errors.append("an insufficient-evidence result must have zero diagnostic confidence")
    if prediction.get("human_approval_required") is not True:
        errors.append("human approval checkpoint must remain enabled")
    if not str(prediction.get("summary", "")).strip():
        errors.append("a user-facing summary is required")
    return Verification(not errors, tuple(errors))
