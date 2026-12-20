"""Render a verified diagnosis into a user-signable engineering report."""

from __future__ import annotations

from pathlib import Path

from .evidence import extract_evidence


def render_markdown(case_dir: Path, prediction: dict[str, object]) -> str:
    evidence_by_id = {item.evidence_id: item for item in extract_evidence(case_dir)}
    evidence_lines = []
    for evidence_id in prediction["evidence_ids"]:
        item = evidence_by_id[str(evidence_id)]
        evidence_lines.append(f"- `{item.evidence_id}` - {item.text}")
    if not evidence_lines:
        evidence_lines.append("- No causal evidence met the diagnostic threshold.")
    actions = [f"{index}. `{action}`" for index, action in enumerate(prediction["recommended_actions"], 1)]
    alternatives = prediction.get("alternatives_considered", [])
    alternative_text = ", ".join(f"`{value}`" for value in alternatives) or "None with material support"
    return "\n".join(
        [
            "# FlowSleuth diagnostic report",
            "",
            f"## Finding: {prediction['title']}",
            "",
            str(prediction["summary"]),
            "",
            f"**Confidence:** {float(prediction['confidence']):.0%}",
            "",
            "## Evidence",
            "",
            *evidence_lines,
            "",
            "## Recommended bounded actions",
            "",
            *actions,
            "",
            f"**Alternatives considered:** {alternative_text}",
            "",
            "## Human checkpoint",
            "",
            "No files were changed and no solver was rerun. A qualified CFD engineer must review the evidence and approve any remediation before it is applied.",
            "",
        ]
    )
