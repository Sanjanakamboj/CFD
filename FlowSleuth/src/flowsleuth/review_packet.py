"""Build a label-blind packet for independent CFD review."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

from .evidence import extract_evidence
from .taxonomy import ROOT_CAUSES


PACKET_SALT = "flowsleuth-independent-review-v1"


def _review_id(case_id: str) -> str:
    token = sha256(f"{PACKET_SALT}:{case_id}".encode("utf-8")).hexdigest()[:8]
    return f"review-{token}"


def build_review_packet(benchmark: Path, output: Path, participant_key: Path) -> dict[str, object]:
    if output.exists():
        raise ValueError(f"review packet output already exists: {output}")
    output_resolved = output.resolve()
    key_resolved = participant_key.resolve()
    if key_resolved == output_resolved or output_resolved in key_resolved.parents:
        raise ValueError("participant key must be stored outside the reviewer packet")

    source_cases = sorted((benchmark / "cases").glob("*/case.json"))
    if len(source_cases) < 10:
        raise ValueError("independent review packet requires at least 10 cases")

    output.mkdir(parents=True)
    cases_output = output / "cases"
    cases_output.mkdir()
    mappings: list[dict[str, str]] = []

    for metadata_path in source_cases:
        source = metadata_path.parent
        extract_evidence(source)  # Apply the same containment and size checks before copying.
        case_id = json.loads(metadata_path.read_text(encoding="utf-8"))["case_id"]
        review_id = _review_id(str(case_id))
        destination = cases_output / review_id
        destination.mkdir()
        for source_path in sorted(source.rglob("*")):
            if source_path.is_symlink():
                raise ValueError(f"source case contains a symlink: {source_path}")
            if not source_path.is_file() or source_path.name == "case.json":
                continue
            relative = source_path.relative_to(source)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target)
        (destination / "case.json").write_text(
            json.dumps({"case_id": review_id, "title": "Blind CFD diagnostic review case"}) + "\n",
            encoding="utf-8",
        )
        mappings.append({"review_id": review_id, "source_case_id": str(case_id)})

    mappings.sort(key=lambda item: item["review_id"])
    codes = [code for code in ROOT_CAUSES if code != "insufficient_evidence"]
    instructions = "\n".join(
        [
            "# Independent FlowSleuth CFD review",
            "",
            "Please review these cases without running FlowSleuth and without access to the participant key.",
            "For every case, identify the initiating cause rather than the loudest downstream symptom.",
            "Cite exact relative file-and-line IDs such as `solver.log:L3`. Record `insufficient_evidence`",
            "when the bundle does not support a safe conclusion. Do not modify the case files.",
            "",
            "## Public diagnostic codes",
            "",
            *[f"- `{code}` - {ROOT_CAUSES[code].title}" for code in codes],
            "- `insufficient_evidence` - The bundle does not support a safe root-cause diagnosis",
            "",
            "Complete `review-form.csv`, sign the declaration, and return both files to the participant.",
            "Do not consult the benchmark repository, result JSON, trajectories, or participant key.",
            "",
        ]
    )
    (output / "README.md").write_text(instructions, encoding="utf-8")

    with (output / "review-form.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "review_id",
                "root_cause",
                "evidence_ids_semicolon_separated",
                "confidence_0_to_1",
                "case_is_sufficient_yes_no",
                "notes",
            ]
        )
        for mapping in mappings:
            writer.writerow([mapping["review_id"], "", "", "", "", ""])

    declaration = "\n".join(
        [
            "# Reviewer declaration",
            "",
            "Reviewer name or identifier:",
            "",
            "Relevant CFD experience:",
            "",
            "Review date and timezone:",
            "",
            "I reviewed the supplied neutralized case packet without running FlowSleuth and without",
            "consulting its labels, result files, trajectories, or participant-only mapping.",
            "",
            "Signature or typed confirmation:",
            "",
        ]
    )
    (output / "reviewer-declaration.md").write_text(declaration, encoding="utf-8")

    key_payload = {
        "packet_version": 1,
        "benchmark_case_count": len(mappings),
        "mapping": mappings,
    }
    participant_key.parent.mkdir(parents=True, exist_ok=True)
    participant_key.write_text(json.dumps(key_payload, indent=2) + "\n", encoding="utf-8")
    return {"case_count": len(mappings), "output": str(output), "participant_key": str(participant_key)}
