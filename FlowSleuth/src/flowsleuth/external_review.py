"""Validate and summarize a locked, label-blind external review."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import mean

from .taxonomy import known_codes


REVIEW_FIELDS = (
    "review_id",
    "root_cause",
    "evidence_ids_semicolon_separated",
    "confidence_0_to_1",
    "case_is_sufficient_yes_no",
    "notes",
)
EVIDENCE_SPAN = re.compile(r"(?P<file>.+):L(?P<start>[1-9]\d*)(?:-L(?P<end>[1-9]\d*))?")


class ReviewValidationError(ValueError):
    """Raised when a returned review cannot be audited safely."""


def expand_evidence_ids(value: str) -> list[str]:
    """Expand semicolon-separated evidence spans into stable line IDs."""
    expanded: list[str] = []
    for raw_item in value.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        match = EVIDENCE_SPAN.fullmatch(item)
        if match is None:
            raise ReviewValidationError(f"invalid evidence ID or span: {item}")
        relative = PurePosixPath(match.group("file"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ReviewValidationError(f"unsafe evidence path: {relative}")
        start = int(match.group("start"))
        end = int(match.group("end") or start)
        if end < start or end - start > 1000:
            raise ReviewValidationError(f"invalid evidence span: {item}")
        expanded.extend(f"{relative.as_posix()}:L{line}" for line in range(start, end + 1))
    return list(dict.fromkeys(expanded))


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _evidence_address_exists(case_dir: Path, evidence_id: str) -> bool:
    match = EVIDENCE_SPAN.fullmatch(evidence_id)
    if match is None or match.group("end") is not None:
        raise ReviewValidationError(f"expected one expanded evidence line: {evidence_id}")
    relative = PurePosixPath(match.group("file"))
    path = case_dir.joinpath(*relative.parts)
    if path.is_symlink() or not path.is_file():
        return False
    try:
        line_count = len(path.read_text(encoding="utf-8").splitlines())
    except UnicodeDecodeError:
        return False
    line = int(match.group("start"))
    return line <= line_count


def evaluate_external_review(
    review_form: Path,
    mapping_path: Path,
    benchmark_dir: Path,
    agent_result_path: Path,
    *,
    reviewer_id: str,
    source_hashes: dict[str, str] | None = None,
) -> dict[str, object]:
    """Validate a completed form and compare it with sealed truth and agent output."""
    mapping_payload = _read_json(mapping_path)
    if not isinstance(mapping_payload, dict):
        raise ReviewValidationError("review mapping must be a JSON object")
    raw_mapping = mapping_payload.get("mapping")
    if not isinstance(raw_mapping, list):
        raise ReviewValidationError("review mapping must contain a mapping list")
    mapping: dict[str, str] = {}
    for item in raw_mapping:
        if not isinstance(item, dict):
            raise ReviewValidationError("each mapping entry must be an object")
        review_id = str(item.get("review_id", ""))
        source_case_id = str(item.get("source_case_id", ""))
        if not review_id or not source_case_id or review_id in mapping:
            raise ReviewValidationError("review mapping contains an invalid or duplicate ID")
        mapping[review_id] = source_case_id

    truths_payload = _read_json(benchmark_dir / "ground_truth.json")
    if not isinstance(truths_payload, list):
        raise ReviewValidationError("ground truth must be a list")
    truths = {str(item["case_id"]): item for item in truths_payload}
    if len(mapping) != len(truths) or set(mapping.values()) != set(truths):
        raise ReviewValidationError("review mapping does not cover the sealed benchmark exactly")

    agent_payload = _read_json(agent_result_path)
    if not isinstance(agent_payload, dict) or not isinstance(agent_payload.get("predictions"), dict):
        raise ReviewValidationError("agent result must contain predictions")
    agent_predictions = agent_payload["predictions"]

    with review_form.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ReviewValidationError("review form headers do not match the locked packet")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ReviewValidationError("review form contains a malformed row")
    if len(rows) != len(mapping):
        raise ReviewValidationError("review form row count does not match the packet")

    seen: set[str] = set()
    cases: list[dict[str, object]] = []
    allowed_codes = known_codes()
    for row in rows:
        review_id = row["review_id"].strip()
        if review_id not in mapping or review_id in seen:
            raise ReviewValidationError(f"unknown or duplicate review ID: {review_id}")
        seen.add(review_id)
        case_id = mapping[review_id]
        truth = truths[case_id]
        reviewer_root_cause = row["root_cause"].strip()
        if reviewer_root_cause not in allowed_codes:
            raise ReviewValidationError(f"unknown root-cause code for {review_id}")
        try:
            confidence = float(row["confidence_0_to_1"])
        except ValueError as error:
            raise ReviewValidationError(f"invalid confidence for {review_id}") from error
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ReviewValidationError(f"confidence is outside 0 to 1 for {review_id}")
        sufficient = row["case_is_sufficient_yes_no"].strip().lower()
        if sufficient not in {"yes", "no"}:
            raise ReviewValidationError(f"invalid sufficiency response for {review_id}")
        if sufficient == "no" and reviewer_root_cause != "insufficient_evidence":
            raise ReviewValidationError(f"insufficient case has a forced diagnosis for {review_id}")

        reviewer_evidence = expand_evidence_ids(row["evidence_ids_semicolon_separated"])
        case_dir = benchmark_dir / "cases" / case_id
        valid_evidence = [
            evidence_id
            for evidence_id in reviewer_evidence
            if _evidence_address_exists(case_dir, evidence_id)
        ]
        valid_evidence_set = set(valid_evidence)
        invalid_evidence = [
            evidence_id
            for evidence_id in reviewer_evidence
            if evidence_id not in valid_evidence_set
        ]
        required = set(str(item) for item in truth["required_evidence"])
        reviewed = valid_evidence_set
        agent_root_cause = str(agent_predictions[case_id]["root_cause"])
        cases.append(
            {
                "review_id": review_id,
                "case_id": case_id,
                "reviewer_root_cause": reviewer_root_cause,
                "sealed_root_cause": str(truth["root_cause"]),
                "agent_root_cause": agent_root_cause,
                "agrees_with_sealed_truth": reviewer_root_cause == truth["root_cause"],
                "agrees_with_agent": reviewer_root_cause == agent_root_cause,
                "confidence": confidence,
                "case_is_sufficient": sufficient == "yes",
                "reviewer_evidence_ids": reviewer_evidence,
                "address_valid_reviewer_evidence_ids": valid_evidence,
                "invalid_evidence_ids": invalid_evidence,
                "sealed_minimum_evidence_ids": sorted(required),
                "missing_minimum_evidence_ids": sorted(required - reviewed),
                "additional_context_evidence_ids": sorted(reviewed - required),
                "notes": row["notes"].strip(),
            }
        )
    if seen != set(mapping):
        raise ReviewValidationError("review form does not cover every blinded case exactly once")

    truth_agreements = sum(bool(item["agrees_with_sealed_truth"]) for item in cases)
    agent_agreements = sum(bool(item["agrees_with_agent"]) for item in cases)
    sufficient_cases = sum(bool(item["case_is_sufficient"]) for item in cases)
    citation_count = sum(len(item["reviewer_evidence_ids"]) for item in cases)
    valid_citation_count = sum(len(item["address_valid_reviewer_evidence_ids"]) for item in cases)
    required_count = sum(len(item["sealed_minimum_evidence_ids"]) for item in cases)
    missing_count = sum(len(item["missing_minimum_evidence_ids"]) for item in cases)
    extra_count = sum(len(item["additional_context_evidence_ids"]) for item in cases)
    disagreements = [
        {
            "review_id": item["review_id"],
            "case_id": item["case_id"],
            "reviewer_root_cause": item["reviewer_root_cause"],
            "sealed_root_cause": item["sealed_root_cause"],
        }
        for item in cases
        if not item["agrees_with_sealed_truth"]
    ]
    evidence_address_discrepancies = [
        {
            "review_id": item["review_id"],
            "case_id": item["case_id"],
            "invalid_evidence_ids": item["invalid_evidence_ids"],
        }
        for item in cases
        if item["invalid_evidence_ids"]
    ]
    return {
        "schema_version": 1,
        "reviewer_id": reviewer_id,
        "review_status": "complete",
        "review_scope": "label-blind review of the fixed 12-case synthetic benchmark",
        "case_count": len(cases),
        "root_cause_agreement_with_sealed_truth": {
            "count": truth_agreements,
            "total": len(cases),
            "rate": round(truth_agreements / len(cases), 4),
        },
        "root_cause_agreement_with_flowsleuth": {
            "count": agent_agreements,
            "total": len(cases),
            "rate": round(agent_agreements / len(cases), 4),
        },
        "reviewer_sufficiency": {
            "sufficient_count": sufficient_cases,
            "total": len(cases),
        },
        "mean_reviewer_confidence": round(mean(float(item["confidence"]) for item in cases), 4),
        "citation_address_validity": {"count": valid_citation_count, "total": citation_count},
        "sealed_minimum_evidence_coverage": {
            "count": required_count - missing_count,
            "total": required_count,
        },
        "additional_context_citation_count": extra_count,
        "disagreements": disagreements,
        "evidence_address_discrepancies": evidence_address_discrepancies,
        "source_hashes_sha256": source_hashes or {},
        "cases": cases,
        "limitations": [
            "The benchmark cases and sealed labels were created by the participant.",
            "This review checks the locked benchmark labels; it is not production validation or a test on independently authored cases.",
            "Citation validity here means the referenced file and line exist; semantic judgment remains the reviewer's responsibility.",
        ],
    }
