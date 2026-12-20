#!/usr/bin/env python3
"""Validate a locked external review and emit an auditable JSON summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowsleuth.external_review import evaluate_external_review  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-form", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "evaluation" / "benchmark")
    parser.add_argument("--agent-result", type=Path, default=ROOT / "evaluation" / "results" / "agent-v2.json")
    parser.add_argument("--reviewer-id", default="reviewer-01")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-hash", action="append", default=[], metavar="NAME=SHA256")
    args = parser.parse_args()

    source_hashes: dict[str, str] = {}
    for item in args.source_hash:
        name, separator, digest = item.partition("=")
        if not separator or not name or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            parser.error(f"invalid --source-hash value: {item}")
        source_hashes[name] = digest.lower()

    result = evaluate_external_review(
        args.review_form,
        args.mapping,
        args.benchmark,
        args.agent_result,
        reviewer_id=args.reviewer_id,
        source_hashes=source_hashes,
    )
    payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
