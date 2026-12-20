#!/usr/bin/env python3
"""Create a neutralized packet for an independent CFD reviewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowsleuth.review_packet import build_review_packet  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=Path("evaluation/benchmark"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--participant-key", type=Path, required=True)
    args = parser.parse_args()
    result = build_review_packet(args.benchmark, args.output, args.participant_key)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
