#!/usr/bin/env python3
"""Run both workflows repeatedly and prove deterministic outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowsleuth.agent import diagnose as agent_diagnose
from flowsleuth.baseline import diagnose as baseline_diagnose
from flowsleuth.evaluation import evaluate


def digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=ROOT / "evaluation" / "benchmark")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "results" / "repeatability.json")
    args = parser.parse_args()
    if not 2 <= args.repeats <= 20:
        parser.error("--repeats must be between 2 and 20")

    baseline_runs = [evaluate(args.benchmark, baseline_diagnose) for _ in range(args.repeats)]
    agent_runs = [evaluate(args.benchmark, agent_diagnose) for _ in range(args.repeats)]
    result = {
        "repeats": args.repeats,
        "baseline": {
            "mean_score": baseline_runs[0]["mean_score"],
            "unique_output_digests": sorted({digest(run) for run in baseline_runs}),
        },
        "agent": {
            "mean_score": agent_runs[0]["mean_score"],
            "unique_output_digests": sorted({digest(run) for run in agent_runs}),
        },
        "repeatable": len({digest(run) for run in baseline_runs}) == 1
        and len({digest(run) for run in agent_runs}) == 1,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["repeatable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
