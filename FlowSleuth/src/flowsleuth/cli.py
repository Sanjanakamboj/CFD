"""Command-line interface for FlowSleuth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import diagnose as agent_diagnose
from .baseline import diagnose as baseline_diagnose
from .evaluation import evaluate
from .report import render_markdown
from .web import serve


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flowsleuth")
    subparsers = parser.add_subparsers(dest="command", required=True)

    diagnose = subparsers.add_parser("baseline", help="Run the deterministic baseline on one case")
    diagnose.add_argument("case_dir", type=Path)

    agent = subparsers.add_parser("diagnose", help="Run the causal diagnostic agent on one case")
    agent.add_argument("case_dir", type=Path)
    agent.add_argument("--trajectory", type=Path)
    agent.add_argument("--report", type=Path)

    evaluate_baseline = subparsers.add_parser(
        "evaluate-baseline", help="Evaluate the baseline on the fixed benchmark"
    )
    evaluate_baseline.add_argument(
        "--benchmark", type=Path, default=Path("evaluation/benchmark")
    )
    evaluate_baseline.add_argument("--output", type=Path)
    evaluate_agent = subparsers.add_parser(
        "evaluate-agent", help="Evaluate the causal agent on the fixed benchmark"
    )
    evaluate_agent.add_argument("--benchmark", type=Path, default=Path("evaluation/benchmark"))
    evaluate_agent.add_argument("--output", type=Path)
    evaluate_agent.add_argument("--trajectory-dir", type=Path)
    web = subparsers.add_parser("serve", help="Start the local review cockpit")
    web.add_argument("--benchmark", type=Path, default=Path("evaluation/benchmark"))
    web.add_argument("--results", type=Path, default=Path("evaluation/results"))
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "baseline":
        result = baseline_diagnose(args.case_dir)
    elif args.command == "diagnose":
        result = agent_diagnose(args.case_dir, trajectory_path=args.trajectory)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(render_markdown(args.case_dir, result), encoding="utf-8")
    elif args.command == "evaluate-baseline":
        result = evaluate(args.benchmark, baseline_diagnose)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif args.command == "evaluate-agent":
        def predict(case_dir: Path) -> dict[str, object]:
            trajectory_path = None
            if args.trajectory_dir:
                trajectory_path = args.trajectory_dir / f"{case_dir.name}.jsonl"
            return agent_diagnose(case_dir, trajectory_path=trajectory_path)

        result = evaluate(args.benchmark, predict)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        serve(args.benchmark, args.results, args.host, args.port)
        return 0
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
