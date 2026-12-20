# Reproduction guide

## Requirements

- Python 3.11 or newer
- No API key, network service, container, CFD solver, or private dataset

The original benchmark ran locally on macOS with Python 3.14.5.

## Clean setup

From the CFD repository root, run `cd FlowSleuth`. Run the remaining commands from that folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

No installation step is required. The checked-in launcher adds `src/` to the process import path without modifying the environment. An optional editable install may be used when a build backend is already available, but it is not part of the qualification path.

Regenerate the deterministic synthetic benchmark:

```bash
python scripts/generate_benchmark.py
```

## Reproduce the main result

```bash
python scripts/run_flowsleuth.py evaluate-baseline --output evaluation/results/baseline.json
python scripts/run_flowsleuth.py evaluate-agent \
  --output evaluation/results/agent-v2.json \
  --trajectory-dir trajectories/agent-v2
```

Expected primary results:

- Baseline: `63.42`
- Agent: `98.48`
- Improvement: `+35.06`
- Locked CFD review: `12/12` initiating-cause agreement, `41/42` citation addresses valid, and `21/21` sealed minimum evidence lines covered

Run five identical repetitions:

```bash
python scripts/repeatability_check.py --repeats 5
```

Expected output includes `"repeatable": true` and exactly one SHA-256 digest per workflow.

Run the test suite:

```bash
python scripts/run_tests.py
```

Expected result: all tests pass, including invented-evidence rejection and symlink-containment checks.

## Run one realistic case

```bash
python scripts/run_flowsleuth.py diagnose evaluation/benchmark/cases/case-12-cascade \
  --trajectory trajectories/demo-case-12.jsonl \
  --report evaluation/results/case-12-report.md
```

Expected root cause: `numerical_scheme_overshoot`, supported by `system/fvSchemes:L3` and `solver.log:L5`.

## Launch the review cockpit

```bash
python scripts/run_flowsleuth.py serve --port 8765
```

Open `http://127.0.0.1:8765`, keep the preselected cascade case, and select **Run diagnostic**. The page should display the 63.42 baseline, 98.48 agent score, exact cited evidence, bounded actions, a human-approval warning, and the five-stage trajectory.

To exercise unfamiliar-input handling, select a local case folder in the sidebar and run the diagnostic. The demo accepts at most 40 files and 450 KB from the browser. It analyzes an isolated temporary text copy, deletes that copy after returning the result, and leaves the original folder untouched. A folder without a supported causal signal should return `insufficient_evidence` with zero diagnostic confidence and evidence-collection actions.

## Approximate runtime

On the measured laptop, each complete 12-case evaluation and the unit suite complete in substantially less than one second. Browser startup time is not part of the diagnostic runtime. Runtime varies by machine.
