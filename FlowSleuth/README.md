# FlowSleuth

FlowSleuth reads CFD solver logs and case files to identify likely causes of failed or stalled runs. It was developed for the micro1 Agentic Workflows Hackathon in August 2026.

## Benchmark results

On 12 synthetic cases, the diagnostic workflow scored **98.48/100** against a keyword baseline of **63.42/100**. An independent CFD reviewer who could not see the labels selected the same initiating cause as FlowSleuth in all 12 cases. These scores describe the synthetic benchmark. Performance on production cases remains unmeasured.

<p align="center">
  <a href="docs/benchmark-scores.svg"><img src="docs/benchmark-scores.svg" width="780" alt="Mean scores out of 100 across 12 synthetic cases. The keyword baseline scored 63.42, FlowSleuth v1 scored 92.09 and v2 scored 98.48."></a>
  <br>
  <em>Both versions identified all 12 initiating causes. Version 2 gained points for the evidence it cited and the actions it recommended.</em>
</p>

[Baseline scores](evaluation/results/baseline.json) · [Version 1 scores](evaluation/results/agent-v1.json) · [Version 2 scores](evaluation/results/agent-v2.json)

## How it works

A CFD engineer often has to cross-reference solver logs, numerical controls, mesh checks, boundary conditions, and physical-property files before identifying the initiating failure. The loudest final error is frequently only a symptom. Manual triage can take hours, varies between reviewers, and produces advice without traceable evidence.

FlowSleuth's target output is a ranked root cause with exact file/line evidence, a bounded remediation plan, uncertainty, and an explicit human approval point before any case is changed or rerun.

The browser cockpit can analyze the included benchmark cases or a user-selected local case folder. Uploaded files are read into an isolated temporary copy, are never modified, and are deleted after the response. If the available signals are weak or ambiguous, FlowSleuth returns `insufficient_evidence` instead of forcing a diagnosis.

## Run the demo

From the CFD repository root, run `cd FlowSleuth`. The commands below use Python 3.11 or newer.

```bash
python3 scripts/generate_benchmark.py
python3 scripts/demo_summary.py
python3 scripts/run_flowsleuth.py evaluate-baseline
python3 scripts/run_flowsleuth.py evaluate-agent
python3 scripts/run_tests.py
python3 scripts/run_flowsleuth.py serve --port 8765
```

The [reproduction guide](docs/reproduction.md) covers setup, expected results and the browser demo. The [evaluation methodology](docs/evaluation.md) explains scoring, calibration and limitations. See the [technical references](docs/references.md) for the OpenFOAM concepts behind the cases and the [development disclosure](AGENT_USE.md) for the role of coding tools.

## Development history

| Stage | What we tried and why | Evidence | Decision / learning |
|---|---|---|---|
| Baseline | A deterministic keyword triage script on a fixed 12-case benchmark | 63.42/100; 8/12 initiating causes correct | Keyword matching handles isolated faults but confuses downstream symptoms with initiating causes |
| Agent v1 | Added causal hypothesis ranking, symptom down-ranking, evidence validation, bounded actions, and replayable trajectories | 92.09/100; 12/12 initiating causes correct | Kept the causal workflow; found that generic lines could be cited when several lines carried the same signal |
| Agent v2 | Prefer the most specific evidence line and align bounded-action priority with the diagnosed cause | 98.48/100; 12/12 initiating causes correct | Kept; evidence selection, not additional agents, produced the final +6.39 point gain |
| Reproduction probe | Tried a clean virtual-environment install without build isolation | Failed because the empty Python 3.14 environment had no `setuptools` backend | Removed installation from the required path; added a zero-dependency source launcher |
| Unfamiliar-input hardening | Added local folder ingestion and tested weak, unsafe, and path-traversal inputs | Supported uploads diagnose correctly; weak inputs abstain; traversal returns HTTP 400 | Kept; benchmark scores remain locked while real inputs gain an explicit safety boundary |
| Locked external CFD review | Sent a neutralized packet without labels, participant mapping, repository, or FlowSleuth output | 12/12 root-cause agreement; all 21 sealed minimum evidence lines covered; 41/42 expanded citation addresses valid | Kept the sealed labels unchanged; recorded the one invalid extra line citation instead of silently correcting the returned form |

## Evaluation contract

The benchmark uses 12 synthetic OpenFOAM-style cases with no private data. The primary metric is the mean evidence-bound diagnostic score:

- Correct initiating root cause: 50 points
- Required, valid file/line evidence: 25 points
- Required remediation actions: 15 points
- Confidence calibration: 10 points

Ground truth is stored outside each case directory. A model receives only the case bundle, taxonomy, and extracted evidence; it never receives labels. Case 12 deliberately tests causal ordering: an unbounded convection scheme causes an overshoot and only then a Courant-number cascade.

## Hackathon archive

The [submission guide](SUBMISSION.md) and [draft entry](docs/submission-copy.md) document the original competition format. The draft retains the placeholder for the demo video.
