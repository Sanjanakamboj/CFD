# FlowSleuth submission runbook

## One-sentence pitch

FlowSleuth helps CFD engineers find the initiating cause of a failed run instead of chasing its loudest symptom, with every conclusion bound to exact file-and-line evidence and every action held behind human approval.

## Judge-facing proof

- **User value:** cross-file CFD failure triage is slow, inconsistent, and safety-sensitive.
- **Agent engineering:** evidence extraction, causal hypothesis ranking, deterministic verification, one bounded retry, and replayable JSONL trajectories.
- **End to end:** a local browser cockpit runs a complete diagnosis without an API key, network service, solver, or private data.
- **Measured improvement:** the same 12 cases and scorer give the keyword baseline 63.42 and the verified agent 98.48, a +35.06-point gain.
- **Locked CFD review:** a label-blind reviewer independently selected the same initiating cause as sealed truth and FlowSleuth on 12/12 cases; the one invalid extra line citation is disclosed.
- **Reproducibility:** standard-library Python, clean-environment commands, an adversarial regression suite, five-run digest equality, fixed labels, and checked-in outputs.
- **Responsible boundary:** read-only input, immutable evidence IDs, action allowlist, confidence guard, and mandatory qualified-human approval.

## Five-minute video script

### 0:00-0:35 — Problem and user

Show the cockpit hero and say:

> CFD failures are rarely explained by the last error in the log. Engineers must cross-reference solver output, mesh quality, numerical controls, boundaries, and physical properties. FlowSleuth identifies the initiating cause and makes every claim auditable.

### 0:35-1:15 — Fair baseline

Show `docs/evaluation.md` and the baseline result. Explain that the benchmark and keyword baseline were fixed before agent implementation. The same 12 case directories, hidden labels, and deterministic scorer are used for both workflows.

### 1:15-2:25 — Challenging case live demo

Select `case-12-cascade` and run the diagnosis. Point out:

1. The log contains a high Courant number and a later floating-point exception.
2. FlowSleuth instead identifies the unbounded numerical scheme as the initiating cause.
3. The finding cites exact lines in `system/fvSchemes` and `solver.log`.
4. The actions are bounded and require engineer approval.

### 2:25-3:20 — Agent trajectory and safety

Walk through the five visible stages: evidence extraction, hypothesis ranking, candidate selection, verification, and final release. Open one JSONL trajectory to show that the UI is a view of real replayable events. Explain that invented evidence, unknown actions, unsafe confidence, symlinks, and oversized inputs are rejected.

### 3:20-4:15 — Improvement evidence

Run `python3 scripts/demo_summary.py`, then show the result table:

- Baseline: 63.42, 8/12 correct causes
- Agent v1: 92.09, 12/12
- Agent v2: 98.48, 12/12
- Final improvement: +35.06 points

Explain the honest learning: the final gain came from better evidence specificity and action ordering, not adding more agents.

### 4:15-5:00 — Reproduction and close

Run the tests or show their output, then briefly show `evaluation/external-review/reviewer-01/result.json`: 12/12 root-cause agreement, all 21 minimum evidence lines covered, and one disclosed invalid extra citation. Close with the limitation that the cases are synthetic and independently authored CFD cases remain the next validation step.

## Final pre-upload checklist

- [x] Send `deliverables/flowsleuth-independent-review.zip` to a qualified CFD engineer without the participant key; preserve the locked response and document every label or citation disagreement.
- [ ] Record the five-minute demo with legible terminal and cockpit text.
- [x] Put the code in a public repository and verify its remote `main` SHA and public reachability.
- [ ] Include `evaluation/results/`, `trajectories/`, `AGENT_USE.md`, and the Improvement Changelog.
- [ ] Add the repository and video URLs to the HackerEarth submission form.
- [ ] Re-check the live deadline and submit early enough to recover from upload issues.
- [ ] Confirm the submission is visible and downloadable from a signed-out browser.

## Live HackerEarth form

The current submission dialog contains four required fields: title, rich-text description, video URL, and a source-code file upload with a 50 MB maximum. Use `docs/submission-copy.md` for the prepared title and description. Put the public repository link inside the description because the form does not expose a separate repository field.

## Claims we should not make yet

- Do not claim production validation or universal OpenFOAM coverage.
- Do not claim an LLM is required; the submitted agent is deterministic by design.
- Do not claim time savings until measured with external engineers.
- Do not call the synthetic benchmark independent validation.
- Describe the returned work as a label-blind review of the fixed synthetic benchmark, not production validation.
