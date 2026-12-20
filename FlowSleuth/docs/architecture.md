# FlowSleuth architecture

## User-facing contract

Input: a read-only CFD case bundle containing configuration fragments, mesh checks, solver logs, and optional post-processing summaries.

Output: one initiating root cause, exact evidence references, bounded remediation actions, calibrated confidence, alternatives considered, and a mandatory human approval checkpoint. FlowSleuth does not edit or rerun a case.

## Baseline

The baseline extracts high-salience log and configuration patterns, maps each signal to the closed diagnostic taxonomy, and selects the plurality cause. This is a reasonable automation of common keyword triage, but it does not reason about causal order.

## Planned advanced workflow

1. **Evidence extraction tool** creates immutable file/line references and semantic signals.
2. **Diagnostic agent** compares competing hypotheses against the complete evidence set and distinguishes initiating causes from downstream symptoms.
3. **Deterministic verifier** rejects unknown taxonomy values, invented citations, actions outside the approved set, and unsupported high confidence.
4. **Feedback retry** returns precise verifier failures to the same agent once.
5. **Report renderer** produces a concise engineering report with a human approval gate.

The number of agent components is intentionally small. The workflow adds a component only where it creates a testable reliability improvement.

## Evaluation isolation

For model-backed runs, each case is copied to a temporary directory containing only the case artifacts, extracted evidence, taxonomy, and output schema. Ground truth and other cases are not accessible from that working directory. Baseline and advanced evaluations use the same 12 cases and the same scoring function.
