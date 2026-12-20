# Coding-agent and trajectory disclosure

## Development agent

OpenAI Codex in the Codex desktop app was the only coding agent used to create this project. The participant directed it to inspect the official challenge, begin the work, and use the attached PDF as the authoritative brief.

The project-specific working instruction given to Codex after reading the brief was:

> Build an evidence-bound CFD run-diagnostics workflow for engineers. Lock a fair baseline and fixed evaluation before agent implementation. Optimize for causal diagnosis, exact evidence, reproducibility, bounded actions, and a qualified-human checkpoint.

Codex inspected the official HackerEarth page, downloaded and rendered the 10-page brief, created the benchmark and baseline, implemented the workflow, ran tests and evaluations, and visually tested the local cockpit in Chrome. Platform-owned system prompts, private account state, and unrelated local context are not included in the submission.

## Submitted workflow agent

The submitted FlowSleuth agent is a deterministic, goal-directed causal agent. It calls an evidence-extraction tool, ranks hypotheses, proposes a diagnosis, calls a verifier, accepts one bounded feedback retry, and renders the verified result. It does not require an external model or API key.

Representative raw JSONL trajectories are in `trajectories/agent-v1/`, `trajectories/agent-v2/`, and `trajectories/demo-case-12.jsonl`. Each line records the ordered agent or tool stage, inputs or results needed to follow it, verifier feedback, and the final output.

## Human checkpoints

- The participant selected and authorized the project start.
- FlowSleuth never edits a CFD case or launches a solver.
- Every diagnosis sets `human_approval_required` to `true`.
- A qualified CFD engineer must review the citations and approve any remediation outside this tool.

