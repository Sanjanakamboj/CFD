# External CFD review protocol

This directory documents the independent-review process and the completed Reviewer 01 return.

Generate a neutralized packet and a separate participant-only mapping:

```bash
python scripts/build_review_packet.py \
  --output /private/tmp/flowsleuth-review-packet \
  --participant-key /private/tmp/flowsleuth-participant-key.json
```

Send only `/private/tmp/flowsleuth-review-packet` to a qualified CFD reviewer. Do not send the participant key or the repository. Ask the reviewer to return the completed CSV and signed declaration before showing them FlowSleuth's outputs.

After receiving the locked response, preserve it here under a reviewer pseudonym and record any disagreements rather than silently changing labels.

## Completed review

Reviewer 01 returned a complete workbook and typed declaration on 30 August 2026. The workbook was inspected as a single 13-row by 6-column table, then transcribed to `reviewer-01/review-form.csv`. A direct cell-for-cell comparison, after trimming surrounding whitespace and normalizing cell types to text, confirmed that the public CSV matches the returned workbook. The post-review mapping was disclosed only after the response was locked.

Recompute the public result:

```bash
python3 scripts/score_external_review.py \
  --review-form evaluation/external-review/reviewer-01/review-form.csv \
  --mapping evaluation/external-review/reviewer-01/post-review-mapping.json
```

The recorded outcome is 12/12 root-cause agreement with both sealed truth and FlowSleuth, all 21 sealed minimum evidence lines covered, and 41/42 expanded citation addresses valid. The one invalid address is preserved in `reviewer-01/result.json`; no label was changed.

The exact returned files are retained in the ignored `deliverables/external-review-private/` directory. Their SHA-256 digests are in the public result. They are not committed because both the declaration and workbook metadata contain the reviewer's full identity, and explicit permission to publish that identity has not been assumed.
