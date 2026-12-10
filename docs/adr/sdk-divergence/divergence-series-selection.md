# compare compares only data series: wall-clock names by whole word, notes and provenance kept out, refused routers ended, and the clipped norm named as before

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Wall-clock readings differ between identical runs. Note keys (`moe_refused`, `update_not_read`, `grads_not_read`, lane Y6, XC9) are written once on the first record after the capture knew why a series is not in the records. Provenance keys (`layers_not_read`, `moe_source`, from DETECTOR_RULES_CONTRACT.md part 7) say how an observation was made, each a map from module or router to what the capture said; EV-01 (WAVE_AF_CONTRACT.md section 2) found them listed under `left_out.not_compared`. The judge refuses a router whose counts hold a negative number (`evidence.routers_refused`, Dec 4, 2026). `clip_grad_norm` is what `clip_grad_norm_` returned, the norm before clipping; BUG-26 was the summary calling it "after".

## Decision

A logged scalar is wall-clock when one of `WALL_CLOCK_WORDS` is a whole word of its name (`perf/step_time_ms`, `tokens_per_sec`); whole words only, so `val_mse` and `train/beta` are series. Note keys are not data: neither compared nor listed as not compared; the evidence turns `moe_refused` and `update_not_read` into `not_checked` entries, which compare's part 2 shows. Provenance keys, each said once (`layers_not_read`: module to why it could not be read; `moe_source`: router to its `form` and `point`), are not series and are in no list of series; where the two runs differ in one, `provenance_differs` says so. A refused router's series ends at the record where it is refused, as the judge stops judging it. The series id `grad_norm/clipped` is kept as it was.

## Consequences

History, not current behaviour: the comment said the evidence had no `not_checked` entry for `grads_not_read` yet; `evidence_gradients.grads_not_read_not_checked` (sdk/src/tensorquill/evidence_gradients.py:475) now makes one (check "gradients").

## Where

- sdk/src/tensorquill/divergence.py
