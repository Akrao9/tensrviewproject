# What was not checked is said, or has no key; zeros and keys are written only for what was read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Readers (the evidence, the server) mark a check `not_checked` or `unavailable` when the records say why it could not run; zeros written as if read would read as a clean result. AUD-1 (wave AG) found zeros written for routers whose forward was never read.

## Decision

No-optimizer: a step that was not skipped, yet no optimizer of this model stepped, means the one that did holds none of its parameters, and `update_not_read` gets `_NO_OPTIMIZER_WHY`; a skipped step says nothing of that. Routers: every counted forward sets one of the slots that say how it was read (`_count_width`), also with no token; on a step where a forward was held as a possible evaluation and none was counted, nothing was read, so the router is left out of that record's `moe`, as a refused router is, so zeros are not written as if read (AUD-1, wave AG); a router not called on a step at all keeps its zeros, since it routed no token. `moe_unassigned` and `moe_left_out` carry explicit zeros where the check ran and no key where it did not. `scaler_applied` is written only for a caller's skip on an update the scaler was seen to apply (an optimizer went through the scaler and `update()` found no Inf or NaN, `_record_scaler`, before this step ended); with no scaler verdict for this update (none, or a late one of an earlier update) its outcome is unknown: no key. A parameter some replica could not read (a code in the last column) is left out of `replica_spread` whatever its spread holds; with none left there is no `replica_spread`, so readers count no comparison (`replica_drift` is then `not_configured` where no other record compared any, never `checked`). Once per router and session `moe_refused` says why it is not counted, so a reader can say MoE was not checked for it; once per router `token_entropy_refused` (with `token_entropy=True`) says why its token entropy is not read, so `routing_entropy_collapse` can be said not checked; once each, `update_not_read` says why an optimizer's update size is not in the records, so a reader says the update size was not checked, not that nothing was found.

## Consequences

Readers can tell "checked and fine" from "not checked" for every one of these keys.

## Where

- sdk/src/tensorquill/capture.py
