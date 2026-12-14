# stalled_weights passes over a weight check whose interval had every recorded learning rate at 0, and says so under not_checked

Status: accepted. Dec 13, 2026.

## Context

`stalled_weights` raises a parameter whose float64 norm was unchanged on three weight checks in a row while its gradient was finite and above zero. A finite gradient does not mean an update was expected: the audit of Dec 13, 2026 reproduced, with a real SGD loop on the CPU at a learning rate of 0 for 210 steps and the default weight check every 50 steps, `stalled_weights` at step 199 and an unhealthy run. Setting a group's rate to 0 is a common way to freeze it; a scheduler stuck at 0 is a common fault. The records carry `lr`, one rate a parameter group of the optimizer whose step ends the step (`capture._learning_rates` on the lead optimizer), and nothing that maps a parameter to a group; `optimizer_ownership` names only the parameters no optimizer holds. A real loop with two optimizers, the lead at 0 and the other at 0.1, writes `lr: [0.0]`: the other optimizer's rates are not in the records.

## Decision

A weight check is passed over when every record from the one after the weight check before through the check itself carries `lr` with every rate 0, in consecutive steps (a resume starts the interval again). Every streak is set to 0 there, so a stall is counted from the first check whose interval had a positive rate. Since the owner of a parameter cannot be told, only an interval where every recorded group is at 0 is passed over; a record without `lr`, a gap in the steps, or one positive rate anywhere in the interval leaves the check judged as before, and one zero sample never passes an interval over. The checks passed over are a check not made, said as such: `not_checked` gets `{"check": "zero_lr", "kinds": ["stalled_weights"], "weight_checks", "judged", "first_step", "last_step", "reason"}`, after `clip_groups`. It is a partial check (`_PARTIAL_CHECKS`, as `clip_groups`): the kind stays `checked` while `judged` is above zero and reads `unavailable` when no check was judged. The run reads `degraded`, as for every `not_checked` entry, so a run whose rate was 0 throughout is not `healthy`.

## Consequences

A group frozen at 0 beside a group above 0 in the same optimizer is still raised when its weights do not move: the records cannot say it is the frozen group. With several optimizers a stall of a parameter held by an optimizer other than the lead is passed over while the lead's rates are all 0; the `zero_lr` entry says that those checks were not judged. Holding the parameter's group in the records would need a new key from the capture, which is left for later.

## Where

- sdk/src/tensorquill/evidence_weights.py
- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_rank.py
- sdk/tests/test_stalled_weights_zero_lr.py
