# An optimizer that steps after the lead ended the step writes on that step's record

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Two optimizers on one model are stepped one after the other (`opt1.step(); opt2.step()`: Muon and AdamW, a GAN's two halves in one module).

## Decision

Such a follower belongs to the step the lead ended, which is still the newest in the ring (when it filled the ring, `_commit` kept it back): what it changes is written on that step's record, not the next one's. Under a loss scaler nothing follows, since `scaler.update()` ends the step after every optimizer has stepped; nor under `ends_step`, where another optimizer's step belongs to the step that ends next and stays pending. A follower's optimizer snapshot after a load goes on the committed load step's row. On weight-check steps, `_commit` keeps a copy of what the check compares with (`_weights_before`, one number per parameter, and lane R1's `_weights_not_exact`), and `_follow` reads the newest weight check again against the same earlier check now that the follower moved its parameters, and judges again which parameters a stepped optimizer holds (at the first step it had not stepped): one more read of the weights per follower, on weight-check steps only.

## Consequences

Records reflect every optimizer of the iteration.

## Where

- sdk/src/tensorquill/capture.py
