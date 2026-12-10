# Every rank observes and exchanges on the same steps, including a stopped rank and a rank with nothing to compare

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The cross-rank drift check and the activation compare pair ranks by step number and use collectives; a rank that skipped or miscounted a step, or did not enter an exchange, would leave the others waiting or mispaired. Megatron's `check_weight_hash_across_dp_replicas_interval` sets the precedent: a float64 pass over every weight is too costly for every step.

## Decision

Replica observations are scheduled from the step number, which the ranks share (`(current + 1) % replica_every == 0`), so every rank observes the same steps and a reader can pair them. A step the cross-rank activation compare probes is observed too, whether or not it is due, because its comparison needs the weights shown equal at that step; every rank counts the same committed steps, so every rank does. A rank's own observation (contract 1) is made with no collective, no store and nothing moved to the host. A stopped session keeps only the step count going (`_count_stopped`) so its schedule stays aligned: it ends a step on the same signals as a live session (an optimizer went through the scaler, a skipped step included, or one of this model's stepped), read without device work; its `step()` counts an invalid step as one given none, since such a step raised TypeError there ("3" + 1) or left a float counter. A rank with no parameter to compare, or a stopped one, still enters an explicit exchange a peer enters, saying it compares none, and every rank skips the gather (`_gather_and_drop`).

## Consequences

No rank is left waiting in a collective, and observations pair by step across ranks.

## Where

- sdk/src/tensorquill/capture.py
