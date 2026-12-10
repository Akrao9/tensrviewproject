# Top-k (k >= 3) overload is a diversity drop against the router's own past, not a fixed share threshold

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

For top-k routers no expert can take more than 1/k of the assignments; in trained models some experts are picked by nearly every token, and with small batches single experts often jump to most tokens for one step. A fixed share threshold either never fires or fires on healthy layers.

## Decision

The router's diversity must fall below DIVERSITY_DROP (0.6) times its median over the previous OVERLOAD_WINDOW (50) unflagged samples; the overloaded experts are those whose fraction rose by at least OVERLOAD_JUMP (0.25) over their average in that window. During warm-up (fewer than OVERLOAD_MIN_HISTORY samples) an independently detected dead-expert collapse is attributed by share, with threshold max(2 x even share, even + 3 standard errors); since a top-k expert's share cannot pass 1/k, when that threshold reaches 1/k (n_experts <= 2k) it names nothing (DET-11), so the midpoint between an even share and 1/k is used. With a baseline, only a change from the router's own past marks an expert overloaded. Flagged samples do not join the window, so later samples compare to the pre-collapse baseline; a recovered sample starts updating it again.

## Consequences

Measured: on a healthy Granite run the lowest diversity ratio seen was 0.82; the seeded collapse fell to 0.29.

## Where

- sdk/src/tensorquill/evidence_common.py
- sdk/src/tensorquill/evidence_moe.py
