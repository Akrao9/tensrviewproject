# Token entropy is read from logits the router already returns, computed without NaN from masked experts, and refused by name where it cannot be read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`token_entropy=True` asks for each router's per-token routing entropy, z-loss and largest logit magnitude. `Router.top_k` is also written into every record as `moe_top_k`, because the detectors need it to judge expert shares: in a top-8 router no expert can exceed 1/8 of the assignments; set it when `indices` returns top-k indices.

## Decision

`Router.logits`, optional when `indices` is given, extracts the router's pre-softmax logits `[..., n_experts]` from its output, so `token_entropy=True` (and router logit magnitude / z-loss) is read without recomputing the gate linear projection. In the hook, a `logits=` that raises or returns no usable tensor leaves expert counting intact: slot 5 of the `entropy` buffer stays 0 and `Session._entropy_entries` refuses token entropy cleanly at the flush. In `_token_entropy`, `log p` is clamped to float32's lowest finite value so a masked expert's -inf gives p*log p = 0 * finite = 0, while a NaN stays NaN. `token_entropy=True` with no router named raises ValueError at `init`, as an option is refused, never left to read as not configured.

## Consequences

Entropy costs one float32 copy and one logsumexp in the existing hook. sdk/README.md:1262-1267 describes the paths read and refused.

## Where

- sdk/src/tensorquill/capture_options.py
- sdk/src/tensorquill/capture_routers.py
