# Attention rules judge each module against its own sparse probe history, confirmed on ATTN_SUSTAIN probes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Probes are sparse (`probe=`, every `probe_every` steps, 1,000 by default).

## Decision

Each attention module (a block's attention call) is judged against the median of its own last ATTN_WINDOW (5) earlier probes that showed nothing, from its ATTN_MIN_HISTORY-th (2) probe on; a change counts only when it holds on ATTN_SUSTAIN (2) probes in a row, dated at the first. With the defaults nothing can be reported before a module's fourth probe (two fill the baseline, the third is judged, the fourth confirms). The capture probes on every `probe_every`-th committed step counting from 1, so with 1,000 that is the 4,000th step of a run's first attempt, the incident dated at the third probe (3,000th). Until then the attention kinds are checked without enough history, which does not degrade the run.

## Consequences

Calibrated on SmolLM2-360M fine-tunes (seeded and healthy probes) and on tiny Llamas trained from scratch on CPU; see the plan's decision of Nov 16, 2026. The comment at evidence_common.py read: "Attention rules over the probe's per-head statistics (`probe=`, every `probe_every` steps, 1,000 by default). Probes are sparse, so each attention module (a block's attention call) is judged against the median of its own last ATTN_WINDOW earlier probes that showed nothing, from its ATTN_MIN_HISTORY-th probe on, and a change counts only when it holds on ATTN_SUSTAIN probes in a row (dated at the first). With the defaults nothing can be reported before a module's fourth probe: its first two fill the baseline, the third is the first one judged, and the fourth confirms it. The capture probes on every `probe_every`-th step it commits, counting from 1, so with 1,000 that is the 4,000th step of a run's first attempt (the incident is then dated at the third probe, the 3,000th). Until then the attention kinds are `checked` without enough history (`kind_checks`), which does not degrade the run. Calibrated on SmolLM2-360M fine-tunes (seeded and healthy probes) and on tiny Llamas trained from scratch on CPU; see the plan's decision of Nov 16, 2026."

## Where

- sdk/src/tensorquill/evidence_common.py
