# Compact evidence keeps MoE samples in windows around each incident and around each later starvation onset, up to 16 onsets

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The kinds read from `samples` are `moe_imbalance` and `starved_experts`. For `starved_experts` an incident's step is the first step any expert was starved. Lane X5, DET-13: on the recorded Granite runs 14 experts start their starvation at step 49 and six more at steps 53 to 131, and only steps 44 to 54 were kept, so an agent could see none of those six begin. `incident_summary` quotes the counts of the incident's own step.

## Decision

`DEFAULT_WINDOW` = 5 recorded steps are kept on each side of each MoE incident's step; 0 keeps the incident's own step alone, the least that leaves `incident_summary` unchanged. Each later step an expert's starvation began on gets a window too, up to `ONSET_WINDOWS` = 16 of them, the earliest first; the marker counts the onsets past the bound (`starved_onsets_without_window`).

## Consequences

A run with more than 16 later onsets shows only the first 16 begin in the compact file; the full evidence has the rest.

## Where

- sdk/src/tensorquill/compact.py
