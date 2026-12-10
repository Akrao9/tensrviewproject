# The MoE summary reads the moe_imbalance incident first, not the samples

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Evidence built from the server's report has the incident but no per-step samples. A compacted file keeps only windows of samples.

## Decision

`incident_summary` takes the listed `moe_imbalance` incident, merged with its sample's counts where the samples hold that step and layer; only without such an incident does it fall back to `first_incident`. The incident is not worked out again from what was kept.

## Consequences

The summary agrees with the report and with a compact file whatever samples are present.

## Where

- sdk/src/tensorquill/evidence_summary.py
