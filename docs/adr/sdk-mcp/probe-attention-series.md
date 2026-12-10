# The probe's attention modules are served as their own series kind, never as layers

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The probe's series (`probe=`, lane X5, CLI-14): its language-model head numbers (`probe.head`) and each attention module's statistics (`probe.attention`). An attention module named by an incident is not a layer.

## Decision

_look_next suggests get_series with kind="attention" and the kind's stat (max_logit for attention_logit_growth, entropy_share otherwise) for an incident of ATTN_KINDS, instead of a layer series. PROBE_KINDS ("head", "attention") are named in an error's list of kinds only where the records hold some, and never chosen over another kind for a name both hold unless `kind` says so: a call that read a layer before these were served reads it still.

## Consequences

A suggestion of a layer series for an attention module would name a series that does not exist.

## Where

- sdk/src/tensorquill/mcp_incidents.py
- sdk/src/tensorquill/mcp_series.py
