# A router is refused as returning probabilities only on a step of at least 32 tokens whose every row reads so

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Ordinary logits read as probabilities one row at a time often enough at 2 experts (up to 3,044 rows in a million in bfloat16) or near 1/n_experts, so one short step must not end the router for the session.

## Decision

`_PROBABILITIES_TOKENS` = 32. Decided on the host at the flush, from the three numbers it already reads.

## Consequences

A router returning probabilities on steps always under 32 tokens is read as logits. sdk/README.md:1268 carries the measurements.

## Where

- sdk/src/tensorquill/capture_routers.py
