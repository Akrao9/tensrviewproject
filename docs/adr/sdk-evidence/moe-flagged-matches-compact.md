# A report's moe_flagged counts what compact._flagged counts, even when samples are not kept

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Reports carry `moe_flagged` and the step of the last flagged sample.

## Decision

The count is of samples with an overloaded or dead expert on a step that routed tokens, as `compact._flagged` defines a flagged sample, and it is kept also when the samples are not (`keep` false).

## Consequences

The report and the compactor agree on what a flagged sample is.

## Where

- sdk/src/tensorquill/evidence_moe.py
