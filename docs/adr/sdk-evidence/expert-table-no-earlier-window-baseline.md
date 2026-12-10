# The expert load table never compares a step with an earlier window's step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A compact file keeps windows of samples around MoE incidents; the step a table compares with (the last earlier routed step) may have been left out. `compact.require_table` says whether it is here.

## Decision

When the compared step was left out of a compact file, `previous` is None and the table shows the step's loads with no delta; it never uses an earlier window's step instead.

## Consequences

The table compares only with the step it names as the baseline, or shows no delta.

## Where

- sdk/src/tensorquill/evidence_summary.py
