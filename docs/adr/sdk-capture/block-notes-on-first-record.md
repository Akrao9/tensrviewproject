# Notes said once for a block go on its first record, system readings on its last, and scalar-only records after both

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A block carries notes said once (announce, update_why, grad_why, moe_source, layers_not_read) and system readings; the held newest step is split from the rest (`_split_newest`).

## Decision

What is said once for the block goes on its first record, written now (with one step, on that step); the system readings go on its last, as for any block. Scalar-only records are appended after every key said once for the block is placed, so none lands on a scalar-only record.

## Consequences

Splitting a block for the held step keeps the once-said notes on a step record.

## Where

- sdk/src/tensorquill/capture.py
