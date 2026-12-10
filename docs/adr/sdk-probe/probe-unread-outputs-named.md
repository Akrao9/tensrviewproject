# A block output the probe cannot read is named with its reason, never kept as sums or zeros

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An output that is nested, not strided or on `meta` holds no values the probe can read; reading one raised out of the probe's forward and the whole probe was lost. The record has no key for a block without a histogram.

## Decision

`ProbeState.histograms_unread` keeps the watched blocks of the last probe whose output has no histogram, with why (`_output_unread`, or no floating-point tensor), and the session says each once (`Session._probe`). For the cross-rank compare, an unreadable block's kept entry is dropped and the block is listed in `compare_unread`: kept, its sums on `meta` would fail the host read of every block's (`_replica_probe_result`).

## Consequences

One unreadable block costs its own numbers only.

## Where

- sdk/src/tensorquill/probe.py
