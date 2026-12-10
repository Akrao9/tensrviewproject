# A probe the capture turned off (probe.not_run) is not a failed probe

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With `probe=` given, the capture can turn the probe off and say why once, for example on a sharded model, where a probe's forward would be a collective.

## Decision

A record whose `probe` holds `not_run` is not counted as a probe asked for and failed; the first such note is kept (`off`) with its step, and the record is skipped for the attention rules.

## Consequences

A run whose probe was turned off does not read as a run whose probes failed.

## Where

- sdk/src/tensorquill/evidence_activations.py
