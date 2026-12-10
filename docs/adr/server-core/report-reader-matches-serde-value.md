# The judge report reader agrees with serde_json Value on duplicate keys

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The intake reads a judge report with its own reader.

## Decision

A key named twice is read as serde_json's Value reads it: the last naming is the one kept, also inside an incident entry; the unit test compares the two, including the depth limit.

## Consequences

A report that parses one way as Value never reads another way in the intake.

## Where

- server/src/judge.rs
