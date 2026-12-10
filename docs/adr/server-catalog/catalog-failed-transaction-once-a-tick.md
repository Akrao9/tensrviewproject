# A catalog transaction that keeps failing is tried once a tick, and the store is not read in a loop

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Tested by server/src/catalog/tests.rs (a table dropped from under the writer, as a full disk or read-only remount would fail it).

## Decision

After a failed transaction the writer waits for the next tick before resyncing. The test's bound: a resync of one run with one rank is 6 reads (status, manifest, ranks, attempts, report, the rank's listing); in 3 s at a tick of 0.5 s that is at most 7 tries, and 8 tries (48 reads) leaves room for a tick at either end.

## Consequences

A persistent failure costs at most one resync per tick.

## Where

- server/src/catalog/tests.rs
