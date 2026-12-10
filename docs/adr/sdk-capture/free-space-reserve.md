# Capture stops itself when the records file's filesystem has less free space than min_free_bytes (1 GiB by default), looked at on the writer thread only

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane GZ; taken into 0.1.0 by the owner on Nov 29, 2026, with its details the coordinator's. A records file that fills the disk would take the room the job's own checkpoints need.

## Decision

Capture stops itself, as when its sink fails, once the filesystem that holds the records file has less than `init(min_free_bytes=...)` free (`DEFAULT_MIN_FREE_BYTES`, 1 GiB). It is looked at on the writer thread only: once as the writer starts, and before a write at most once every `RESERVE_CHECK_SECONDS` (10 s). Nothing is ever deleted.

## Consequences

1 GiB is small enough not to stop capture on a healthy disk; it is not a promise that a checkpoint fits, which only the job's own numbers can say.

## Where

- sdk/src/tensorquill/capture.py
