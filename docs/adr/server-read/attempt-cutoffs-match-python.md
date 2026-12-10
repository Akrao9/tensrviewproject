# Attempt cutoffs match the SDK's resolve_attempts

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Each attempt is cut at the first step of the next. The cutoffs were compared with detect.rs's `resolve` while the server had detectors.

## Decision

The read API's cutoffs are as resolve_attempts (evidence_records.py, given through evidence.py) gives them.

## Consequences

History: the comparison with detect.rs ended Nov 30, 2026, when the Rust detectors and detect.rs were removed.

## Where

- server/src/read/tests.rs
