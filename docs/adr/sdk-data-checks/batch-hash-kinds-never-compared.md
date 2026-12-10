# Batch hashes of two encodings are never compared: a pair of two kinds is neither a match nor a difference

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

C16 (Nov 19, 2026): equal batches hashed by two encodings (the writer before the `v2:` prefix and the one after) give two different hashes. The `hash_kind` docstring states the rule; tests/test_evidence_resume_checks.py and fixtures/c16-batch-hash-versions.json hold it.

## Decision

In the stall detector a hash of another kind than the step before's is treated as a step without a hash. In the epoch-order comparison a position whose hash is of another kind ends the comparison, as one without a hash does. At a resume only hashes of the resumed batch's encoding (`hash_kind`) are compared with it; when none is, or the same step holds another kind, the resume is `KINDS_DIFFER` under not_checked.

## Consequences

A run whose writer changed encoding mid-run never raises a stall, a repeated order or a resume mismatch from the change alone.

## Where

- sdk/src/tensorquill/data_checks.py
