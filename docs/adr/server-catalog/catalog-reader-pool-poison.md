# The reader pool's condvar wait takes the guard out of a poisoned lock directly

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Elsewhere locks are taken through `lock::locked`, which takes a mutex and recovers a poisoned one. A condvar wait hands back the guard it was given, re-taken, as a `LockResult` of its own.

## Decision

The reader pool wait uses `wait_timeout(...).unwrap_or_else(PoisonError::into_inner)` directly, for the same reason `locked` does: a reader that panicked holding this lock left only counts behind, which the guard's drop keeps right.

## Consequences

A panicked reader does not make the pool unusable.

## Where

- server/src/catalog/read.rs
