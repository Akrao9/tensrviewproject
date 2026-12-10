# The store is probed for create-only puts at start, and the probe's failures are told apart

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every part, scalars object and ledger entry is created only; a store that cannot refuse a second create of one name (S3 with conditional puts off, a service that ignores the precondition, a filesystem without hard links) would break that.

## Decision

Before the first write the store is probed, so such a store is refused at start with the probe's one sentence and its way out, not at a training job's first batch. LocalFileSystem gives the same text for any failure of its hard link but an existing name (no hard links, or permission refused); the operating system's errno kept as its source tells them apart where present. The probe object is removed on every way out, also when the first create's reply was lost after it landed: a probe left behind is harmless but not to be left on purpose, and a removal that fails is not said.

## Consequences

A misconfigured store fails the server's start, not a job.

## Where

- server/src/main.rs
- server/src/storage/create.rs
