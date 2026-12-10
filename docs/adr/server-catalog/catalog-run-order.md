# The catalog lists runs newest status first, then by run ID, runs with no status last

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A build sorts the runs it found (server/src/catalog/build.rs); the read API pages through the `runs` table with a cursor (server/src/catalog/read.rs). The sort key in build.rs is `(b.written, &a.run).cmp(&(a.written, &b.run))`, where `written` is an Option, so None sorts last.

## Decision

Both places use one order: newest status first, then run ID, a run with no status last. A page starts just after the cursor in that order.

## Consequences

The order a build lists and the order the read API pages in agree.

## Where

- server/src/catalog/build.rs
- server/src/catalog/read.rs
