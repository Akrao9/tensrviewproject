# An attempt is shown as the time it started

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An attempt is one init of a rank's process, named by its start time in milliseconds (sdk/README.md: the attempt is when the tensorquill.init that wrote the record started, in Unix milliseconds).

## Decision

The ranks view shows a numeric attempt above 1e11 as "started" and its clock time (full time in the title), a smaller number as itself, and "unknown" when absent; the run view's "Latest attempt" fact reads the same way.

## Consequences

Attempt numbers that are not millisecond times still show as numbers.

## Where

- server/ui/js/views/ranks.js
