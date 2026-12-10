# Scalars pending at close() are attached or said left out exactly once, also when a close is cut short and made again

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A close() can be cut short by an exception raised into the thread and called again. Contract section Q5 (the owner's decision of Nov 24) sets the cases for a value with no step in memory.

## Decision

Pending scalars are cleared only once attached or said left out, so a cut-short close keeps them for the close that finishes; attaching again adds nothing, since a name the step holds is not replaced. With no step committed, a value pending at close() in a session that never trained is the same case as a baseline evaluation. The "said" mark is set only once the warning is held or returned, under the lock so no other thread says it too, and is unset if cut before it is given; a cut-short close() says it when made again.

## Consequences

Each left-out case is said once, never twice and never lost.

## Where

- sdk/src/tensorquill/capture.py
