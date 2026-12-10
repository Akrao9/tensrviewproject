# A router whose hook finds a problem is refused for the rest of the session, not per step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A router's hook guards its output by reading shapes, so a short batch can let through a step the guard would refuse at full size, and that step's counts would be the same misread.

## Decision

A problem a router's hook finds is said once at the next step (`_commit`), and the router is refused for the rest of the session: its counts leave no entry in any record written after that (`_decode`), and the first such record says why under `moe_refused`. Each problem is (why, which fix `_refusal` names, or None for the usual two).

## Consequences

No misread step's counts reach a record once a problem has been seen.

## Where

- sdk/src/tensorquill/capture.py
