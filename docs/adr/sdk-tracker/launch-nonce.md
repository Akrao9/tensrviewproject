# The launch: which start of the job a process belongs to, read once without waiting and read again later

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Replica observation contract, section 2. The launch was added to `RunInfo` after equality by run was established.

## Decision

The launch is 32 hex digits, or None when it cannot be learned. A job of one rank makes its own. With several ranks and no process group to share it through, it is None. On a rank other than 0 it is read with one look and no wait beside rank 0's run ID, and is provisional until `LaunchRead` reads the same key again after the rank's first step; that second read is bounded by `LAUNCH_READ_SECONDS` (5 s), after which the launch stays null, and the session never waits for it, writing null until the read returns. `launch` is not part of `RunInfo` equality: two RunInfo are equal when they name the same run.

## Consequences

Records may carry a null launch early in a run on ranks other than 0.

## Where

- sdk/src/tensorquill/tracker.py
