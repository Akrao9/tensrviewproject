# Line counts kept across a restart are said as soon as the follower resumes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The rank's lines skipped and left out before the stored offset are kept with the offset (section 2.2, Q13 a).

## Decision

On resume, when either count is above zero, it is said at once, not only at the next line counted.

## Consequences

The progress shows the totals from the first moment after a restart.

## Where

- server/src/folder/follow.rs
