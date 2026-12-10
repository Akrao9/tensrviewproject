# A restarted server takes up statuses written by older servers: later keys default to none, while core fields fail the restore

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`Progress::restored` reads with `?` the fields every version wrote, so a status missing them is not restored. Keys added later are absent from older statuses: `stepped`; `attempt_without_steps`; dropped_rows; refused_batches (before Nov 20, 2026); refused_at (before Dec 6, 2026); rows_not_newer and late_steps_confirmed (before wave AE); scalars_not_newer (before wave AL's step 2); a pause's ended_seconds; and statuses written before phases were bounded may name more than PHASES_KEPT phases.

## Decision

Each later key is read leniently: absent `stepped` means no step seen; absent `attempt_without_steps` means the attempt has stored steps; absent counts are zero or empty; absent refused_at means no refusal known; an absent or null ended_seconds means the pause ended before any this server sees end, as it did then; phases past PHASES_KEPT are added under OTHER_PHASES, as a sender's are now. The line totals lines_skipped and lines_left_out are taken from the entry only until the folder reader gives its own again from its offset object.

## Consequences

An older status is restored rather than dropped. Turning one of these into `?` would make every status written before that key unrestorable.

## Where

- server/src/watchdog/progress.rs
