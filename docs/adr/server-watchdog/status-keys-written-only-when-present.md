# Keys added to the status after its first version are written only when they hold something, so earlier statuses stay byte for byte as before

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Counts and fields added over time: rows_not_newer and late_steps_confirmed (L30, wave AE, contract section 6), scalars_not_newer (wave AL, section 4.5), a folder's rank's liveness_not_checked and beat pair (sections 5.3 and 5.4 of the folder route's page), `ended` (section 9), `liveness`/`liveness_reason` (sections 5.4 and 2.2), missing_ranks_omitted.

## Decision

Each is written in the entry or the `restart` carry only when above zero or present: the counts only above zero; the folder keys only for a folder's rank, so a stream rank's status is as before; `ended` only for a rank with an end; `liveness` only for a folder rank whose liveness is not judged and that has not ended (a rank the folder says ended has no liveness left to judge, and the key goes with the stall kinds' reason); missing_ranks_omitted only when some missing ranks are left out. The folder's liveness reason is carried whatever the entry shows (an ended rank's entry has no `liveness`), and the beat pair is what a server that let the run go, or started again, compares a look against.

## Consequences

Byte-for-byte tests of earlier statuses keep passing; readers must treat an absent key as none.

## Where

- server/src/watchdog/progress.rs
- server/src/watchdog/status.rs
