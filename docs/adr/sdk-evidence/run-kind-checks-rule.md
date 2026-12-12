# How the all-ranks view turns each judged rank's kind_checks into the run's (run_kind_checks)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The all-ranks view carries `kind_checks` with one entry for each incident kind (39 today, `INCIDENT_CLASSES`), with the same three values and the same `enough_history` as one rank's evidence, so `checked_counts`, `kinds_by_value` and `kind_history` read it as they read a rank's.

## Decision

1. Only judged ranks (report current) count; a rank not judged is named beside the count (`unknown_ranks`) and is in no value, never "checked". 2. For a kind read from one rank's step records (the server's kinds, 31 today, `SERVER_KINDS`) the worst judged rank gives the run's value: `unavailable` if any judged rank is, else `not_configured` if any is, else `checked`; so `checked` means checked on every judged rank. When ranks differ the entry lists them by value under `ranks`, so a kind `not_configured` or `unavailable` for the run can be checked, even reported, on the ranks named. 3. History the same way: `enough_history` is false when any judged rank is short (`not_enough_history_ranks`), left out when none is short and some report does not say (`history_not_stated_ranks`, read as `not_stated`, never as enough), true only when every judged rank has enough; `records` is the fewest any judged rank has and `records_needed` the most any needs. Only a checked rank's history is listed, since the others have no rule running. 4. `job_stalled`, `rank_silent` and the three file kinds belong to the run: they are `other_kind_checks` of the status (expected, since the source is a store) and of the files given. 5. The cross-rank kinds are judged for the run by rule 2 over what each judged rank brings, and need two ranks: `memory_imbalance` is `checked` when every judged rank's report has a peak memory reading and there are at least two; `duplicate_batches` (compared by the judge, put in the status by the server) when `ranks_compared` lists every judged rank and at least two (`unavailable` without a status). A judged rank without the input is `not_configured` for the comparison unless its own report says the input could not be read, and is named under `not_compared_ranks` when it recorded `data`: the judge compares the ranks whose parts it has read since it started, and only hashed batches. A status from a server before `ranks_compared` (Nov 18, 2026) names compared ranks only in a finding, so the ranks that recorded `data` count, with a `note` saying this is what the ranks recorded, not proof that the server held every rank's batches. With no status and none expected, no judge compared the batches: `duplicate_batches` is `not_configured` (not looked for), not `unavailable`. 6. When no rank is judged, or a judged rank's report has no usable `kind_checks` (a server older than the key), there is no run-level object and no count; `kind_checks_not_stated` says why and names the ranks, because a count over the ranks that do say would read as the run's. The summary does not repeat `no_judged_rank`, which its first line already says. 7. `degraded` agrees: a judged rank's `not_checked` entry makes a kind `unavailable` on that rank, so for the run, and already degrades the run state. What `_run_check` leaves out of a rank's entry (names not judged and the like) the run's entry must say, with its ranks (EV-03).

## Consequences

History: the comment gave 35 kinds and "the server's 27"; since loss_mask_empty joined (Dec 8, 2026) there were 36 incident kinds and 28 server kinds, and since resume_config_mismatch, frozen_weights_changed and reply_terminator_masked joined (Dec 12, 2026) there are 39 and 31.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
