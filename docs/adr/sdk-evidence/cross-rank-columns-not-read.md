# Rows whose cross-rank column could not be read make the cross-rank kind unavailable, from the judge's own count, said once

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The cross-rank comparisons read stored columns: a rank's batches travel in `data_json` (`duplicate_batches`), its replica observations in `extra_json` (`replica_drift`, the ranks' comparison; `CROSS_RANK_COLUMNS`).

## Decision

The judge counts, per rank, the records whose column it could not read (`judge.RankCross`), and the cross-rank object carries them under `replica`'s `columns_not_read`, rank to column to `{"records", "first_step", "last_step", "kinds"}`; the intake takes the cross-rank object's three keys only, and `replica` may hold more. Readers then call the kind not checked (`_cross_unread_check`). The count comes only from the judge (`_cross_unread`), which counts the rows the comparison reads: a rank's own data kinds also count rows a later attempt replaced, which the resume rules read and the comparison does not. It applies whatever the comparison of the rows read says: a rank none of whose batches could be read would otherwise read as having none and leave one rank "with no peer" (`not_configured`) although two recorded batches. A judged rank's own `not_checked` that names the kind (its extra_json not read) makes the kind unavailable with that entry's check and reason in every view, as in one rank's evidence; the store's view holds those on each rank's entry, where `combine_rank_evidence` has already read them. What the judge saw and did not raise is said in words in one place only, once per output.

## Consequences

A comparison over partly unread rows never reads as complete.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
- sdk/src/tensorquill/evidence_checks.py
