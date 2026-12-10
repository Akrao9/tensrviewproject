# A rank's report is behind only relative to the owner attempt's newest part

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The status says how long a rank's report has trailed the store (RS05; rule I4).

## Decision

On flush, `newest` moves only for a part of the owner attempt (or a newer part of the same attempt): a part of another attempt (a backlog, a late row of an earlier one) does not make the owner's report behind. On a judge's report, one that covers the newest part clears the rank's time behind; one that trails it is behind from when the rank first fell behind, and at once when that is not known (a part stored before this server started).

## Consequences

Backlogs and late rows of earlier attempts do not show the judge as behind.

## Where

- server/src/ingest/flush.rs
- server/src/ingest/judge_intake.rs
