# When and how often a run's cross-rank object is made again from every rank's parts

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A final step's observations can change: a rank judged again gives it otherwise, or an observation comes for a step a missing rank was thought past. An error while the object is made may lose what its comparison was given. A rank folder may hold no part yet (its attempts file, or scalar-only objects).

## Decision

An error making the object adds the run to `remake`: made again from every rank's records, read from the parts each rank's share was made from. A spoiled comparison is remade too, but the k-th time in a row for a run no sooner than 2**(k-1) looks after the one before (at most 64); the count falls back to one once 64 looks pass with no remake (a remake that held). While a remake waits the run stays dirty, the status keeps the object it has (whose `covers` say what it covers) and says a remake waits (`_pending`). A rank with no part gets an empty `RankCross`, so the run's object does not wait for it.

## Consequences

A rank that keeps spoiling the comparison cannot make every look read every rank.

## Where

- sdk/src/tensorquill/judge.py
