# How statuses are written: reports before parts, one look at the ranks, and no lost cross-rank object

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Status files carry each rank's judge report and whether it is behind. Round 7 of lane FR-4: the last write took two looks at the ranks, the live statuses indexed by the stopped ones' keys, and a run whose first rank came between them (a heartbeat, a stream's opening, a folder's look) panicked the last write ("no entry found for key"), the server exiting 101 at its stop with no status written stopped. Lane Z3's rule, kept for the judge.

## Decision

The live and stopped views come from one look at the ranks; a rank taken after the look is in neither. Reports are read first and stored parts after, so a part stored in between can only make a report read behind, never current. A report that stops before the newest part stored for its rank, for longer than `report_grace`, is behind: its rank is not judged until it catches up and its incidents are still listed; rows still in the buffer are not stored and do not make a report behind. With the judge's intake on, a run whose earlier cross-rank object has not been taken up (its status could not be read) is not written, since the file would lose that object.

## Consequences

The page never reads a stale report as current, and the stop cannot panic on a rank arriving mid-write.

## Where

- server/src/ingest/statuses.rs
