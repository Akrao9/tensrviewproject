# The watcher knows the records judged before by a cursor into its tail, not by comparing them

Status: accepted. Dec 11, 2026.

## Context

`watch` keeps one `RankJudge` between looks (`_Incremental`) and feeds it only the records that are new. To know which records were new, each look handed every record read so far to `_build_evidence`, which copied each one, checked the ranks and runs of all of them and compared the whole prefix, key by key and value by value, with the records of the last look. The command line's default rank and the run state's newest attempt walked the records twice more. At 50,000 records of a step number and a loss an appended step cost about 88 ms a look on an Apple M1 Pro (93 ms with the default rank), and 165 ms with two MoE routers, growing with the run.

## Decision

The watcher's `_Tail` already reads a source again from the start whenever what it read changed (a file cut short, replaced or rewritten, a part changed or gone) and counts those reads (`restarts`). The watcher's judge is keyed by a cursor: the tail itself, its `restarts` and how many of its records the judge was fed (`_Incremental.judge_tail`). With the same tail, the same restart count, at least that many records and the same options, the records after the cursor are the new ones and only they go to `RankJudge.feed`, which copies each and checks its rank and run against the sets it keeps. The tail keeps the ranks and the attempts (in the order each first appears) of the records it holds as it reads them, so neither the default rank nor the newest attempt walks the records. Any other case, and the judge's own "start_over", feeds a new judge every record, as before, with the same words in `path`. The evidence is built from the judge (`_build_evidence(..., judge=...)`).

`_Incremental.judge`, for a caller that hands a list of records at each look, still compares the prefix: such a caller says nothing of where its records came from, so the comparison is its only defence.

## Consequences

A look after an ordinary append judges what is new, with one record fed and no other record copied, compared or walked: 0.7 to 0.9 ms at 1,000, 10,000 and 50,000 plain records (Apple M1 Pro, Dec 11, 2026). Where the evidence itself grows with the run, so does the rest of a look: with two MoE routers it took 1.1, 6.2 and 32 ms, most of it the samples joined and written into the file (21 ms at 50,000) and the judge's samples list copied into the evidence. A watcher given `attempt_order` keeps comparing the records, since the order it judges is not the file's. A rewrite the tail does not detect (its docstring states the limit) is not detected here either; before, the prefix comparison could not see it either, since the tail kept the same objects. The test that holds this replaces each record judged before by an object that raises on any use before an ordinary append.

## Where

- sdk/src/tensorquill/evidence_watch.py
- sdk/src/tensorquill/evidence_records.py
