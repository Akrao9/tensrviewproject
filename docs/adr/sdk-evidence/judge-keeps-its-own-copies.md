# The judge keeps its own deep copies of any record it holds across a chunk, never the caller's maps

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`RankJudge.feed_all` reads a rank chunk by chunk, and the caller may clear, refill or change its maps for the next chunk. Two things are held across a chunk boundary: the last row of the step being read (the resume rules read a step's last row once the next step shows), and, for an attempt whose own steps go back, every record of that attempt (`_passes` judges such an attempt one attempt a pass, held whole across the chunks). The replica comparison reads an observation's `group`, `params` and the rest later, after the record was handed in.

## Decision

Under `feed_all` (`same` given) the held records of an attempt whose steps go back are deep-copied, and the pending row is deep-copied at each chunk boundary. `_ReplicaObservations.feed` keeps a deep copy of each observation, not the caller's record; its `settings` mapping is pooled (`_pooled_settings`) rather than copied.

## Consequences

No record of the caller's is held across a chunk (held by `test_feed_all_holds_no_record_of_the_caller_s_across_a_chunk` in sdk/tests/test_rank_judge.py, counted with weak references). The cost is one deep copy a chunk.

## Where

- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_replica.py
