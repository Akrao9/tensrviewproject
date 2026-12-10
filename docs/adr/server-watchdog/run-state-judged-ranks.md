# The run state is healthy only on current judge reports; a stall is never healthy, and a non-current report's incidents still count

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane U6 (Nov 19, 2026) fixed runs read as finished or healthy when they were not; RS04 was a cached report of an earlier attempt judging the rank. Python's readers recognise the server's sentence about unjudged ranks by the words "the judge".

## Decision

A rank whose report is of attempt 1 while attempt 2 has been seen in the beats and stored nothing is not judged: the cached report is not about what the status shows (RS04). The incidents such a report found are still listed, since they were found in stored rows. A stall is an observation of the stream (a hang, a long pause and a dead sender look the same), so a stalled summary decides: unknown, never healthy. With the judge's intake on, a judge is attached and has not reported yet: the words say so and do not send the user to start one, and both sentences (with and without the intake) hold "the judge", which Python's readers look for.

## Consequences

The run state never reads healthier than the data. Changing either sentence breaks Python's recognition unless "the judge" stays in it.

## Where

- server/src/watchdog/tests.rs
