# A finished rank whose job starts again is no longer finished, yet a new attempt can still finish it by a clean close (RS01)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Bug RS01, fixed in lane U6 (Nov 19, 2026; heading: a run read as finished or healthy when it is not): attempt 1 stores a batch and closes its stream cleanly, the run is finished, and then the job is started again.

## Decision

When a new attempt is claimed on a finished rank, the rank is no longer finished: it is a stream not open yet. That reopening does not keep the rank from finishing: a new attempt that opens its stream, stores nothing and closes it cleanly finishes it. In RS01's open case, the new attempt B's first beat arrives while the earlier attempt A's stream is still open; A's later clean close does not finish the rank, which is `reconnecting` for the start window from B's beat and then lost.

## Consequences

A restarted job is watched instead of being hidden behind its predecessor's clean end; the server cannot tell a stream that ends before any batch from the new attempt's own, so such a clean end finishes the rank. The comment at tests.rs read: "RS01. config(60): floor 60 s, critical 180 s, start limit 600 s. Attempt 1 stores a batch and closes its stream cleanly: the run is finished."

## Where

- server/src/watchdog/tests.rs
