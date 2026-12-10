# A stop sets values only on the training thread, keeps the heartbeat calls live, and drops what was not handed over

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 3 and WAVE_AS_CONTRACT.md 5.1, 5.2 and 9 (provenance), and the detector rules contract part 7, set what a stopped session says. `_stop` docstring: the optimizer hooks become no-ops until close() removes them.

## Decision

After a stop a streamed session's heartbeat says so from then on, with a short reason word (`sink_error` for the sink's own error unless the call site names another), and so do the beat file, the stop notice at close() and the stream's end. The step it stopped at is the last step committed, or None when none was; step 0 is a step. `_stop` only sets values: nothing is written on the training thread. Scalar-only records pending at the stop are lost with the steps not yet handed to the writer (contract section 4.2). An optimizer hook is replaced by `_noop_hook` under the same key, which is safe while PyTorch iterates its hooks. `set_phase`, `tick` and `phase` check `_closed`, not `_closed_call`, so they stay live after a stop: the heartbeat still says what the process is doing. An explicit `record_replica_spread(group)` on a stopped session still enters the exchange and drops the result, and a failure there is swallowed: nothing is recorded any more, and a failed gather is as it would be without TensorQuill.

## Consequences

An explicit `record_replica_spread(group)` on a stopped rank still enters the exchange its peers enter, and a failure there never raises into training (held by test_tracker_and_gather_failures.py, SDK-22).

## Where

- sdk/src/tensorquill/capture.py
