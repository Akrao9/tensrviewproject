# What the server's run state counts beyond the judge's per-rank reports

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The run state must match Python's `run_state`. The judge PUTs a cross-rank `replica` object (contract 5) and the activation compare (`activation_compare.py`) under `replica.probe`. Folder ranks whose liveness cannot be judged (section 5.4 of the folder route's page) cannot have the stall kinds checked.

## Decision

A `replica_drift` with `source: "replica"` in the status's `replica` object is counted as a finding about the run; one with `source: "replica_spread"` is not counted there, since the per-rank rule raises it in that rank's report, already counted. `replica_activation_mismatch` incidents in `replica.probe.incidents` are counted; what the compare kept as evidence only (a difference on a GPU, or with a probe batch that was not read) and what it withheld under `not_raised` are not incidents. The probe's `not_checked` check (a GPU run, a probe batch not read, ranks whose buffers differ) is counted as a rank's is, so the run reads degraded where Python's does. Folder ranks with `liveness: not_checked` make the run degraded with a reason naming the kinds and why.

## Consequences

The comment said the server raised replica_drift from the ranks' observations; that is history: today the judge writes source-replica entries (sdk/src/tensorquill/judge.py:803) and no server code does.

## Where

- server/src/watchdog/run_state.rs
