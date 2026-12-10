# The probe runs after the step is committed, after every optimizer of the iteration has stepped, and its failure never costs the step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A probe runs a forward pass on a fixed batch at some steps (`probe_every`). Several optimizers can step in one iteration (a lead and followers). The capture hooks stay registered during the probe.

## Decision

The step is complete before the probe runs, so a failing probe loses only its own result, recorded against the step (`probe.error`), and never the step; the warning (`_warn`) only points at that record and cannot raise out of `optimizer.step()` under `python -W error`. When other optimizers step after the lead in this run, the probe waits until they have (`_probe_owed`, `_run_owed_probe`), so it reads the model as the whole step left it; an owed probe runs before its step leaves the ring at a flush, and a held step stays, so its probe waits (blocking and pinned paths alike). With the cross-rank compare on, the probe batch's signature (`input_signature`) is read on the host before the probe runs. The probe runs after this step's statistics are in the ring; the capture hooks fire during the probe's forward pass too, so their buffers are zeroed again afterwards (with their autograd versions put back). A failed probe writes a `replica_probe` holding only the group and the error, with no block: what the forward reached before it raised is never written, so this rank reads as missing at the step, with why, and never as equal.

## Consequences

A probe failure is visible in the record and in the compare as missing, never as a false agreement.

## Where

- sdk/src/tensorquill/capture.py
