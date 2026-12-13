# A Flight Recorder dump with no recording is no evidence, and a rank without a usable dump is unknown

Status: accepted. Recorded Dec 13, 2026.

## Context

Some NCCL builds return a valid pickle with no recording at all: on PyTorch 2.15.0, where "nccl" can resolve to
the nccl2 backend with a recorder of its own, the legacy call `_dump_nccl_trace()` gave a dump with no entry and
no process group on both ranks while rank 0 sat inside a hung `all_reduce` (two L40S, Dec 13, 2026). Read as
they stood, two such dumps gave `collective_hang` checked with no incident. With some ranks' dumps absent,
PyTorch's analyzer can also return no missing rank for a collective that a rank skipped, which read as "every
rank entered".

## Decision

- When no dump holds an entry, or the analyzer finds no collective, `analyze_flight_recorder` raises "no usable
  Flight Recorder collectives": the collective checks read unavailable and the run degraded.
- A blank dump (no entry and no process group) beside a usable one is dropped before the analysis, exactly as if
  its file were missing: the hang the usable dump shows is still raised.
- `missing_ranks` names only ranks that have a dump: only a trace can establish that a rank did not enter.
  `all_ranks_entered` is false when a dumped rank is missing, null when an expected rank has no usable dump, and
  true otherwise. The incident's sentence then says that without that rank's dump, whether every rank entered is
  unknown.
- The hang example asks each rank's active recorder for its dump by default (`on-request`), the nccl2 recorder
  included; PyTorch's own dump on timeout stays as its other mode.

## Consequences

A hang is never read as healthy from dumps that recorded nothing, and a rank is never said to have entered a
collective on the strength of a file it did not write. On the same two cards the on-request arm names the rank
that skipped, and the on-timeout arm, where the skipping rank wrote no dump, raises the hang with attribution
unknown (the example exits 3, not proven). A valid dump beside a blank one is held by
sdk/tests/test_diagnosis_harnesses.py and has not been produced on GPUs.

## Where

- sdk/src/tensorquill/collectives.py
- sdk/src/tensorquill/evidence_summary.py
- sdk/examples/flight_recorder_hang_check.py
- sdk/tests/test_diagnosis_harnesses.py
