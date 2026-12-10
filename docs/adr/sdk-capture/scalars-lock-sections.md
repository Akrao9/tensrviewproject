# Every section that moves or takes logged values does so under the scalars lock, and keeps its take in a local `locked` that starts at None

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`log` may be called on another thread than the one ending steps. The scalars lock (`_take`, `_give`) guards the pending values, the ring's scalars, the step count and the scalar-only records. `_section_holds` heals a lock left taken by an exception raised into its owner thread, by looking for frames of this module whose local `locked` is None or True. AUDIT A-6 is the finding that `_log_at` appends under the lock.

## Decision

In `_commit`, the step's logged values move to the ring and the step is counted in one operation under the scalars lock (`_write_scalars`), so a `log` on another thread writes wholly before it, on this step, or wholly after, on the next, and the mirror's marks, named by the count, change with the row. `_take_back_step` sets back the ring's scalars, the count and the pending values under the same lock, together, for a `log` on another thread. `_gather_scalar_records` and `_put` take the scalar-only records under the lock because `_log_at` appends under it (AUDIT A-6). Each of these sections writes `locked = None` before `locked = self._take()`: a section that holds (`_section_holds`) runs from its start until its take is stored, and the None marks that window.

## Consequences

Starting `locked` at False instead lets a handler that logged between a section's take and the storing of it give the section's lock back, so the section writes without it (measured in `_section_holds`'s docstring: about 0.3% of real signals with a logging handler, none with the None start). Every taker must be a function of this module that keeps its take in `locked` (held by test_scalar_mirror_threads_r3.py).

## Where

- sdk/src/tensorquill/capture.py
