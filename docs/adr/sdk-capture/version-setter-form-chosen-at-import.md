# The form of the private version setter is chosen once at import, with no tensor

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

SIG-26: on PyTorch 2.6 the tuple form of `_unsafe_set_version_counter` was tried first at every step with hooked buffers. A call in the wrong form raises a TypeError whose text prints each tensor given (`Tensor.__repr__` runs inside the C call), and an exception raised while it prints, such as the SystemExit of a job's SIGTERM handler, is lost there.

## Decision

`_VERSION_SETTER_TAKES_SEQUENCES` is decided at import by calling the setter with two empty tuples.

## Consequences

No step ever calls the wrong form. sdk/tests/test_capture_never_raises.py holds SIG-26 (wave AO, lane AO-1).

## Where

- sdk/src/tensorquill/capture_stats.py
