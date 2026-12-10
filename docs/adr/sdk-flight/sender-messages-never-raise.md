# What the sender says to the user never raises: warnings go through _say and every stderr print is guarded

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Training never waits for the writer and capture never raises into training, also under `python -W error` (CLAUDE.md, sdk/README.md "Nothing raises once training runs"). A training job can run with stderr closed.

## Decision

Warnings from the sender are said with `_say`, never raised (lane Y6, XC3): under `python -W error` it logs instead. Every `print(..., file=sys.stderr)` in `close()` and on the stream thread is wrapped (`contextlib.suppress(Exception)` or try/except) because a closed stderr is not the close's failure, nor the stream's.

## Consequences

Held by tests: test_sender_negative_key_lines.py (`test_saying_never_raises_with_stderr_closed`, `test_an_outage_with_stderr_closed_leaves_the_sender_retrying_and_close_returns`), test_sender_store_binding.py, test_metadata_failures_never_stop_training.py (XC3).

## Where

- sdk/src/tensorquill/flight_sender.py
