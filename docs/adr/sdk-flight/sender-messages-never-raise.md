# What the sender says to the user never raises: warnings go through _say and every stderr line through _say_line

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Training never waits for the writer and capture never raises into training, also under `python -W error` (CLAUDE.md, sdk/README.md "Nothing raises once training runs"). A training job can run with stderr closed.

## Decision

Warnings from the sender are said with `_say`, never raised (lane Y6, XC3): under `python -W error` it logs instead. Every line the sender prints to stderr, in `close()` and on the stream thread, goes through one function, `_say_line`, which makes the text and prints it inside one `contextlib.suppress(Exception)`, because a closed stderr is not the close's failure, nor the stream's. It takes the text as a function, not a string, so that making the text (an error's `str()`, an index into the lines read) stays inside the guard, as it was when each of the twenty places had its own guard (until Dec 10, 2026). With `sys.stderr` None the line goes where `print` sends `file=None`, to `sys.stdout`.

## Consequences

Held by tests: test_sender_negative_key_lines.py (`test_saying_never_raises_with_stderr_closed`, `test_an_outage_with_stderr_closed_leaves_the_sender_retrying_and_close_returns`), test_sender_store_binding.py, test_metadata_failures_never_stop_training.py (XC3), test_sender_line_never_raises.py (`_say_line` with stderr closed or None, a text that cannot be made, warnings as errors, and a process under `-W error`).

## Where

- sdk/src/tensorquill/flight_sender.py
