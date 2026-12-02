"""`nothing_said()`: warnings as errors, and no warning line on the `tensorquill` logger either.

Under a filter that makes a warning an error (`python -W error`), TensorQuill does not raise what it
would warn: `manifest._say` (which `sink.py` and `flight.py` use), `capture._warn` and `tracker._say`
log the message on the `tensorquill` logger instead, and training goes on. So a test that shows "no
warning" with `warnings.simplefilter("error")` alone cannot see a message said that way. Inside
`nothing_said()` a warning still raises, as under that filter, and a block that logs a line of
WARNING or above on the `tensorquill` logger, from any thread, fails the test when it ends.
"""

from __future__ import annotations

import contextlib
import logging
import warnings
from typing import Iterator


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@contextlib.contextmanager
def nothing_said(category: type[Warning] = Warning) -> Iterator[list[str]]:
    """`warnings.simplefilter("error", category)` for the block, and no line logged on the
    `tensorquill` logger at WARNING or above while it runs (checked when it ends without raising)."""
    logger = logging.getLogger("tensorquill")
    lines = _Lines()
    level = logger.level
    if logger.getEffectiveLevel() > logging.WARNING:
        logger.setLevel(logging.WARNING)
    logger.addHandler(lines)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", category)
            yield lines.lines
    finally:
        logger.removeHandler(lines)
        logger.setLevel(level)
    assert lines.lines == [], f"said on the tensorquill logger under an error filter: {lines.lines}"
