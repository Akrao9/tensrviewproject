"""The helper `_said.nothing_said`: what an error filter alone cannot see.

Under `warnings.simplefilter("error")` TensorQuill logs what it would warn (`manifest._say`,
`capture._warn`, `tracker._say`), so a "no warning" test written with the filter alone passes
whether or not the message was said. The helper fails such a block. Tests only.
"""

from __future__ import annotations

import threading
import warnings

import pytest

from _said import nothing_said
from tensorquill import capture, manifest, tracker


@pytest.mark.parametrize("say", [manifest._say, capture._warn, tracker._say], ids=["manifest", "capture", "tracker"])
def test_a_message_said_under_an_error_filter_is_not_seen_by_the_filter_alone(say):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        say("TensorQuill says something")  # logged, not raised: the filter alone sees nothing


@pytest.mark.parametrize("say", [manifest._say, capture._warn, tracker._say], ids=["manifest", "capture", "tracker"])
def test_nothing_said_fails_a_block_that_says_one(say):
    with pytest.raises(AssertionError, match="TensorQuill says something"):
        with nothing_said():
            say("TensorQuill says something")


def test_nothing_said_sees_a_line_logged_on_another_thread():
    with pytest.raises(AssertionError, match="from the writer"):
        with nothing_said():
            thread = threading.Thread(target=manifest._say, args=("from the writer",))
            thread.start()
            thread.join()


def test_nothing_said_still_raises_a_warning_and_passes_a_quiet_block():
    with pytest.raises(RuntimeWarning):
        with nothing_said():
            warnings.warn("raised", RuntimeWarning)
    with nothing_said() as lines:
        pass
    assert lines == []
