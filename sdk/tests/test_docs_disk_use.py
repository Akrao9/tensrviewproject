"""The disk settings: `init` takes the compression, free-space reserve and capture settings, the reserve is 1 GiB by
default, and no setting deletes records or parts.
"""

from __future__ import annotations

import inspect
import re

import tensorquill
from tensorquill import capture, sink


def test_init_has_the_disk_settings_and_none_that_deletes_records():
    parameters = inspect.signature(tensorquill.init).parameters
    assert {"compress", "min_free_bytes", "capture"} <= set(parameters)
    assert sink.COMPRESS_ENV == "TENSORQUILL_COMPRESS"
    assert capture.DEFAULT_MIN_FREE_BYTES == 1 << 30
    # No setting deletes records or parts: none of init's parameters is one.
    assert not [name for name in parameters if re.search(r"retention|retain|keep_last|max_files|cleanup", name)]
