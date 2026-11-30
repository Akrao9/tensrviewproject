"""Lane AR-3 (Nov 26 and 27, 2026): the integers `data_checks._int` and `evidence.head_logit_trends` read are
read only within int64.

The author, Nov 27, 2026: "bound Python's `data_checks._int` at int64, as its sibling `_count` already is. No
capture writes such a number." With it the same bound on `overflow_positions` in `evidence.head_logit_trends`.
Held here: `_int` reads a whole number that is an int64 and nothing else, and `head_logit_trends` reads
`overflow_positions` from 1 to `2**63 - 1` alone.

Until Nov 30, 2026 this file also held the two detector engines to the same verdict on an integer too large for
a float inside a JSON column, and on each integer a rule reads at the ends of int64; those comparisons went with
the Rust detectors. What the Python detectors give on the same records is held by
`test_integers_past_int64_in_records.py`. Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

from typing import Any

import pytest

from tensorquill.data_checks import _int
from tensorquill.evidence import head_logit_trends

BIG = 10**400
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)


@pytest.mark.parametrize(("value", "read"), [
    (0, 0), (INT64_MAX, INT64_MAX), (INT64_MIN, INT64_MIN), (2**63, None), (INT64_MIN - 1, None),
    (2**64, None), (BIG, None), (-BIG, None), (True, None), (1.0, None), ("3", None), (None, None)],
    ids=["0", "2**63 - 1", "-(2**63)", "2**63", "-(2**63) - 1", "2**64", "10**400", "-10**400", "True", "1.0",
         "text", "None"])
def test_int_reads_a_whole_number_that_is_an_int64(value, read):
    assert _int(value) == read
    assert _int(value) is None or type(_int(value)) is int


def _head(n: Any) -> list[dict[str, Any]]:
    return [{"step": 3, "probe": {"head": {"mean": 1.0, "overflow_positions": n}}}]


@pytest.mark.parametrize("n", [1, INT64_MAX], ids=["1", "2**63 - 1"])
def test_head_trends_read_overflow_positions_within_int64(n):
    assert head_logit_trends(_head(n))["overflow_positions"] == {
        "probes": 1, "positions": n, "most": n, "first_step": 3, "latest_step": 3}


@pytest.mark.parametrize("n", [0, -1, 2**63, 2**64 - 1, 2**64, BIG, True, 2.0],
                         ids=["0", "-1", "2**63", "2**64 - 1", "2**64", "10**400", "True", "2.0"])
def test_head_trends_read_no_overflow_positions_outside_int64(n):
    assert "overflow_positions" not in head_logit_trends(_head(n))
