"""The watcher's tracker of the server's status (`evidence._StatusAgeTracker`) flags a status that stops changing after
twice its refresh period by its own monotonic timer, whatever its `written_at_ms` holds. Whether the status changed is
told by the value as it is, compared for equality; only the wall-clock age said on the first polls needs a time
(`evidence.status_time_ms`). The change of Nov 30, 2026 that gave no age to a time that is no time (Infinity, 1e300,
a day ahead, before 2000) also made the tracker never flag a dead server whose status held one; b2cb4ea's tracker
(`_B2CB4EA`, kept here as it was) flagged it. A seeded sample of 5,000 statuses is held to b2cb4ea's tracker: the
same on every poll where the status's time is a time, and the same after twice the refresh period for every value
that tracker did not raise on, but NaN, which b2cb4ea's tracker never flagged (a NaN is not equal to itself, so the
status looked changed at every poll) and which is flagged now. Also: `run_end_line` gives no time for a
`closed_at` that is no time, where 1e300 raised OverflowError.
"""

from __future__ import annotations

import math
import random
import time

import pytest

from tensorquill import evidence as ev


class _B2CB4EA:
    """`_StatusAgeTracker` and `_status_age` as at b2cb4ea."""

    def __init__(self) -> None:
        self._written = None
        self._seen_at = None
        self._observed_live = False

    @staticmethod
    def status_age(status):
        written, refresh = (status or {}).get("written_at_ms"), (status or {}).get("refresh_seconds")
        if not status or status.get("server_running") is not True or not isinstance(written, (int, float)):
            return None
        if status.get("summary") == "finished" or not isinstance(refresh, (int, float)) or refresh <= 0:
            return None
        age = time.time() - written / 1000.0
        return age if age > ev.STATUS_STALE_FACTOR * refresh else None

    def check(self, status):
        if not status:
            return None
        written, refresh = status.get("written_at_ms"), status.get("refresh_seconds")
        if (status.get("server_running") is not True or status.get("summary") == "finished"
                or not isinstance(written, (int, float)) or not isinstance(refresh, (int, float)) or refresh <= 0):
            self._written = None
            self._seen_at = None
            self._observed_live = False
            return None
        now = time.monotonic()
        if self._written is None:
            self._written, self._seen_at, self._observed_live = written, now, False
        elif written != self._written:
            self._written, self._seen_at, self._observed_live = written, now, True
        mono_age = now - self._seen_at
        stale_after = ev.STATUS_STALE_FACTOR * refresh
        if self._observed_live:
            return mono_age if mono_age > stale_after else None
        if mono_age > stale_after:
            return mono_age
        return self.status_age(status)


class _Clock:
    def __init__(self, monkeypatch) -> None:
        self.now = 1_000.0
        monkeypatch.setattr(time, "monotonic", lambda: self.now)


def _status(written, refresh=3.0, running=True, summary="active") -> dict:
    return {"server_running": running, "summary": summary, "written_at_ms": written, "refresh_seconds": refresh}


def _no_times() -> dict:
    now_ms = time.time() * 1000
    return {"Infinity": math.inf, "1e300": 1e300, "a day and an hour ahead": now_ms + 90_000_000,
            "a year ahead": now_ms + 365 * 86_400_000, "before 2000": 946_684_799_000, "1999 as seconds": 9e11,
            "NaN": math.nan, "an integer of 400 digits": 10**400}


@pytest.mark.parametrize("name", list(_no_times()))
def test_a_status_whose_time_is_no_time_is_old_after_twice_its_refresh(monkeypatch, name):
    clock = _Clock(monkeypatch)
    status = _status(_no_times()[name])
    assert ev.status_time_ms(status["written_at_ms"]) is None
    tracker = ev._StatusAgeTracker()
    assert tracker.check(status) is None  # no wall-clock age for a time that is no time
    clock.now += 5.0
    assert tracker.check(dict(status)) is None  # unchanged for less than twice the 3 s refresh
    clock.now += 2.0
    assert tracker.check(dict(status)) == pytest.approx(7.0)
    # A new time, however odd, is a change: the timer starts again.
    status["written_at_ms"] = 1e301 if name != "1e300" else 2e300
    assert tracker.check(status) is None


def test_a_status_that_changes_is_never_old():
    tracker = ev._StatusAgeTracker()
    now_ms = time.time() * 1000
    for at in range(20):
        assert tracker.check(_status(now_ms + at * 1000)) is None


def _sample(rng: random.Random) -> dict:
    now_ms = time.time() * 1000
    written = rng.choice([now_ms, now_ms - 1_000, now_ms - 3_600_000, 0, -1, True, False, "x", None, 1e300, math.inf,
                          -math.inf, now_ms + 365 * 86_400_000, 946_684_799_000, math.nan, 10**400, 12345])
    refresh = rng.choice([3.0, 0.3, 30, 0, -1, True, "x", None, math.nan, 1e300, 10**400])
    return _status(written, refresh, running=rng.choice([True, True, True, False, None]),
                   summary=rng.choice(["active", "active", "stalled", "finished", "server_stopped"]))


def test_a_seeded_sample_of_5000_statuses_is_flagged_as_b2cb4ea_flagged_it(monkeypatch):
    """Each status polled three times (at first, a second later and 10,000 s later), by b2cb4ea's tracker and this
    one. Compared: every poll where the status's time is a time, and the last poll for any other value where the
    tracker's own timer decides (twice the refresh period under 10,000 s); no difference. Not compared: NaN's polls
    (b2cb4ea's never flagged it, this one does after twice the refresh); the statuses b2cb4ea's raised on; and those
    whose timer cannot decide, which agree but where b2cb4ea gave a wall-clock age to a time that is no time
    (-Infinity), the change of Nov 30 on purpose. The counts, seed 20261201: `COUNTS`."""
    clock = _Clock(monkeypatch)
    rng = random.Random(20261201)
    counts = dict.fromkeys(("compared", "nan_polls", "raised_before", "undecided_agree", "undecided_differ"), 0)
    differences = []
    for _ in range(5_000):
        status = _sample(rng)
        old, new = _B2CB4EA(), ev._StatusAgeTracker()
        results = []
        for at in (0.0, 1.0, 10_000.0):
            clock.now = 1_000.0 + at
            try:
                before = old.check(dict(status))
            except OverflowError:
                before = OverflowError
            results.append((before, new.check(dict(status))))
        if any(before is OverflowError for before, _ in results):
            counts["raised_before"] += 1
            assert all(now is None or isinstance(now, float) for _, now in results)
            continue

        def differ(pair) -> bool:
            before, now = pair
            return (before is None) != (now is None) or (before is not None and abs(before - now) > 1.0)

        written = status["written_at_ms"]
        refresh = ev._refresh_seconds(status["refresh_seconds"])
        timed = refresh is not None and refresh > 0 and ev.STATUS_STALE_FACTOR * refresh < 10_000.0
        if ev.status_time_ms(written) is None and not timed:
            if any(differ(pair) for pair in results):
                counts["undecided_differ"] += 1
                assert written == -math.inf and all(now is None for _, now in results), status
            else:
                counts["undecided_agree"] += 1
            continue
        for pair in (results if ev.status_time_ms(written) is not None else results[-1:]):
            if isinstance(written, float) and math.isnan(written):
                counts["nan_polls"] += 1
                continue
            counts["compared"] += 1
            if differ(pair):
                differences.append((status, pair))
    assert differences == [], differences[:5]
    assert counts == COUNTS, counts


COUNTS = {"compared": 3_862, "nan_polls": 102, "raised_before": 233, "undecided_agree": 2_468, "undecided_differ": 11}


@pytest.mark.parametrize("closed_at", [1e300, math.inf, math.nan, 10**400, -1, 0, True, "x"])
def test_the_end_line_gives_no_time_for_a_closed_at_that_is_no_time(closed_at):
    line = ev.run_end_line({"run_end": {"state": "closed", "closed_at": closed_at}})
    assert line == "Run end: the session closed the file."
    sane = ev.run_end_line({"run_end": {"state": "closed", "closed_at": time.time() - 60}})
    assert sane.startswith("Run end: the session closed the file at ")
