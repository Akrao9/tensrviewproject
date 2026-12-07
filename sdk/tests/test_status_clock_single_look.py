"""A reader that looks once at a server's status whose time disagrees with its own clock (`evidence.read_status_once`).

A status's age is this reader's clock less the server's `written_at_ms`. Before Dec 1, 2026 a reader whose clock was
ahead of the server's by more than twice the refresh period called a live status old (`status_old`, the run state
unknown), as a reader 10 minutes ahead under libfaketime (`FAKETIME=+10m`, `DONT_FAKE_MONOTONIC=1`) did of a live
run; a reader behind the server's clock called a dead server's status current. The watcher settles it over its polls
(`test_status_age_tracker.py`); a single look (`all_ranks_evidence`, the command line without --watch, `runs`,
`compare`, the MCP server) now watches the file a moment when the status looks off by its clock either way, at most
`STATUS_RECHECK_SECONDS`, and only when the status's refresh period lets it decide within that: a new
`written_at_ms` is a live server whose clock disagrees with this reader's, none is an old status. A status that
looks current is never waited for.

The reader's clock is injected: `evidence.time` is replaced by `_Clock`, whose wall clock is the server's plus an
offset and whose monotonic clock moves only when the reader sleeps; a server's write is a function run when a sleep
passes its time. So no test here waits, and the sleeps a reader made are counted.
"""

from __future__ import annotations

import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_all_ranks, evidence_status, evidence_summary, evidence_watch
from tensorquill import runs as runs_module

sys.path.insert(0, str(Path(__file__).parent))

from test_evidence_all_ranks_view import RUN, _status, _store  # noqa: E402

TEN_MINUTES, TWO_HOURS = 600.0, 7200.0


class _Clock:
    """This reader's clocks: the wall clock is the server's (the real one when made, moving with `monotonic`) plus
    `offset`; `monotonic` moves only in `sleep`, which runs each write in `writes` (monotonic time, function) that it
    passes. Anything else is the real `time` module's."""

    def __init__(self, offset: float, writes: list | None = None) -> None:
        self.base, self.offset, self.mono, self.slept = time.time(), offset, 0.0, []
        self.writes = sorted(writes or [], key=lambda w: w[0])

    def server(self) -> float:
        return self.base + self.mono

    def time(self) -> float:
        return self.server() + self.offset

    def monotonic(self) -> float:
        return self.mono

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.mono += seconds
        while self.writes and self.writes[0][0] <= self.mono:
            self.writes.pop(0)[1]()

    def __getattr__(self, name: str):
        return getattr(time, name)


@pytest.fixture(autouse=True)
def _fresh_memory():
    ev._STATUS_LOOKS.clear()
    yield
    ev._STATUS_LOOKS.clear()


def _run_folder(tmp_path: Path, clock: _Clock, refresh: float, age: float = 0.0) -> Path:
    """A run of one rank with a current report, under a status that claims a running server, written `age` seconds
    ago by the server's clock."""
    status = _status([0], refresh_seconds=refresh, written_at_ms=int((clock.server() - age) * 1000))
    return _store(tmp_path, [0], status)


def _rewrite(run: Path, clock: _Clock):
    """A server's write of the run's status: the same status, written now by the server's clock."""
    def write() -> None:
        path = run / "watchdog.json"
        status = json.loads(path.read_text())
        status["written_at_ms"] = int(clock.server() * 1000)
        path.write_text(json.dumps(status))
    return write


def _codes(evidence: dict) -> list[str]:
    return [r["code"] for r in evidence["run_state"]["reasons"]]


def _reason(evidence: dict, code: str) -> dict:
    return next(r for r in evidence["run_state"]["reasons"] if r["code"] == code)


def _cli(monkeypatch, *argv: str) -> str:
    monkeypatch.setattr(sys, "argv", ["tensorquill", *argv])
    out = io.StringIO()
    with redirect_stdout(out):
        ev.main()
    return out.getvalue()


# --- the all-ranks view: ahead, behind, dead, live -----------------------------------------------------------------


@pytest.mark.parametrize("offset", [TEN_MINUTES, TWO_HOURS, -TEN_MINUTES, -TWO_HOURS],
                         ids=["ahead 10 min", "ahead 2 h", "behind 10 min", "behind 2 h"])
def test_a_live_server_is_live_whatever_this_readers_clock(tmp_path, monkeypatch, offset):
    clock = _Clock(offset)
    run = _run_folder(tmp_path, clock, refresh=3.0)
    clock.writes = [(1.2, _rewrite(run, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert "status_old" not in _codes(view), view["run_state"]
    said = _reason(view, "clocks_disagree")
    assert said["state"] == "healthy" and view["run_state"]["state"] != "unknown"
    assert said["clock"]["found"] == "rewritten" and said["clock"]["reader_ahead_seconds"] == pytest.approx(offset, abs=1)
    assert f"about {abs(offset):.0f} s {'ahead of' if offset > 0 else 'behind'} the server's" in said["detail"]
    assert view["watchdog"]["status_clock"] == said["clock"] and "not_written_for_seconds" not in view["watchdog"]
    # It stopped watching at the write: 1.2 s into the look, polled every STATUS_RECHECK_POLL_SECONDS.
    assert 1.2 <= sum(clock.slept) <= 1.2 + ev.STATUS_RECHECK_POLL_SECONDS + 1e-9
    # The view's status is the one written last.
    assert view["watchdog"]["written_at_ms"] == json.loads((run / "watchdog.json").read_text())["written_at_ms"]


@pytest.mark.parametrize("offset", [TEN_MINUTES, TWO_HOURS, -TEN_MINUTES, -TWO_HOURS, 0.0],
                         ids=["ahead 10 min", "ahead 2 h", "behind 10 min", "behind 2 h", "clocks agree"])
def test_a_dead_server_is_old_whatever_this_readers_clock(tmp_path, monkeypatch, offset):
    """Its status was last written 300 s ago by the server's clock and never again. A reader 10 minutes or 2 hours
    behind reads that time ahead of its own (the mirror case): before, the status read current."""
    clock = _Clock(offset)
    run = _run_folder(tmp_path, clock, refresh=3.0, age=300.0)
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert view["run_state"]["state"] == "unknown" and "clocks_disagree" not in _codes(view)
    old = _reason(view, "status_old")
    bound = ev._recheck_seconds(3.0)
    assert old["clock"]["found"] == "not_rewritten" and old["clock"]["watched_seconds"] == pytest.approx(bound, abs=0.05)
    assert sum(clock.slept) == pytest.approx(bound)
    assert "was not written again in the" in old["detail"] and "nothing is watching the run for stalls" in old["detail"]
    ahead = offset + 300  # this reader's clock less the status's time, when it was read
    if ahead < 0:
        assert f"was written {-ahead:.0f} s ahead of this reader's clock, so the two clocks disagree" in old["detail"]
    else:  # the age when the look ended, after its wait
        assert f"was last written {ahead + bound:.0f} s ago by this reader's clock" in old["detail"]
    assert view["watchdog"]["not_written_for_seconds"] >= bound


def test_a_status_that_looks_current_is_never_waited_for(tmp_path, monkeypatch):
    clock = _Clock(0.0)
    run = _run_folder(tmp_path, clock, refresh=3.0, age=1.0)
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert clock.slept == [] and not {"status_old", "clocks_disagree"} & set(_codes(view))
    assert "status_clock" not in view["watchdog"]
    # A finished run, a stopped server, one with no refresh period: never watched, whatever their time.
    for change in ({"summary": "finished"}, {"summary": "server_stopped", "server_running": False},
                   {"refresh_seconds": None}, {"server_running": False}):
        status = json.loads((run / "watchdog.json").read_text())
        status.update(written_at_ms=int((clock.server() - 3600) * 1000), **change)
        (run / "watchdog.json").write_text(json.dumps(status))
        assert ev.read_status_once(run / "watchdog.json").__class__ is dict and clock.slept == [], change


@pytest.mark.parametrize("offset", [TEN_MINUTES, -TEN_MINUTES], ids=["ahead", "behind"])
def test_a_large_refresh_period_is_not_waited_for_and_says_what_is_known(tmp_path, monkeypatch, offset):
    """The server's default refresh period, 30 s, would need 45.25 s: not watched. Ahead, the status reads old by
    this reader's clock alone, as before, and says so; behind, the run reads degraded, as whether its server still
    runs cannot be told. The limit, recorded: a dead server's status read by a reader behind, under a refresh period
    this large, is not called old."""
    clock = _Clock(offset)
    run = _run_folder(tmp_path, clock, refresh=30.0, age=0.0)
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert clock.slept == []
    if offset > 0:
        old = _reason(view, "status_old")
        assert old["clock"]["found"] == "not_rechecked" and view["run_state"]["state"] == "unknown"
        assert "by that clock alone" in old["detail"] and "a reader whose clock is ahead of the server's reads the same" \
            in old["detail"] and "longer than a single look waits (5 s)" in old["detail"]
        assert "clocks_disagree" not in _codes(view)
    else:
        said = _reason(view, "clocks_disagree")
        assert said["state"] == "degraded" and view["run_state"]["state"] == "degraded" and "status_old" not in _codes(view)
        assert "600 s ahead of this reader's clock" in said["detail"] and "cannot be told" in said["detail"]


@pytest.mark.parametrize("refresh", [0.3, 1.0, 3.0, 3.1])
def test_small_refresh_periods_are_watched_within_the_bound(tmp_path, monkeypatch, refresh):
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=refresh)
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert _reason(view, "status_old")["clock"]["found"] == "not_rewritten"
    assert sum(clock.slept) == pytest.approx(ev._recheck_seconds(refresh)) and sum(clock.slept) <= ev.STATUS_RECHECK_SECONDS


def test_a_status_that_changes_between_two_reads_is_live_and_a_second_look_does_not_wait(tmp_path, monkeypatch):
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=1.0)
    clock.writes = [(0.5, _rewrite(run, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    assert _reason(ev.all_ranks_evidence(run), "clocks_disagree")["clock"]["found"] == "rewritten"
    waited = sum(clock.slept)
    # Another look in the same process (the MCP server's next call, compare's second read): no new wait.
    assert _reason(ev.all_ranks_evidence(run), "clocks_disagree")["clock"]["found"] == "rewritten"
    assert sum(clock.slept) == waited
    # Once it stops changing for longer than the server rewrites it, it is old, without the clock.
    clock.sleep(5.0)
    slept = sum(clock.slept)
    assert _reason(ev.all_ranks_evidence(run), "status_old")["clock"]["found"] == "not_rewritten"
    assert sum(clock.slept) == slept
    # A dead server seen unchanged once is not waited for again.
    other = _run_folder(tmp_path / "other", clock, refresh=1.0)
    ev.all_ranks_evidence(other)
    slept = sum(clock.slept)
    assert _reason(ev.all_ranks_evidence(other), "status_old")["clock"]["found"] == "not_rewritten"
    assert sum(clock.slept) == slept


@pytest.mark.parametrize("written", [True, False], ids=["written between", "not written"])
def test_two_looks_under_the_default_refresh_period_decide_without_a_wait(tmp_path, monkeypatch, written):
    """Under the server's default refresh period, 30 s, no look waits; a process that looks again (the MCP server's
    next call) decides from what it saw: written between two looks 40 s apart, live; not written in 50 s, longer
    than the server rewrites it (45.25 s), old."""
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=30.0)
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    first = ev.all_ranks_evidence(run)
    assert _reason(first, "status_old")["clock"]["found"] == "not_rechecked" and clock.slept == []
    clock.mono += 40.0 if written else 50.0  # time passes between the calls, outside any look
    if written:
        _rewrite(run, clock)()
    second = ev.all_ranks_evidence(run)
    assert clock.slept == []
    if written:
        assert "status_old" not in _codes(second) and _reason(second, "clocks_disagree")["clock"]["found"] == "rewritten"
    else:
        assert _reason(second, "status_old")["clock"]["found"] == "not_rewritten"


def test_a_listing_waits_within_its_budget(tmp_path, monkeypatch):
    clock = _Clock(TEN_MINUTES)
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    found = []
    with ev.status_wait_budget(2.0):
        for name in ("a", "b"):
            run = _run_folder(tmp_path / name, clock, refresh=1.0)
            found.append(_reason(ev.all_ranks_evidence(run), "status_old")["clock"])
    assert found[0]["found"] == "not_rewritten" and found[1]["found"] == "not_rechecked"
    assert "this listing may wait were spent" in found[1]["why"] and sum(clock.slept) <= 2.0


def test_a_file_that_goes_or_is_torn_while_watched_never_raises(tmp_path, monkeypatch):
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=1.0)
    path = run / "watchdog.json"
    clock.writes = [(0.3, lambda: path.write_text("{\"schema_version\": 1, \"ra")), (0.6, path.unlink)]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert _reason(view, "status_old")["clock"]["found"] == "not_rewritten"

    def broken(*_args):
        raise RuntimeError("boom")

    run2 = _run_folder(tmp_path / "2", clock, refresh=1.0)
    for module in (ev, evidence_status): monkeypatch.setattr(module, "_looked", broken)
    assert ev.read_status_once(run2 / "watchdog.json")["run_id"] == RUN  # the status as read, with no clock
    assert ev.read_status_once(tmp_path / "nothing.json") is None and ev.read_status_once(None) is None


def test_a_plain_status_reads_as_it_did(tmp_path, monkeypatch):
    """`_status_age` and `run_state` of a status not read by a single look are what they were."""
    clock = _Clock(TEN_MINUTES)
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    status = _status([0], refresh_seconds=3.0, written_at_ms=int(clock.server() * 1000))
    assert ev._status_age(status) == pytest.approx(TEN_MINUTES, abs=1)
    found = ev.run_state(incidents=[], steps_judged=True, status=status, status_age=ev._status_age(status))
    assert _reason({"run_state": found}, "status_old") == {
        "state": "unknown", "code": "status_old",
        "detail": "the server's status was last written 600 s ago: nothing is watching the run for stalls"}


# --- every reader: the command line's --rank all and one file, runs, compare, the MCP server ------------------------


def test_the_command_line_all_ranks_view(tmp_path, monkeypatch):
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=1.0)
    clock.writes = [(0.4, _rewrite(run, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    out = _cli(monkeypatch, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    written = json.loads((tmp_path / "all.json").read_text())
    assert "status_old" not in _codes(written) and _reason(written, "clocks_disagree")["state"] == "healthy"
    assert "this reader's clock is about 600 s ahead of the server's" in out and "last written" not in out, out
    # Dead: old, said on the line, and the summary's line says it was not written again.
    ev._STATUS_LOOKS.clear()
    dead = _run_folder(tmp_path / "dead", clock, refresh=1.0)
    out = _cli(monkeypatch, str(dead), "--rank", "all", "-o", str(tmp_path / "dead.json"))
    assert "Run state: unknown" in out and "was not written again in the" in out, out


def test_the_command_line_one_rank_file(tmp_path, monkeypatch):
    from test_run_state import records

    clock = _Clock(TEN_MINUTES)
    folder = tmp_path / "records"  # a folder of records files with the server's status beside them
    folder.mkdir()
    (folder / "r.rank0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records()))
    status = {"schema_version": 1, "run_id": "r", "summary": "active", "server_running": True, "refresh_seconds": 1.0,
              "written_at_ms": int(clock.server() * 1000), "ranks": [{"rank": 0, "state": "active"}],
              "missing_ranks": [], "incidents": []}
    (folder / "watchdog.json").write_text(json.dumps(status))
    clock.writes = [(0.4, _rewrite(folder, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    out = _cli(monkeypatch, str(folder), "-o", str(tmp_path / "e.json"))
    written = json.loads((tmp_path / "e.json").read_text())
    assert "status_old" not in _codes(written) and written["watchdog"]["status_clock"]["found"] == "rewritten"
    assert "last written" not in out and "about 600 s ahead of the server's" in out, out


def test_runs_text_and_json(tmp_path, monkeypatch):
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=1.0)
    clock.writes = [(0.4, _rewrite(run, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    [row] = runs_module.list_runs(run.parent.parent)
    assert row["status_clock"]["found"] == "rewritten" and row["status_clock"]["code"] == "clocks_disagree"
    assert row["run_state"] != "unknown"
    text = runs_module.listing_text([row], run.parent.parent)
    assert f"{RUN}: the server's status was written again" in text and "600 s ahead" in text, text
    # A dead server: the row says what was found, under the listing's budget.
    ev._STATUS_LOOKS.clear()
    dead = _run_folder(tmp_path / "dead", clock, refresh=1.0)
    [row] = runs_module.list_runs(dead.parent.parent)
    assert row["status_clock"]["code"] == "status_old" and row["status_clock"]["found"] == "not_rewritten"
    assert row["run_state"] == "unknown"


def test_compare(tmp_path, monkeypatch):
    from tensorquill import compare

    clock = _Clock(TEN_MINUTES)
    first = _run_folder(tmp_path / "a", clock, refresh=1.0)
    second = _run_folder(tmp_path / "b", clock, refresh=1.0)
    # The second run's status is first read once the first's look has ended, 0.4 s in.
    clock.writes = [(0.4, _rewrite(first, clock)), (0.8, _rewrite(second, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    result = compare.compare_runs(first, second)
    assert [run["run_state"] for run in result["runs"]] == ["healthy", "healthy"], result["summary"]
    assert [run["status_clock"]["found"] for run in result["runs"]] == ["rewritten", "rewritten"]
    assert result["summary"].count("this reader's clock is about 600 s ahead of the server's") == 2, result["summary"]


def test_the_mcp_server(tmp_path, monkeypatch):
    from tensorquill import mcp_server

    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=1.0)
    clock.writes = [(0.4, _rewrite(run, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})
    text = json.dumps(answer)
    assert "status_old" not in text and "clocks_disagree" in text, text[:3000]
    assert sum(clock.slept) <= ev.STATUS_RECHECK_SECONDS


# --- a real server, read by a reader whose clock is 10 minutes ahead ---------------------------------------------------


class _Skewed:
    """The real `time` module but for a wall clock `offset` seconds ahead, as libfaketime's `FAKETIME=+10m` with
    `DONT_FAKE_MONOTONIC=1` gives a process."""

    def __init__(self, offset: float) -> None:
        self.offset = offset

    def time(self) -> float:
        return time.time() + self.offset

    def __getattr__(self, name: str):
        return getattr(time, name)


def test_a_real_server_read_by_a_reader_ten_minutes_ahead(tmp_path, monkeypatch):
    """The server rewrites the status every 0.6 s (`--watchdog-seconds 0.2`): live, the view reads the clocks'
    disagreement and no `status_old`; killed, it reads `status_old` after watching the file 1.15 s."""
    from test_run_state import _server
    from test_server_reports import QUICK_STATUS

    twa = _server()
    run = twa.Run(tmp_path, *twa.FAST, *QUICK_STATUS)
    sender = run.keep_open(0, twa.steady(60))
    try:
        for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
            monkeypatch.setattr(module, "time", _Skewed(TEN_MINUTES))
        view = ev.all_ranks_evidence(run.folder)
        assert "status_old" not in _codes(view), view["run_state"]
        said = _reason(view, "clocks_disagree")
        assert said["clock"]["found"] == "rewritten" and said["clock"]["reader_ahead_seconds"] == pytest.approx(600, abs=2)
        run.server.kill()  # no clean stop: the status claims a running server and is not written again
        time.sleep(2.5)
        view = ev.all_ranks_evidence(run.folder)
        old = _reason(view, "status_old")
        assert old["clock"]["found"] == "not_rewritten" and view["run_state"]["state"] == "unknown"
    finally:
        sender.close()


# --- what a rewrite says when there is no offset to say, and a stop while watched -------------------------------------


def _write(run: Path, **change):
    def write() -> None:
        path = run / "watchdog.json"
        status = json.loads(path.read_text())
        status.update(change)
        path.write_text(json.dumps(status))
    return write


def test_a_status_merely_late_and_written_again_says_so_and_not_that_the_clocks_disagree(tmp_path, monkeypatch):
    """The clocks agree; the status was 10 s old (past twice its 3 s refresh period) and is written again 1.2 s into
    the look: late, not a clock 0 s off."""
    clock = _Clock(0.0)
    run = _run_folder(tmp_path, clock, refresh=3.0, age=10.0)
    clock.writes = [(1.2, _rewrite(run, clock))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert not {"clocks_disagree", "status_old"} & set(_codes(view)), view["run_state"]
    said = _reason(view, "status_rewritten")
    assert said["state"] == "healthy" and said["clock"]["how"] == "late"
    assert "was late" in said["detail"] and "writing it again" in said["detail"] and "ahead" not in said["detail"]
    assert "about 0 s" not in json.dumps(view)
    assert "was late" in ev.run_state_line(view)


def test_a_server_that_stops_cleanly_while_watched_reads_stopped_and_nothing_of_the_clocks(tmp_path, monkeypatch):
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=1.0)
    clock.writes = [(0.4, lambda: _write(run, summary="server_stopped", server_running=False,
                                         written_at_ms=int(clock.server() * 1000))())]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert "server_stopped" in _codes(view) and view["run_state"]["state"] == "unknown"
    assert not {"clocks_disagree", "status_rewritten", "status_old"} & set(_codes(view)), view["run_state"]
    assert "writing it" not in json.dumps(view) and "status_clock" not in view["watchdog"]
    assert sum(clock.slept) < 0.6  # it stopped watching at the write


def test_a_rewrite_whose_time_went_back_says_that_and_no_offset(tmp_path, monkeypatch):
    clock = _Clock(TEN_MINUTES)
    run = _run_folder(tmp_path, clock, refresh=1.0)
    before = json.loads((run / "watchdog.json").read_text())["written_at_ms"]
    clock.writes = [(0.4, _write(run, written_at_ms=before - 60_000))]
    for module in (ev, evidence_status, evidence_all_ranks, evidence_watch, evidence_summary):
        monkeypatch.setattr(module, "time", clock)
    view = ev.all_ranks_evidence(run)
    assert not {"clocks_disagree", "status_old"} & set(_codes(view)), view["run_state"]
    said = _reason(view, "status_rewritten")
    assert said["clock"]["how"] == "time_went_back" and said["clock"]["reader_ahead_seconds"] is None
    assert said["clock"]["written_at_ms_before"] == before
    assert "went back" in said["detail"] and "about" not in said["detail"]
    # The same through a second look that saw the change, with no new wait.
    slept = sum(clock.slept)
    again = ev.all_ranks_evidence(run)
    assert _reason(again, "status_rewritten")["clock"]["how"] == "time_went_back" and sum(clock.slept) == slept
