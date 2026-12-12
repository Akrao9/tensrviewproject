"""What the watchers count as a change, and what they leave quiet (Dec 11, 2026).

A watcher writes the evidence file again only when what it read changed. One rank's watcher told
one report from another by its state, attempt, last step, steps and rebuilds, and the all-ranks
watcher by the same, so a report whose thresholds or incidents changed with none of those (a
`starve_window` from 50 to 1,000, an incident added at the same last step) left the file, the
`on_update` callback and the trigger on the earlier report. The status's counts of rows the server
did not store (`dropped_rows`, `refused_batches`, `rows_not_newer`) and a rank's capture stop were
not part of the one-rank watcher's key either, and a complete line that is not JSON appended to a
local records file left `lines_left_out` as it was, where a single look counts it.

A report is now told by the SHA-256 of its text (`read_server_report`'s `revision`), a status by
what each rank's entry says of rows not stored and of a stop as well, and a local file by the lines
left out as well. A status rewritten with nothing new but its clocks (a heartbeat) still writes
nothing, and inside the wait for a lagging report only a change a reader must see at once is
written: a stall, a missing rank, a count of rows not stored, a stop.

Each case is held three ways: the file's content against a direct build of the same sources, the
number of `on_update` calls, and the trigger's command, run once for an incident however many
writes follow.
"""

from __future__ import annotations

import json
import shlex
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_all_ranks, evidence_rank, evidence_records, evidence_status, evidence_watch
from tensorquill.trigger import Trigger
from test_report_wait import hand_run, write_status

WATCHDOG_READERS = (ev, evidence_status, evidence_rank, evidence_watch, evidence_all_ranks)


@pytest.fixture(autouse=True)
def parts_are_never_read(monkeypatch):
    def refuse(path):
        raise AssertionError(f"a watcher with a current report read {path}")

    for module in (ev, evidence_records, evidence_status, evidence_all_ranks):
        monkeypatch.setattr(module, "_read_part", refuse)


def edit_json(path: Path, change) -> None:
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def wider_window(folder: Path, rank: int = 0) -> None:
    edit_json(folder / f"rank={rank}" / "incidents.json", lambda r: r["thresholds"].update(starve_window=1000))


def spike_at_last_step(folder: Path, rank: int = 0) -> None:
    edit_json(folder / f"rank={rank}" / "incidents.json",
              lambda r: r.update(incidents=[{"kind": "non_finite", "step": 59, "tensor": "loss"}]))


def ranks_entry(folder: Path, rank: int, **said) -> None:
    edit_json(folder / "watchdog.json", lambda s: s["ranks"][rank].update(said))


def heartbeat(folder: Path) -> None:
    """The status written again with nothing new but its clocks, as the server rewrites it: a stopped
    rank's `capture_stopped.seconds` grows with the rest."""
    def beat(status):
        status["written_at_ms"] += 2_000
        for entry in status["ranks"]:
            entry["heartbeat_age_seconds"] += 1.0
            entry["seconds_since_progress"] += 0.25
            if isinstance(entry.get("capture_stopped"), dict):
                entry["capture_stopped"]["seconds"] += 2

    edit_json(folder / "watchdog.json", beat)


def same_report_written_again(folder: Path, rank: int = 0) -> None:
    path = folder / f"rank={rank}" / "incidents.json"
    path.write_text(path.read_text())


def watch_with_changes(monkeypatch, target: Path, out: Path, changes: dict[int, object], polls: int, **options):
    """`watch(target)` for `polls` looks, each change in `changes` made just before the look of its number
    (1 is the first); returns the evidence handed to `on_update` at each write, and the trigger's looks."""
    looks = 0
    real = ev.read_watchdog

    def between(path):
        nonlocal looks
        looks += 1
        if looks in changes:
            changes[looks]()
        return real(path)

    for module in WATCHDOG_READERS:
        if hasattr(module, "read_watchdog"):
            monkeypatch.setattr(module, "read_watchdog", between)
    written: list[dict] = []
    told: list[dict] = []

    class Recorder:
        def tick(self):
            pass

        def look(self, evidence, path, rank=None):
            told.append(evidence)

    trigger = options.pop("trigger", Recorder())
    ev.watch(target, out, interval=0.0, polls=polls, report_grace=options.pop("report_grace", 3600.0),
             on_update=lambda evidence, path: written.append(evidence), trigger=trigger, **options)
    return written, told


def direct(rank_folder: Path) -> dict:
    """The one-rank evidence of a report as it stands, built afresh from the files."""
    return evidence_status._report_evidence(rank_folder, ev.read_server_report(rank_folder),
                                            ev.read_watchdog(rank_folder.parent / "watchdog.json"))


ONE_RANK_CHANGES = {
    "report_thresholds": (wider_window, lambda e: (e["starve_window"], e["detection"]["thresholds"]["starve_window"])),
    "incident_at_the_same_last_step": (spike_at_last_step, lambda e: [(i["kind"], i["step"]) for i in e["incidents"]]),
    "dropped_rows": (lambda f: ranks_entry(f, 0, dropped_rows=3), lambda e: e["watchdog"].get("dropped_rows")),
    "refused_batches": (lambda f: ranks_entry(f, 0, refused_batches=2, refused_batch_keys={"step": 2}),
                        lambda e: e["watchdog"].get("refused_batches")),
    "rows_not_newer": (lambda f: ranks_entry(f, 0, rows_not_newer=4, late_steps_confirmed=1),
                       lambda e: e["watchdog"].get("rows_not_newer")),
    "capture_stop": (lambda f: ranks_entry(f, 0, capture_stopped={"reason": "sink failed", "seconds": 2, "step": 59}),
                     lambda e: [r["code"] for r in e["run_state"]["reasons"]]),
}


@pytest.mark.parametrize("name", sorted(ONE_RANK_CHANGES))
def test_one_rank_watcher_writes_a_change_of_the_report_or_of_the_rows_not_stored_once(tmp_path, monkeypatch, name):
    change, shown = ONE_RANK_CHANGES[name]
    folder = hand_run(tmp_path / "store", 1)
    rank = folder / "rank=0"
    out = tmp_path / "rank0.json"
    before = shown(direct(rank))
    written, told = watch_with_changes(monkeypatch, rank, out, {2: lambda: change(folder), 3: lambda: heartbeat(folder)},
                                       polls=4)
    after = shown(direct(rank))
    assert before != after
    assert [shown(e) for e in written] == [before, after]
    assert len(told) == 2
    assert shown(json.loads(out.read_text())) == after


@pytest.mark.parametrize("quiet", ["heartbeat", "same_report_written_again"])
def test_one_rank_watcher_leaves_a_heartbeat_and_the_same_report_quiet(tmp_path, monkeypatch, quiet):
    folder = hand_run(tmp_path / "store", 1)
    change = heartbeat if quiet == "heartbeat" else same_report_written_again
    written, told = watch_with_changes(monkeypatch, folder / "rank=0", tmp_path / "rank0.json",
                                       {2: lambda: change(folder), 3: lambda: change(folder)}, polls=4)
    assert len(written) == 1 and len(told) == 1


def stopped_and_dropping(folder: Path) -> None:
    ranks_entry(folder, 0, dropped_rows=3, refused_batches=1, rows_not_newer=2,
                capture_stopped={"reason": "sink failed", "seconds": 2, "step": 59})


@pytest.mark.parametrize("grace", [False, True], ids=["current", "inside_the_wait"])
def test_a_heartbeat_of_a_status_that_already_says_a_stop_and_rows_not_stored_is_quiet(tmp_path, monkeypatch, grace):
    folder = hand_run(tmp_path / "store", 1)
    stopped_and_dropping(folder)
    changes = {2: lambda: heartbeat(folder), 3: lambda: heartbeat(folder)}
    if grace:
        changes = {2: lambda: behind(folder), 3: lambda: heartbeat(folder), 4: lambda: heartbeat(folder)}
    written, told = watch_with_changes(monkeypatch, folder / "rank=0", tmp_path / "rank0.json", changes,
                                       polls=len(changes) + 1)
    assert len(written) == 1 and len(told) == 1
    assert written[0]["watchdog"]["dropped_rows"]["rows"] == 3


def test_a_report_that_is_not_whole_json_has_no_revision(tmp_path):
    folder = hand_run(tmp_path / "store", 1)
    rank = folder / "rank=0"
    whole = ev.read_server_report(rank)
    assert isinstance(whole["revision"], str) and len(whole["revision"]) == 64
    text = (rank / "incidents.json").read_text()
    for cut in (10, 50):
        (rank / "incidents.json").write_text(text[:cut])
        torn = ev.read_server_report(rank)
        assert (torn["state"], torn["revision"]) == ("unreadable", None)
    (rank / "incidents.json").write_text(text)
    assert ev.read_server_report(rank)["revision"] == whole["revision"]


def behind(folder: Path, rank: int = 0) -> None:
    (folder / f"rank={rank}" / "attempt=1" / "part-60-109.parquet").write_bytes(b"")


@pytest.mark.parametrize("change, writes", [
    (heartbeat, 1),
    (lambda f: ranks_entry(f, 0, last_step=109), 1),
    (lambda f: ranks_entry(f, 0, dropped_rows=3), 2),
    (lambda f: ranks_entry(f, 0, capture_stopped={"reason": "sink failed", "seconds": 2, "step": 100}), 2),
    (lambda f: write_status(f, ["silent"]), 2),
], ids=["heartbeat", "steps", "dropped_rows", "capture_stop", "stall"])
def test_inside_the_wait_for_a_lagging_report_only_what_a_reader_must_see_at_once_is_written(
        tmp_path, monkeypatch, change, writes):
    folder = hand_run(tmp_path / "store", 1)
    written, _ = watch_with_changes(monkeypatch, folder / "rank=0", tmp_path / "rank0.json",
                                    {2: lambda: behind(folder), 3: lambda: change(folder)}, polls=3)
    assert len(written) == writes
    assert all(e["detection"]["report_last_step"] == 59 for e in written)


ALL_RANKS_CHANGES = {
    "report_thresholds": (wider_window, lambda e: e.get("thresholds_by_rank")),
    "incident_at_the_same_last_step": (spike_at_last_step,
                                       lambda e: [(g["kind"], g["ranks"]) for g in e["incident_groups"]]),
    "dropped_rows": (lambda f: ranks_entry(f, 0, dropped_rows=3), lambda e: e["watchdog"].get("dropped_rows")),
    "capture_stop": (lambda f: ranks_entry(f, 0, capture_stopped={"reason": "sink failed", "seconds": 2, "step": 59}),
                     lambda e: e.get("capture_stopped")),
}


@pytest.mark.parametrize("name", sorted(ALL_RANKS_CHANGES))
def test_all_ranks_watcher_writes_a_change_of_one_ranks_report_once(tmp_path, monkeypatch, name):
    change, shown = ALL_RANKS_CHANGES[name]
    folder = hand_run(tmp_path / "store", 2)
    out = tmp_path / "all.json"
    written, told = watch_with_changes(monkeypatch, folder, out, {2: lambda: change(folder), 3: lambda: heartbeat(folder)},
                                       polls=4, rank="all")
    fresh = ev.watch(folder, tmp_path / "fresh.json", rank="all", polls=1)
    after = shown(json.loads(fresh.read_text()))
    assert len(written) == 2 and len(told) == 2
    assert shown(written[0]) != after and shown(written[1]) == after
    assert shown(json.loads(out.read_text())) == after


def test_all_ranks_watcher_leaves_a_heartbeat_and_the_same_report_quiet(tmp_path, monkeypatch):
    folder = hand_run(tmp_path / "store", 2)
    written, told = watch_with_changes(monkeypatch, folder, tmp_path / "all.json",
                                       {2: lambda: heartbeat(folder), 3: lambda: same_report_written_again(folder, 1)},
                                       polls=4, rank="all")
    assert len(written) == 1 and len(told) == 1


HOOK = """
import json, sys
payload = json.load(sys.stdin)
with open(sys.argv[1], "a") as log:
    log.write(json.dumps(payload) + "\\n")
"""


def test_the_trigger_runs_once_for_an_incident_added_at_the_same_step_whatever_is_written_after(tmp_path, monkeypatch):
    script, log = tmp_path / "hook.py", tmp_path / "hook.log"
    script.write_text(HOOK)
    trigger = Trigger(" ".join(shlex.quote(str(p)) for p in (sys.executable, script, log)))
    folder = hand_run(tmp_path / "store", 1)
    written, _ = watch_with_changes(
        monkeypatch, folder / "rank=0", tmp_path / "rank0.json",
        {2: lambda: spike_at_last_step(folder), 3: lambda: heartbeat(folder), 4: lambda: wider_window(folder)},
        polls=5, trigger=trigger)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and not (log.exists() and log.read_text().strip()):
        trigger.close(wait=0.05)
        trigger.tick()
    trigger.close(wait=10)
    assert [len(e["incidents"]) for e in written] == [0, 1, 1]
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(call["kind"], call["step"]) for call in calls] == [("non_finite", 59)]


def records(steps, rank: int = 0) -> list[dict]:
    return [{"run_id": "r", "rank": rank, "attempt": 0, "step": s, "scalars": {"loss": 1.0}} for s in steps]


def lines(found) -> str:
    return "".join(json.dumps(r) + "\n" for r in found)


def watch_local(monkeypatch, source: Path, out: Path, changes: dict[int, object], polls: int):
    """`watch(source)` for `polls` looks, each change made in the pause before the look of its number."""
    done = 0
    real_sleep = time.sleep

    def pause(seconds):
        nonlocal done
        done += 1
        if done + 1 in changes:
            changes[done + 1]()
        real_sleep(0)

    monkeypatch.setattr(evidence_watch.time, "sleep", pause)
    written: list[dict] = []
    ev.watch(source, out, interval=0.0, polls=polls, on_update=lambda evidence, path: written.append(evidence))
    monkeypatch.setattr(evidence_watch.time, "sleep", real_sleep)
    return written


def fresh_left_out(source: Path, tmp_path: Path) -> int | None:
    return json.loads(ev.watch(source, tmp_path / "fresh.json", polls=1).read_text()).get("lines_left_out")


def append(source: Path, text: str) -> None:
    with source.open("a") as file:
        file.write(text)


def test_a_line_that_is_not_json_appended_alone_is_counted_in_the_file(tmp_path, monkeypatch):
    source = tmp_path / "r.rank0.jsonl"
    source.write_text(lines(records(range(5))))
    out = tmp_path / "out.json"
    written = watch_local(monkeypatch, source, out, {2: lambda: append(source, "this is not json\n")}, polls=3)
    assert [e.get("lines_left_out") for e in written] == [None, 1]
    assert json.loads(out.read_text()).get("lines_left_out") == fresh_left_out(source, tmp_path) == 1


def test_a_line_not_yet_whole_writes_nothing_until_it_is(tmp_path, monkeypatch):
    source = tmp_path / "r.rank0.jsonl"
    source.write_text(lines(records(range(5))))
    out = tmp_path / "out.json"
    whole = json.dumps(records([5])[0])
    written = watch_local(monkeypatch, source, out, {
        2: lambda: append(source, whole[:20]),
        3: lambda: append(source, whole[20:] + "\n"),
        4: lambda: append(source, "{not json"),
        5: lambda: append(source, "\n"),
    }, polls=6)
    assert [e.get("lines_left_out") for e in written] == [None, None, 1]
    assert json.loads(out.read_text()).get("lines_left_out") == fresh_left_out(source, tmp_path) == 1
