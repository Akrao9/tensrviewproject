"""The trigger's state file: one file for the watcher and `tensorquill-mcp` whatever the output's name, a
fresh run at the same path fires its own incidents, stall episodes are kept apart by run and end when a
rank steps past them, and a state file already written fires nothing twice.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import pytest

import tensorquill
from tensorquill import compact as _compact
from tensorquill import evidence as ev
from tensorquill import mcp_server
from tensorquill.evidence import _progress_incidents
from tensorquill.trigger import Trigger
from tensorquill.trigger import Trigger, add_arguments, from_args


# --------------------------------------------------------------------------------------------------
# Wave AP, lane AP-4: the trigger's state file and the compact evidence, audit finding AO-06.
#
# For every name the watcher's output can have, with the trigger writing a compact copy or not, the
# state file the trigger keeps and the one `tensorquill-mcp` started on `TENSORQUILL_EVIDENCE` reads
# are one file. So a stall the trigger fired is returned by `get_incident` there. The state file
# keeps the name it has today (a new name would fire every past incident again), the full evidence
# the watcher wrote is never written over, and a state file already written is read and fires
# nothing twice.
#
# The names below are written out, not computed with `state_path_for`: they are what the code
# before wave AP gives, measured on it.
#
# They need what the SDK needs.
# --------------------------------------------------------------------------------------------------


HOOK = """
import json, os, sys
payload = json.load(sys.stdin)
env = {k: v for k, v in os.environ.items() if k.startswith("TENSORQUILL_")}
with open(sys.argv[1], "a") as log:
    log.write(json.dumps({"payload": payload, "env": env}) + "\\n")
"""

# One rank's evidence holding one stall, as the watcher writes it.
EVIDENCE = {"run_id": "r", "detection": {"rank": 0}, "run_state": {"state": "unhealthy"},
            "incidents": [{"kind": "rank_silent", "severity": "critical", "step": 4, "rank": 0, "silent_seconds": 950.0}]}

# The watcher's output name -> (the state file, the compact file the trigger writes with a window).
# Measured on the code before wave AP; neither may change.
NAMES = {
    "x.json": ("x.fired.json", "x.compact.json"),
    "x.evidence.json": ("x.evidence.fired.json", "x.evidence.compact.json"),
    "x.compact.json": ("x.fired.json", "x.compact.compact.json"),
    "x.evidence.compact.json": ("x.evidence.fired.json", "x.evidence.compact.compact.json"),
    "x": ("x.fired.json", "x.compact"),
    "x.txt": ("x.txt.fired.json", "x.compact.txt"),
    "x.compact": ("x.fired.json", "x.compact.compact"),
    "x.compact.compact.json": ("x.compact.fired.json", "x.compact.compact.compact.json"),
}
CASES = [pytest.param(name, window, id=f"{name}-{'compact' if window else 'full'}") for name in NAMES for window in (None, 5)]


class Run:
    """A folder holding the watcher's output, and a trigger whose command logs what it was given."""

    def __init__(self, tmp_path: Path, name: str) -> None:
        self.hook, self.log = tmp_path / "hook.py", tmp_path / "hook.log"
        self.hook.write_text(HOOK)
        self.folder = tmp_path / "run"
        self.folder.mkdir(exist_ok=True)
        self.path = self.folder / name
        self.text = json.dumps(EVIDENCE)
        self.path.write_text(self.text)

    def command(self) -> str:
        return " ".join(shlex.quote(str(part)) for part in (sys.executable, self.hook, self.log))

    def calls(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def look(self, trigger: Trigger, fired: int) -> None:
        trigger.look(json.loads(self.path.read_text()), self.path, rank=0)
        deadline = time.monotonic() + 20
        while len(self.calls()) < fired and time.monotonic() < deadline:
            trigger.close(wait=0.05)
            trigger.tick()
        trigger.close(wait=10)

    def files(self) -> list[str]:
        return sorted(path.name for path in self.folder.iterdir())


def _found(path: str | Path, mcp_id: str) -> dict:
    answer = mcp_server.get_incident(mcp_server.Source(Path(path)), {"id": mcp_id})
    assert answer.get("identified") is not False, answer
    return answer


@pytest.mark.parametrize("name, window", CASES)
def test_the_stall_fired_is_found_on_the_file_the_command_was_given(tmp_path, name, window):
    run = Run(tmp_path, name)
    run.look(Trigger(run.command(), compact_window=window), 1)
    [call] = run.calls()
    state, compact = NAMES[name]
    handed = compact if window else name
    assert Path(call["env"]["TENSORQUILL_EVIDENCE"]) == (run.folder / handed).resolve()
    # The state file under today's name, the compact copy beside the full file, nothing else.
    assert run.files() == sorted({name, state, *([compact] if window else [])})
    assert run.path.read_text() == run.text  # the full evidence is intact
    answer = _found(call["env"]["TENSORQUILL_EVIDENCE"], call["env"]["TENSORQUILL_INCIDENT_MCP_ID"])
    assert (answer["kind"], answer["step"]) == ("rank_silent", 4)
    # The full twin of a compact file answers as well.
    assert _found(run.path, call["env"]["TENSORQUILL_INCIDENT_MCP_ID"])["kind"] == "rank_silent"
    if window is None:
        # And the compact twin of the full file handed over, written afterwards (`--compact` on it).
        copy = _compact.write_compact(json.loads(run.path.read_text()), run.path, window=5)
        assert copy.name == compact and run.path.read_text() == run.text
        assert _found(copy, call["env"]["TENSORQUILL_INCIDENT_MCP_ID"])["kind"] == "rank_silent"


@pytest.mark.parametrize("name, window", CASES)
def test_a_state_file_already_written_is_read_and_nothing_fires_twice(tmp_path, name, window):
    """A watcher started again: a new trigger reads the state file the first wrote under its
    name, and fires nothing for the stall it already fired."""
    run = Run(tmp_path, name)
    run.look(Trigger(run.command(), compact_window=window), 1)
    before = run.files()
    state = (run.folder / NAMES[name][0]).read_text()
    again = Trigger(run.command(), compact_window=window)
    run.look(again, 1)
    deadline = time.monotonic() + 1.0  # a second firing would start its command within this
    while time.monotonic() < deadline:
        again.tick()
        again.close(wait=0.05)
    assert len(run.calls()) == 1 and run.files() == before
    assert json.loads((run.folder / NAMES[name][0]).read_text())["deliveries"] == json.loads(state)["deliveries"]


def test_the_trigger_the_command_line_makes_for_an_output_named_compact(tmp_path):
    """`--watch -o stall.compact.json --on-incident ...` with no --compact: the trigger writes the
    compact copy beside the full file, and the stall it fired is found on the copy."""
    run = Run(tmp_path, "stall.compact.json")
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--compact-window", type=int)
    add_arguments(parser)
    args = parser.parse_args(["--watch", "--on-incident", run.command()])
    args.compact_window = None
    trigger = from_args(args, parser)
    assert trigger is not None and trigger.compact_window == _compact.DEFAULT_WINDOW
    run.look(trigger, 1)
    [call] = run.calls()
    assert Path(call["env"]["TENSORQUILL_EVIDENCE"]).name == "stall.compact.compact.json"
    assert run.files() == ["stall.compact.compact.json", "stall.compact.json", "stall.fired.json"]
    assert run.path.read_text() == run.text
    assert _found(call["env"]["TENSORQUILL_EVIDENCE"], call["env"]["TENSORQUILL_INCIDENT_MCP_ID"])["kind"] == "rank_silent"


def test_a_state_file_of_the_compact_name_is_taken_only_when_it_names_that_file(tmp_path):
    """The watcher's own output named `x.compact.compact.json`, with its state file
    `x.compact.fired.json`, beside a state file `x.fired.json` of another trigger that handed
    `x.compact.json`: the output is read with its own state file, as before wave AP."""
    run = Run(tmp_path, "x.compact.compact.json")
    run.look(Trigger(run.command()), 1)
    [call] = run.calls()
    other = {"version": 1, "evidence": str((run.folder / "x.compact.json").resolve()), "deliveries": [], "episodes": {}}
    (run.folder / "x.fired.json").write_text(json.dumps(other))
    assert _found(run.path, call["env"]["TENSORQUILL_INCIDENT_MCP_ID"])["kind"] == "rank_silent"


@pytest.mark.parametrize("name", list(NAMES))
def test_the_compact_name_leads_back_to_its_full_file_and_never_is_it(name):
    full = Path("/a") / name
    assert _compact.compact_path(full) != full
    assert _compact.compact_path(full).name == NAMES[name][1]
    assert _compact.full_path_of(_compact.compact_path(full)) == full
    assert _compact.full_path_of(Path("/a/y.json")) is None


def test_a_file_named_only_by_the_mark_has_no_full_file():
    """`.compact` is no compact copy of anything: no name gives it, and nothing raises."""
    assert _compact.full_path_of(Path("/a/.compact")) is None
    assert _compact.full_path_of(Path("/a/.compact.json")) is None  # `.json` would give `.json.compact`


@pytest.mark.parametrize("name", ["x.compact.json", "x.txt", "x.compact"])
def test_the_copy_is_found_after_the_folder_is_moved(tmp_path, name):
    """The state file names the evidence it handed by its absolute path; the folder moved (or
    mounted elsewhere) with both in it, the copy still leads to the trigger's state file, as the
    names that never needed the full file's do."""
    run = Run(tmp_path, name)
    run.look(Trigger(run.command(), compact_window=5), 1)
    [call] = run.calls()
    moved = tmp_path / "moved"
    run.folder.rename(moved)
    copy = moved / Path(call["env"]["TENSORQUILL_EVIDENCE"]).name
    assert _found(copy, call["env"]["TENSORQUILL_INCIDENT_MCP_ID"])["kind"] == "rank_silent"


# --------------------------------------------------------------------------------------------------
# Lane U7 (Nov 19, 2026): the readers of `evidence.py`, `evidence_system.py`, `mcp_server.py`
# and `trigger.py` where the audit of the code found no report, a wrong report, or a report an
# agent cannot parse. Each test failed on `main` at 1767a4a and passes with the lane's fix.
#
# Only the tests marked with `RUST` need the server binary (`TENSORQUILL_SERVER_BIN`); the
# others run without it. Nothing here sends to a webhook or starts any command but a shell
# `printf` into a file in the test's own temporary folder.
# --------------------------------------------------------------------------------------------------


# --- 5. A second run at the same path fires its own incidents ------------------------------------


def _sink_command(sink: Path, fail_run: str | None = None) -> str:
    """A command that only appends the run and the firing's id to a file in the test's folder,
    and exits 1 for `fail_run`."""
    command = f'printf "%s %s\\n" "$TENSORQUILL_RUN_ID" "$TENSORQUILL_INCIDENT_ID" >> \'{sink}\''
    return command + (f' && test "$TENSORQUILL_RUN_ID" != "{fail_run}"' if fail_run else "")


def _fired(sink: Path) -> list[str]:
    return sink.read_text().splitlines() if sink.exists() else []


def _look(run: str, out: Path, sink: Path, **kwargs) -> Trigger:
    evidence = tensorquill.build_evidence([{"run_id": run, "rank": 0, "step": 0, "grad_norm": float("nan")}])
    trigger = Trigger(_sink_command(sink), log=lambda _: None, **kwargs)
    trigger.look(evidence, ev.write_evidence(evidence, out), rank=0)
    trigger.close(wait=10)
    return trigger


def test_a_fresh_run_at_the_same_path_fires_and_a_restarted_watcher_does_not(tmp_path):
    out, sink = tmp_path / "run.evidence.json", tmp_path / "sink.txt"
    _look("A", out, sink)
    _look("A", out, sink)  # the watcher of run A restarted: nothing fires again
    assert _fired(sink) == ["A A/rank0/non_finite/0"]
    _look("B", out, sink)  # another run whose evidence goes to the same path (main: held back)
    assert _fired(sink) == ["A A/rank0/non_finite/0", "B B/rank0/non_finite/0"]
    saved = json.loads((tmp_path / "run.evidence.fired.json").read_text())
    assert [(d["run_id"], d["id"]) for d in saved["deliveries"]] == [("A", "A/rank0/non_finite/0"), ("B", "B/rank0/non_finite/0")]
    _look("B", out, sink)  # and B's restarted watcher fires nothing either
    assert len(_fired(sink)) == 2


def test_a_state_file_in_the_old_format_is_still_read_by_run(tmp_path):
    out, sink = tmp_path / "run.evidence.json", tmp_path / "sink.txt"
    state = tmp_path / "run.evidence.fired.json"
    # As main wrote it: no run_id in a firing, one episode, the run only in each id.
    state.write_text(json.dumps({"version": 1, "evidence": str(out), "episode": None, "deliveries": [
        {"id": "A/rank0/non_finite/0", "kind": "non_finite", "step": 0, "ranks": [0], "first_seen_ms": 1,
         "command": {"status": "done", "attempts": 1, "exit_status": 0}},
        {"id": "with/a/slash/rank0/non_finite/0", "kind": "non_finite", "step": 0, "ranks": [0], "first_seen_ms": 1,
         "command": {"status": "done", "attempts": 1, "exit_status": 0}},
    ]}))
    _look("A", out, sink)  # a true restart of run A: its firing is in the file
    _look("with/a/slash", out, sink)
    assert _fired(sink) == []
    _look("B", out, sink)  # a fresh run: fires
    assert _fired(sink) == ["B B/rank0/non_finite/0"]


def _stall(run: str, step: int) -> dict:
    stopped = {"rank": 0, "state": "silent", "last_step": step, "attempt": 1, "severity": "critical"}
    return {"run_id": run, "incidents": [{"kind": "job_stalled", "step": step, "severity": "critical",
                                          "assessment": "suspected_hang", "ranks": [stopped]}]}


def test_stall_episodes_are_kept_apart_by_run(tmp_path):
    out, sink = tmp_path / "run.evidence.json", tmp_path / "sink.txt"
    for run in ("A", "A", "B"):  # A fires, A again is its open episode, B is a run of its own
        trigger = Trigger(_sink_command(sink), log=lambda _: None)
        trigger.look(_stall(run, 5), out, rank=None)
        trigger.close(wait=10)
    assert _fired(sink) == ["A A/run/job_stalled/5", "B B/run/job_stalled/5"]  # main: B's held back by A's episode
    saved = json.loads((tmp_path / "run.evidence.fired.json").read_text())
    assert sorted(saved["episodes"]) == ["A", "B"] and saved["episode"]["delivery"] == "B/run/job_stalled/5"
    # A file with one episode, as main wrote it: the episode is its firing's run's.
    saved["episode"] = saved.pop("episodes")["A"]
    for delivery in saved["deliveries"]:
        delivery.pop("run_id")
    (tmp_path / "run.evidence.fired.json").write_text(json.dumps(saved))
    for run in ("A", "C"):
        trigger = Trigger(_sink_command(sink), log=lambda _: None)
        trigger.look(_stall(run, 5), out, rank=None)
        trigger.close(wait=10)
    assert _fired(sink)[2:] == ["C C/run/job_stalled/5"]


def test_an_earlier_runs_failed_firing_is_never_sent_with_this_runs_incident(tmp_path):
    out, sink = tmp_path / "run.evidence.json", tmp_path / "sink.txt"
    trigger = Trigger(_sink_command(sink, fail_run="A"), retry_seconds=0.0, log=lambda _: None)
    for run in ("A", "B"):
        evidence = tensorquill.build_evidence([{"run_id": run, "rank": 0, "step": 0, "grad_norm": float("nan")}])
        trigger.look(evidence, ev.write_evidence(evidence, out), rank=0)
        trigger.close(wait=10)
        trigger.tick()
        trigger.close(wait=10)
    # main: B's incident was held back as fired, and A's failed firing was tried again with B's
    # incident under A's id ("B A/rank0/non_finite/0").
    assert [line for line in _fired(sink) if line.startswith("B")] == ["B B/rank0/non_finite/0"]


# --------------------------------------------------------------------------------------------------
# Lane V5 (Nov 19, 2026): the MCP server, the trigger's stall episodes and the TrainCheck
# import, where the two outside reviews found a wrong answer. Each test failed on `main` at
# 66b52d7 and passes with the lane's fix; the row it is for is in its name or docstring.
#
# Nothing here starts a process, opens a connection or sends anything. The tests that write
# Parquet parts need pyarrow and skip without it.
# --------------------------------------------------------------------------------------------------


# --- DET-07: a job_stalled episode and a rank that finished past it ------------------------------


def _status(*ranks: dict) -> dict:
    return {"summary": "stalled", "ranks": list(ranks), "world_size": len(ranks)}


def _rank(n: int, state: str, step: int, severity: str | None = None) -> dict:
    return {"rank": n, "state": state, "last_step": step, "attempt": 7,
            **({"severity": severity} if severity else {})}


def _follow(opened: dict, later: dict) -> dict | None:
    trigger = Trigger(command="true", log=lambda message: None)
    trigger._episode = trigger._open_episode(opened, "d1")
    trigger._follow_episode(later)
    return trigger._episode


def test_det07_a_rank_that_steps_past_the_stall_and_finishes_ends_the_episode():
    fired = _progress_incidents(_status(_rank(0, "silent", 100, "critical"), _rank(1, "silent", 100, "critical")))[0]
    for state in ("finished", "paused"):
        later = _progress_incidents(_status(_rank(0, state, 150), _rank(1, "silent", 100, "critical")))[0]
        assert later["kind"] == "job_stalled" and later["step"] == 150
        assert _follow(fired, later) is None, state  # main: still open for "finished"


def test_det07_a_rank_that_finished_before_the_stall_does_not_hold_the_episode_open():
    """The rank that finished at 200 before the others stalled at 100: they step on to 150 and
    stall again. That is progress, as before the fix (the run's step is of the ranks listed)."""
    fired = _progress_incidents(_status(_rank(0, "finished", 200), _rank(1, "silent", 100, "critical"),
                                        _rank(2, "silent", 100, "critical")))[0]
    later = _progress_incidents(_status(_rank(0, "finished", 200), _rank(1, "silent", 150, "critical"),
                                        _rank(2, "silent", 150, "critical")))[0]
    assert _follow(fired, later) is None
    # And the same stall looked at again is the same episode.
    assert _follow(fired, fired) is not None


def test_det07_an_episode_from_a_state_file_with_no_stall_step_is_not_ended_by_it():
    fired = _progress_incidents(_status(_rank(0, "silent", 100, "critical"), _rank(1, "silent", 100, "critical")))[0]
    trigger = Trigger(command="true", log=lambda message: None)
    episode = trigger._open_episode(fired, "d1")
    episode.pop("stall_step", None)  # written before this version
    trigger._episode = episode
    trigger._follow_episode(fired)
    assert trigger._episode is not None
