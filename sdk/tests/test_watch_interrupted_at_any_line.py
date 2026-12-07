"""Ctrl-C ends a watcher cleanly wherever it lands in the loop: `watch` and `watch_all_ranks` return (the CLI exits
0 with the lines it printed), never a traceback.

On Python 3.12 and 3.13 the loop's jump back to its top (a `continue`, the loop's end) was not covered by the
exception table of the `try` around the loop, so an interrupt landing there escaped (`--watch` ended with status -2,
seen once in CI). The loop now runs in a function called inside the `try`. These tests raise `KeyboardInterrupt`
from a trace function at each line event of the loop in turn, so no timing luck is needed: the first line event, the
second, and so on until a run ends with none raised.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_watch
from tensorquill import judge as jd

FILE = evidence_watch.__file__


def _loop_lines(function) -> range:
    """The lines of `function`'s loop: its `while` and the lines indented under it."""
    lines, first = inspect.getsourcelines(function)
    start = next(i for i, text in enumerate(lines) if text.strip().startswith("while polls is None or done < polls:"))
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = next(i for i in range(start + 1, len(lines))
               if lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) <= indent)
    return range(first + start, first + end)


def _interrupt_at(lines: range, hit: int):
    """A trace function raising `KeyboardInterrupt` at the `hit`-th line event inside `lines` of this module's file,
    and the count of such events seen, with the text of the line each landed on."""
    seen: list = [0, []]

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno in lines:
            seen[0] += 1
            if seen[0] == hit:
                seen[1].append(frame.f_lineno)
                raise KeyboardInterrupt
        return local

    return (lambda frame, event, arg: local if frame.f_code.co_filename == FILE else None), seen


def _each_line(call, lines: range) -> tuple[int, set]:
    """`call()` interrupted at each line event of the loop in turn; each must return. The number of runs interrupted
    and the lines landed on."""
    landed: set = set()
    hit = 1
    while True:
        tracer, seen = _interrupt_at(lines, hit)
        sys.settrace(tracer)
        try:
            result = call()
        except KeyboardInterrupt:
            pytest.fail(f"the interrupt at line {seen[1]} of {Path(FILE).name} escaped the watcher (line event {hit})")
        finally:
            sys.settrace(None)
        assert result is None or isinstance(result, Path), result
        if seen[0] < hit:
            return hit - 1, landed
        landed.update(seen[1])
        hit += 1


def _continue_lines(function) -> set:
    lines, first = inspect.getsourcelines(function)
    return {first + i for i, text in enumerate(lines) if text.strip() == "continue"}


def _records(run: str, steps: int = 6) -> list[dict]:
    return [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s, "ts": float(s),
             "grad_norm": 1.0, "loss": 1.0} for s in range(steps)]


def test_a_one_rank_watcher_returns_wherever_an_interrupt_lands(tmp_path):
    path = tmp_path / "w.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _records("w")))
    out = tmp_path / "w.evidence.json"
    runs, landed = _each_line(lambda: ev.watch(path, out, interval=0.0, polls=3), _loop_lines(ev.watch))
    assert runs > 40, runs
    # Among them the `continue` taken when nothing changed, the case that escaped before.
    assert landed & _continue_lines(ev.watch), sorted(landed)


def test_a_watcher_of_a_stores_rank_returns_wherever_an_interrupt_lands(tmp_path):
    records = _records("s", 8)
    report = jd.report_from_evidence(ev.build_evidence(records), attempt=1, last_step=7, steps=8)
    folder = tmp_path / "store" / "runs" / "s" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / "part-0-7.parquet").write_bytes(b"")
    (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    (folder.parent / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "summary": "running", "world_size": 1,
        "ranks": [{"rank": 0, "state": "active", "last_step": 7}]}), encoding="utf-8")
    out = tmp_path / "s.evidence.json"
    runs, landed = _each_line(lambda: ev.watch(folder, out, interval=0.0, polls=3), _loop_lines(ev.watch))
    assert runs > 40 and landed & _continue_lines(ev.watch), (runs, sorted(landed))
    all_out = tmp_path / "s.all.json"
    runs, landed = _each_line(lambda: ev.watch_all_ranks(folder.parent, all_out, interval=0.0, polls=3),
                              _loop_lines(ev.watch_all_ranks))
    assert runs > 20 and landed & _continue_lines(ev.watch_all_ranks), (runs, sorted(landed))


@pytest.mark.parametrize("all_ranks", [False, True], ids=["one rank", "all ranks"])
def test_the_command_line_watcher_exits_0_with_its_lines_when_interrupted(tmp_path, monkeypatch, capsys, all_ranks):
    """`--watch` interrupted in its wait between looks (the sleep raises, as Ctrl-C there does): `main` returns
    and the last lines are the ones a look printed."""
    records = _records("c", 8)
    if all_ranks:
        report = jd.report_from_evidence(ev.build_evidence(records), attempt=1, last_step=7, steps=8)
        folder = tmp_path / "store" / "runs" / "c" / "rank=0"
        (folder / "attempt=1").mkdir(parents=True)
        (folder / "attempt=1" / "part-0-7.parquet").write_bytes(b"")
        (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
        (folder.parent / "watchdog.json").write_text(json.dumps({
            "schema_version": 1, "summary": "running", "world_size": 1,
            "ranks": [{"rank": 0, "state": "active", "last_step": 7}]}), encoding="utf-8")
        argv = [str(folder.parent), "--rank", "all", "--watch", "--interval", "0", "-o", str(tmp_path / "v.json")]
    else:
        path = tmp_path / "c.rank0.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        argv = [str(path), "--watch", "--interval", "0", "-o", str(tmp_path / "v.json")]
    slept = [0]

    def sleep(seconds):
        slept[0] += 1
        if slept[0] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(ev.time, "sleep", sleep)
    monkeypatch.setattr(sys, "argv", ["tensorquill", *argv])
    ev.main()  # returns: no exception, so the command exits 0
    printed = capsys.readouterr().out.strip().splitlines()
    assert printed[-1] == f"updated {tmp_path / 'v.json'}", printed
    assert slept[0] == 2
