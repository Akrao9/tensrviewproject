"""`compare` of runs that were resumed: the last step is the run as it stands, one rank whose parts cannot
be read does not end the comparison of the others, a constant series does not rank first, and a rank a
restart left judged by an earlier attempt has its reason.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest

import tensorquill
from tensorquill import compare as cmp
from tensorquill import divergence as dv
from tensorquill import evidence as ev


# --------------------------------------------------------------------------------------------------
# Lane V4 (wave V): the run listing and `compare`, one test or more for each row it fixes.
#
# - E2 / CLI-07: `compare`'s last step is the run as it stands after a resume, not the highest
#   step of every attempt (`resolve_attempts`, as the detectors read the records).
# - CLI-08: one rank whose stored parts cannot be read does not end part 4 for every rank, and a
#   rank whose parts hold no record is not judged.
# - CLI-20: a constant series does not rank first among series leaving at the same step.
#
# The records are built here, so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


SPIKED = "blocks.1.weight"


def records(steps: int | range, *, run: str, rank: int = 0, attempt: int = 1, spike: int | None = None,
            drift_from: int | None = None) -> list[dict]:
    """Step records of a small dense model. `spike` multiplies one parameter's gradient norm by
    60 at that step; `drift_from` moves the loss away from step on, for part 4."""
    out = []
    for step in (range(steps) if isinstance(steps, int) else steps):
        wobble = 1.0 + 0.05 * math.sin(step * 0.7)
        grads = {f"blocks.{block}.weight": 0.2 * wobble * (block + 1) for block in range(3)}
        if spike is not None and step == spike:
            grads[SPIKED] *= 60.0
        loss = 2.0 * wobble + (5.0 + step if drift_from is not None and step >= drift_from else 0.0)
        out.append({
            "schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
            "ts": 1.7e9 + attempt * 1e5 + step,
            "layers": {f"blocks.{block}": {"mean": wobble, "std": 2 * wobble} for block in range(3)},
            "grad_norm": math.sqrt(sum(v * v for v in grads.values())), "grad_norms": grads,
            "lr": [1e-3], "scalars": {"loss": loss},
        })
    return out


def write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def manifest(folder: Path, run_id: str, **fields) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{run_id}.run.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run_id, "project": "p", "name": run_id, "created_at": "2026-11-17T10:00:00Z",
        **fields}))


def resumed(run: str, rank: int = 0) -> list[dict]:
    """Attempt 1 runs to step 299 with a spike at 250; attempt 2 resumes from the checkpoint at
    100 and stops at 199. The run as it stands ends at 199 and never reached the spike."""
    return records(300, run=run, rank=rank, attempt=1, spike=250) + records(range(100, 200), run=run, rank=rank, attempt=2)


# --- E2 / CLI-07 ------------------------------------------------------------------------------


def test_e2_a_resumed_local_run_ends_where_its_resolved_records_end_and_a_later_spike_is_ended_before(tmp_path):
    a = write(tmp_path / "a" / "runa.jsonl", resumed("runa"))
    b = write(tmp_path / "b" / "runb.jsonl", records(300, run="runb", spike=250))
    opened_a, opened_b = cmp.open_run(a), cmp.open_run(b)
    assert max(r["step"] for r in ev.load_records(a)) == 199
    assert opened_a["last_step"] == 199
    assert opened_b["last_step"] == 299
    part = cmp.compare_incidents([opened_a, opened_b], ["A", "B"])
    spike = next(e for e in part["entries"] if e["kind"] == "grad_spike")
    assert spike["in"] == ["B"] and spike["absent_from"] == {"A": "ended_before_step"}


def test_e2_a_resumed_rank_of_a_local_run_of_several_ranks_ends_where_its_resolved_records_end(tmp_path):
    folder = tmp_path / "out"
    write(folder / "two.rank0.jsonl", resumed("two", 0))
    write(folder / "two.rank1.jsonl", records(200, run="two", rank=1))
    manifest(folder, "two", world_size=2)
    opened = cmp.open_run("two", folder)
    assert opened["read_from"]["all_ranks"] and opened["last_step"] == 199


def store_rank(root: Path, run_id: str, ranks: tuple[int, ...]) -> Path:
    """A run folder of a store whose ranks have no report: their parts are read and judged."""
    folder = root / "runs" / run_id
    for rank in ranks:
        parts = folder / f"rank={rank}" / "attempt=1"
        parts.mkdir(parents=True)
        (parts / "part-0-299.parquet").write_bytes(b"read through load_records, which the test stands in for")
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "summary": "finished", "world_size": len(ranks),
        "ranks": [{"rank": rank, "state": "finished", "last_step": 199} for rank in ranks]}))
    (folder / "run.json").write_text(json.dumps({"run_id": run_id, "project": "p", "name": run_id}))
    return folder


def fake_parts(monkeypatch, by_folder_rank: dict[tuple[str, int], list[dict] | Exception]) -> None:
    """`load_records` on a store's run folder gives these records (every attempt), or raises. `scalars`
    is taken and passed on as `load_records` takes it: without it, scalar-only records are set apart."""
    real = ev.load_records

    def load(source, *, rank=None, all_attempts=False, scalars=False):
        path = Path(source) if isinstance(source, (str, Path)) else None
        if path is None or not path.is_dir():
            return real(source, rank=rank, all_attempts=all_attempts, scalars=scalars)
        found = by_folder_rank[(path.name, rank)]
        if isinstance(found, Exception):
            raise found
        found = list(found) if scalars else ev.set_apart_scalars(found)[0]
        return found if all_attempts else ev.resolve_attempts(found)

    monkeypatch.setattr(ev, "load_records", load)


def test_e2_a_resumed_rank_read_from_a_stores_parts_ends_where_its_resolved_records_end(tmp_path, monkeypatch):
    one = store_rank(tmp_path / "s1", "solo", (0,))
    two = store_rank(tmp_path / "s2", "pair", (0, 1))
    fake_parts(monkeypatch, {("solo", 0): resumed("solo"), ("pair", 0): resumed("pair", 0),
                             ("pair", 1): records(200, run="pair", rank=1)})
    alone = cmp.open_run(one)  # one rank: `_open_store`
    assert "Python detectors" in alone["read_from"]["judged_by"] and alone["last_step"] == 199
    whole = cmp.open_run(two)  # every rank, judged here: `_open_store_all_ranks`
    assert whole["read_from"]["judged_here"] == [0, 1] and whole["last_step"] == 199


# --- CLI-08 -----------------------------------------------------------------------------------


def test_cli08_one_rank_whose_parts_cannot_be_read_leaves_the_other_ranks_compared_in_part_4(tmp_path, monkeypatch):
    root = tmp_path / "store"
    store_rank(root, "base", (0, 1))
    store_rank(root, "after", (0, 1))
    fake_parts(monkeypatch, {
        ("base", 0): records(120, run="base"), ("base", 1): records(120, run="base", rank=1),
        ("after", 0): records(120, run="after", drift_from=70), ("after", 1): ValueError("a torn part"),
    })
    result = tensorquill.compare_runs("base", "after", source=root)
    read = result["runs"][1]["read_from"]
    assert read["unknown_ranks"] == [1] and "a torn part" in read["unknown_why"][1]
    part = result["divergence"]
    assert part["state"] == "diverged" and part["ranks_compared"] == [0]
    assert part["divergence"]["step"] == 70
    assert "a torn part" in part["ranks_not_read"][1] and "rank 1" in part["detail"]


def test_cli08_a_rank_that_fails_only_when_part_4_reads_it_does_not_end_part_4_for_the_others(tmp_path, monkeypatch):
    root = tmp_path / "store"
    store_rank(root, "base", (0, 1))
    store_rank(root, "after", (0, 1))
    fake_parts(monkeypatch, {
        ("base", 0): records(120, run="base"), ("base", 1): records(120, run="base", rank=1),
        ("after", 0): records(120, run="after", drift_from=70), ("after", 1): records(120, run="after", rank=1),
    })
    real = ev.load_records

    def flaky(source, *, rank=None, all_attempts=False, scalars=False):
        # Part 4's read is the one with the scalar-only records (`scalars=True`); opening the run
        # reads every attempt without them. (Wave AO: part 4 now reads every attempt too, to take
        # the stream's attempt order before resolving, BUG-20.)
        if scalars and rank == 1 and Path(source).name == "after":
            raise OSError("the part went away")
        return real(source, rank=rank, all_attempts=all_attempts, scalars=scalars)

    monkeypatch.setattr(ev, "load_records", flaky)
    part = tensorquill.compare_runs("base", "after", source=root)["divergence"]
    assert part["state"] == "diverged" and part["ranks_compared"] == [0]
    assert "the part went away" in part["ranks_not_read"][1] and "rank 1" in part["detail"]


def test_cli08_a_rank_whose_parts_hold_no_record_is_unknown_not_judged(tmp_path, monkeypatch):
    root = tmp_path / "store"
    store_rank(root, "base", (0, 1))
    fake_parts(monkeypatch, {("base", 0): records(60, run="base"), ("base", 1): []})
    opened = cmp.open_run("base", root)
    read = opened["read_from"]
    assert read["judged_here"] == [0] and read["unknown_ranks"] == [1]
    assert "no record" in read["unknown_why"][1]
    assert 1 not in opened["records"]["ranks"]


def test_cli08_one_rank_alone_whose_parts_hold_no_record_is_unknown(tmp_path, monkeypatch):
    root = tmp_path / "store"
    store_rank(root, "solo", (0,))
    fake_parts(monkeypatch, {("solo", 0): []})
    opened = cmp.open_run("solo", root)
    assert opened["read_from"]["unknown_ranks"] == [0] and "no record" in opened["read_from"]["unknown_why"][0]


# --- CLI-20 -----------------------------------------------------------------------------------


def scalar_run(run: str, *, part: bool) -> list[dict]:
    """A moving loss and a constant scalar. With `part`, from step 60 the loss jumps far out of
    agreement and the constant scalar moves by a hair."""
    out = []
    for step in range(120):
        loss = 2.0 + 0.1 * math.sin(step * 0.7)
        steady = 1.0
        if part and step >= 60:
            loss += 50.0
            steady += 1e-9
        out.append({"run_id": run, "rank": 0, "step": step, "scalars": {"loss": loss, "steady": steady}})
    return out


def test_cli20_a_hair_on_a_constant_series_does_not_rank_before_a_large_departure_at_the_same_step():
    found = dv.first_divergence(scalar_run("a", part=False), scalar_run("b", part=True))
    assert found["answer"] == "diverged"
    names = [(s["series"], s["step"]) for s in found["diverged_series"]]
    assert set(names) == {("scalars/loss", 60), ("scalars/steady", 60)}
    assert found["divergence"]["name"] == "loss"
    assert names[0] == ("scalars/loss", 60)


def test_cli20_a_non_finite_departure_still_ranks_first_at_its_step():
    a = scalar_run("a", part=False)
    b = scalar_run("b", part=True)
    for row in b[60:]:
        row["scalars"]["other"] = math.inf
    for row in a + b[:60]:
        row["scalars"]["other"] = 3.0 + 0.1 * math.cos(row["step"])
    found = dv.first_divergence(a, b)
    assert found["divergence"]["name"] == "other"


# --------------------------------------------------------------------------------------------------
# Lane Y3 (wave Y): the run listing, `compare` and the MCP server, one test or more for each row
# it fixes.
#
# - L14: in `compare`, a rank a restart left judged by an earlier attempt (`earlier_attempt`) has
#   its reason, with the parts read or not, and when it is the one rank read.
#
# The records are built here, so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


RUN = "lane-y3"
PAD = "x" * 20_000  # a row of about 20 KB, so a few dozen rows pass the listing's last megabyte


def row(step: int, *, rank: int = 0, attempt: int = 1, run: str = RUN, ts: float | None = None,
        pad: bool = False, head: bool = False) -> dict[str, Any]:
    found: dict[str, Any] = {
        "schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
        "ts": 1_000.0 + step if ts is None else ts, "layers": {}, "grad_norm": 1.0, "grad_norms": {"w": 1.0},
        "lr": [0.1],
    }
    if head:
        found["probe"] = {"head": {"module": "lm_head", "norm": 10.0 + step, "mean": 0.1, "log_z": 3.0, "gap": 0.0,
                                   "gap_relative": 0.0, "positions": 8}}
    if pad:
        found["pad"] = PAD
    return found


# --- L14 ----------------------------------------------------------------------------------------

STORE_RUN = "y3store"


def store(tmp_path: Path) -> Path:
    """A run folder in a store: rank 0 current, rank 1 current with a report the status shows to
    be an earlier attempt's (the job started again as attempt 2 and stored nothing yet)."""
    run = tmp_path / "store" / "runs" / STORE_RUN
    entries = [{"rank": 0, "attempt": 1, "last_step": 9},
               {"rank": 1, "attempt": 2, "last_step": None, "attempt_without_steps": True}]
    for entry in entries:
        folder = run / f"rank={entry['rank']}" / "attempt=1"
        folder.mkdir(parents=True)
        (folder / "part-00000000-00000009.parquet").write_bytes(b"")
        incidents = [{"kind": "non_finite", "step": 5, "layers": ["a"], "grads": []}] if entry["rank"] == 1 else []
        (folder.parent / "incidents.json").write_text(json.dumps({
            "schema_version": 1, "source": "tensorquill-server", "run_id": STORE_RUN, "rank": entry["rank"],
            "attempt": 1, "last_step": 9, "steps": 10, "incidents": incidents, "checked": list(ev.SERVER_KINDS),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
        }))
    (run / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": STORE_RUN, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "incidents": [],
        "ranks": [{"phase": "train", "state": "active", "severity": None, "stream": "open", **e} for e in entries],
        "pauses": {}, "recommended_silent_seconds": None,
    }))
    return run


@pytest.mark.parametrize("read_parts", [True, False])
def test_l14_a_rank_judged_by_an_earlier_attempt_has_its_reason(tmp_path, read_parts):
    store(tmp_path)
    read = cmp.open_run(STORE_RUN, tmp_path / "store", read_parts=read_parts)["read_from"]
    assert (read["judged_ranks"], read["unknown_ranks"]) == ([0], [1])
    why = read["unknown_why"][1]
    assert isinstance(why, str) and why.startswith(f"{ev.EARLIER_ATTEMPT}: ") and "started again as attempt 2" in why


def test_l14_the_reason_is_in_the_comparison_and_its_summary(tmp_path):
    run = store(tmp_path)
    other = write(tmp_path / "other" / "other.rank0.jsonl", [row(step, run="other") for step in range(10)])
    result = tensorquill.compare_runs(run, other)
    read = result["runs"][0]["read_from"]
    assert read["unknown_why"][1].startswith(ev.EARLIER_ATTEMPT)
    assert "1 of 2 ranks" in cmp.summary_text(result)


def test_l14_the_one_rank_read_alone_has_its_reason_and_is_not_judged(tmp_path):
    store(tmp_path)
    opened = cmp.open_run(STORE_RUN, tmp_path / "store", rank=1)
    read = opened["read_from"]
    assert read["unknown_ranks"] == [1]
    assert read["unknown_why"][1].startswith(f"{ev.EARLIER_ATTEMPT}: ")
    assert opened["evidence"]["run_state"]["state"] == "unknown"
    # Rank 0 read alone is judged from its report, as before.
    assert "unknown_ranks" not in cmp.open_run(STORE_RUN, tmp_path / "store", rank=0)["read_from"]
