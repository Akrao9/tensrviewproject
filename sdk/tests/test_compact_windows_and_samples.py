"""The compact evidence file (`tensorquill.compact`): the table at a window's first step, a later
starvation onset's own window, and which kept sample is the previous one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import tensorquill
from tensorquill import mcp_server


# --------------------------------------------------------------------------------------------------
# Lane X5 (wave X): the run listing, the MCP server and the compact file, one test or more for
# each row it fixes.
#
# - DET-13: the compact file's table at a window's first step is made when the full evidence has
#   no earlier step that routed tokens either, and a later starvation onset gets a window.
#
# The records are built here, so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


RUN = "lane-x5"


# --- DET-13 -----------------------------------------------------------------------------------
#
# Hand-built evidence of two routers of four experts over 200 steps, with an imbalance at 100.
# Router 1 routes no token before step 97; router 2 routes from step 0.


def sample(step: int, layer: int, counts: list[int], **flags: Any) -> dict[str, Any]:
    return {"step": step, "layer": layer, "router": f"model.layers.{layer}.mlp.router", "counts": counts,
            "routed_tokens": sum(counts), "diversity": 0.9, "overloaded": [], "dead": [], "starved": [], **flags}


def moe_evidence(*, quiet_until: int = 97, incidents: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    samples = []
    for step in range(200):
        samples.append(sample(step, 1, [0, 0, 0, 0] if step < quiet_until else [10 + step % 3, 10, 10, 10]))
        samples.append(sample(step, 2, [12, 9 + step % 2, 10, 10]))
    return {"run_id": RUN, "expert_count": 4, "layer_count": 2, "samples": samples,
            "incidents": incidents if incidents is not None else [{"kind": "moe_imbalance", "step": 100, "layer": 2}]}


def test_det13_a_window_whose_router_routed_nothing_before_it_still_has_its_table():
    from tensorquill.compact import SamplesOmitted, compact_evidence

    full = moe_evidence()
    small = json.loads(json.dumps(compact_evidence(full, window=3)))  # as read back from the file
    assert small["compact"]["kept_steps"] == [[97, 103]]
    # Router 1 routed no token before the window: the full evidence compares step 97 with the
    # last earlier step, which routed none ("n/a" deltas). The compact file gives that table.
    for step in (97, 98, 103):
        assert tensorquill.expert_load_table(small, step, 1) == tensorquill.expert_load_table(full, step, 1)
    assert tensorquill.expert_load_table(small, 97, 1).splitlines()[0] == "**Layer 01 expert load** · step 97 vs. 96"
    # The step it is compared with routed nothing, so it is none of the samples other readers use.
    from tensorquill import mcp_server

    assert [s for s, _ in mcp_server._sample_rows("model.layers.1.mlp.router", small, None)] == list(range(97, 104))
    # Router 2 routed before the window, and that step is left out: its loads with n/a deltas,
    # never +0.00 (lane Y2, DET-13: until then the table was refused). A step left out is refused.
    assert "left out of this compact file" in tensorquill.expert_load_table(small, 97, 2).splitlines()[0]
    assert "+" not in tensorquill.expert_load_table(small, 97, 2)
    with pytest.raises(SamplesOmitted, match="step 96 is not here"):
        tensorquill.expert_load_table(small, 96, 2)
    assert tensorquill.expert_load_table(small, 98, 2) == tensorquill.expert_load_table(full, 98, 2)
    # A compact file written before the marker said so cannot tell, and shows no delta either.
    old = json.loads(json.dumps(small))
    old["compact"].pop("unrouted_before")
    assert "left out of this compact file" in tensorquill.expert_load_table(old, 97, 1).splitlines()[0]


def test_det13_a_later_starvation_onset_gets_a_window_of_its_own():
    from tensorquill.compact import compact_evidence

    experts = [{"layer": 2, "expert": 1, "step": 40, "window_share": 0.001},
               {"layer": 2, "expert": 2, "step": 40, "window_share": 0.002},
               {"layer": 1, "expert": 3, "step": 150, "window_share": 0.003}]
    starved = {"kind": "starved_experts", "step": 40, "experts": experts}
    full = moe_evidence(quiet_until=0, incidents=[{"kind": "moe_imbalance", "step": 100, "layer": 2}, starved])
    marker = compact_evidence(full, window=2)["compact"]
    assert marker["around"] == [{"kind": "moe_imbalance", "step": 100}, {"kind": "starved_experts", "step": 40},
                                {"kind": "starved_expert_onset", "step": 150}]
    assert marker["kept_steps"] == [[38, 42], [98, 102], [148, 152]]
    assert "starved_onsets_without_window" not in marker

    from tensorquill.compact import ONSET_WINDOWS  # after the behaviour, which fails first on the old code

    # Onsets are bounded: past ONSET_WINDOWS later onset steps, the marker counts the rest.
    many = [{"layer": 1, "expert": 1, "step": 40, "window_share": 0.0}] + [
        {"layer": 1, "expert": 2 + n, "step": 50 + 4 * n, "window_share": 0.0} for n in range(ONSET_WINDOWS + 3)]
    full = moe_evidence(quiet_until=0, incidents=[{"kind": "starved_experts", "step": 40, "experts": many}])
    marker = compact_evidence(full, window=0)["compact"]
    onsets = [a["step"] for a in marker["around"] if a["kind"] == "starved_expert_onset"]
    assert onsets == [50 + 4 * n for n in range(ONSET_WINDOWS)]
    assert marker["starved_onsets_without_window"] == {"steps": 3, "first_step": 50 + 4 * ONSET_WINDOWS}


# --------------------------------------------------------------------------------------------------
# Lane V5 (Nov 19, 2026): the MCP server, the trigger's stall episodes and the TrainCheck
# import, where the two outside reviews found a wrong answer. Each test failed on `main` at
# 66b52d7 and passes with the lane's fix; the row it is for is in its name or docstring.
#
# Nothing here starts a process, opens a connection or sends anything. The tests that write
# Parquet parts need pyarrow and skip without it.
# --------------------------------------------------------------------------------------------------


def _capture(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _row(step: int, *, rank: int = 0, attempt: int = 1, run: str = "r", **extra) -> dict:
    return {"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
            "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "scalars": {"loss": 2.0}, **extra}


def _write_parts(root: Path, records: list[dict], name: str | None = None) -> None:
    """Records as tensorquill-server lays them out: rank=<r>/attempt=<a>/part-<first>-<last>.parquet."""
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from tensorquill.flight import records_to_batch

    groups: dict[tuple[int, int], list[dict]] = {}
    for record in records:
        groups.setdefault((record.get("rank", 0), record.get("attempt", 0)), []).append(record)
    for (rank, attempt), group in groups.items():
        directory = root / f"rank={rank}" / f"attempt={attempt}"
        directory.mkdir(parents=True, exist_ok=True)
        part = name or f"part-{group[0]['step']:08}-{group[-1]['step']:08}.parquet"
        pq.write_table(pa.Table.from_batches([records_to_batch(group)]), directory / part)


# --- CLI-22: the previous sample of a compact file, and what the cache is keyed by ---------------


def _compact_two_windows(path: Path) -> Path:
    """A compact file written with `--compact-window 0`: samples kept at steps 10 and 50 only,
    of a run sampled at every step 0 to 99, with a MoE incident at each."""
    def sample(step: int, counts: list[int]) -> dict:
        return {"step": step, "layer": 0, "router": "r0", "routed_tokens": sum(counts), "counts": counts,
                "diversity": 0.5, "overloaded": [1], "dead": []}

    document = {
        "run_id": "m", "rank": 0, "run_state": {"state": "failing", "reasons": []},
        "incidents": [{"kind": "moe_imbalance", "step": 10, "layer": 0, "router": "r0", "overloaded": [1]},
                      {"kind": "moe_imbalance", "step": 50, "layer": 0, "router": "r0", "overloaded": [1]}],
        "compact": {
            "version": 1, "window": 0, "around": [{"kind": "moe_imbalance", "step": 10}, {"kind": "moe_imbalance", "step": 50}],
            "kept_steps": [[10, 10], [50, 50]], "steps": {"total": 100, "kept": 2, "omitted": 98},
            "samples": {"total": 100, "kept": 2, "omitted": 98}, "sampled_steps": [0, 99],
            "moe_flagged": {"samples": 2, "last_step": 50}, "moe_starved": {"samples": 0, "last_step": None},
        },
        "samples": [sample(10, [90, 10]), sample(50, [80, 20])],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_cli22_a_compact_files_previous_kept_sample_is_not_called_the_previous_sample(tmp_path):
    source = mcp_server.Source(_compact_two_windows(tmp_path / "m.evidence.compact.json"))
    sample = mcp_server.get_incident(source, {"id": "moe_imbalance@50"})["sample"]
    assert "previous_sample" not in sample  # main: step 10's sample, 40 steps and another incident back
    kept = sample["previous_kept_sample"]
    assert kept["step"] == 10 and "left out" in kept["note"]


def test_cli22_the_previous_sample_inside_one_kept_window_is_still_the_previous_sample(tmp_path):
    path = _compact_two_windows(tmp_path / "m.evidence.compact.json")
    document = json.loads(path.read_text())
    document["compact"]["kept_steps"] = [[10, 10], [49, 50]]
    document["samples"].insert(1, {**document["samples"][1], "step": 49, "counts": [70, 30]})
    path.write_text(json.dumps(document), encoding="utf-8")
    sample = mcp_server.get_incident(mcp_server.Source(path), {"id": "moe_imbalance@50"})["sample"]
    assert sample["previous_sample"]["step"] == 49 and "previous_kept_sample" not in sample


def test_cli22_evidence_is_never_kept_under_a_stamp_newer_than_the_records_it_was_built_from(tmp_path, monkeypatch):
    """A job appends a line just after the capture's stamp is taken, so the records held are the
    shorter file's. main: the evidence built from them was kept under the longer file's stamp,
    taken after, and served again once the records themselves had been read again."""
    capture = _capture(tmp_path / "r.jsonl", [_row(step) for step in range(5)])
    real = mcp_server._stamp
    stamped = []

    def stamping(path):
        found = real(path)
        stamped.append(path)
        if len(stamped) == 2:  # the job writes on, after this stamp was taken
            with capture.open("a", encoding="utf-8") as file:
                file.write(json.dumps(_row(5)) + "\n")
        return found

    monkeypatch.setattr(mcp_server, "_stamp", stamping)
    source = mcp_server.Source(capture)

    def judged() -> tuple[int, int]:  # the records the detectors judged, and the records served beside them
        opened = source.open(None)
        return opened["evidence"]["kind_checks"]["grad_spike"]["records"], opened["source"]["steps"]["records"]

    seen = [judged() for _ in range(4)]
    assert all(evidence == served for evidence, served in seen), seen  # main: (5, 6) once the records were read again
    assert seen[-1] == (6, 6)


def test_cli22_a_late_part_of_an_older_attempt_is_read_though_the_newest_part_is_unchanged(tmp_path):
    folder = tmp_path / "store" / "runs" / "r"
    # Attempt 1 wrote steps 0-19; attempt 2 resumed at 40 and is the newest part.
    _write_parts(folder, [_row(step) for step in range(20)])
    _write_parts(folder, [_row(step, attempt=2) for step in range(40, 60)])
    source = mcp_server.Source(folder)
    assert mcp_server.get_series(source, {"name": "loss"})["recorded"]["steps"] == 40
    # Attempt 1's steps 20-39 arrive late: the newest part, (2, 59), is the same.
    _write_parts(folder, [_row(step) for step in range(20, 40)])
    assert mcp_server.get_series(source, {"name": "loss"})["recorded"]["steps"] == 60  # main: 40, from the cache
