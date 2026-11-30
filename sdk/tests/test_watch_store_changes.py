"""The Python watcher of a store's rank folder after each kind of change to its parts: what it writes after each
look is what a fresh `build_evidence` of the folder gives, key for key (the watcher's own `detection` aside).

The changes are those the deleted `test_watch_follow.py::test_the_watch_command_on_a_store_folder` made for the Rust
watcher (removed with the Rust detectors on Nov 30, 2026), with the same records: a part appended; a late part
(`late_rows`: rows 10 to 14 of the attempt in a part whose name sorts before the parts already read); a new
attempt folder below the old top (`resume_below`); a part removed (`truncation`); a part replaced in place; and
two appends in succession. The late part is the one that holds `_Tail` to reading every part it has not read,
wherever it sorts. Each case's expectation is the base's: the watcher's evidence equals a full recomputation.
No server or binary is needed; writing the parts needs pyarrow.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("pyarrow.parquet")

from tensorquill import evidence as ev  # noqa: E402

RUN = "w"


def records(steps, *, attempt: int = 0, spike: int | None = None, run: str = RUN) -> list[dict]:
    """Step records of one rank: two routers, gradient norms, layer statistics and a loss; a gradient spike at
    `spike`."""
    out = []
    for step in steps:
        norm = 1.0 + 0.001 * (step % 7) + (40.0 if step == spike else 0.0)
        out.append({
            "schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": step, "ts": 1000.0 + step,
            "grad_norm": norm, "grad_norms": {"w": norm / 2, "b": norm / 3},
            "scalars": {"train/loss": 1.0 / (step + 1)},
            "layers": {"blocks.0": {"abs_max": 1.0 + 0.01 * (step % 5), "mean": 0.0, "std": 0.5, "zero_frac": 0.0}},
            "moe": {"r0": [5 + step % 3, 4, 6, 5], "r1": [9, 1 + step % 2, 3, 3]}, "moe_top_k": {"r0": 1, "r1": 1},
        })
    return out


def write_part(run_folder: Path, rows: list[dict], *, attempt: int = 0, name: str | None = None) -> Path:
    """One Parquet part as the server stores it: `rank=0/attempt=<n>/part-<first>-<last>.parquet`."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tensorquill.flight import _row, flight_schema

    folder = run_folder / "rank=0" / f"attempt={attempt}"
    folder.mkdir(parents=True, exist_ok=True)
    steps = [r["step"] for r in rows]
    path = folder / (name or f"part-{min(steps):08d}-{max(steps):08d}.parquet")
    table = pa.Table.from_pylist([_row(r) for r in rows], schema=flight_schema())
    pq.write_table(table, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    return path


STORE_CHANGES = {
    "append": [lambda f: write_part(f, records(range(40, 60)))],
    "late_rows": [lambda f: write_part(f, records(range(10, 15)), name="part-00000010-00000014.parquet")],
    "resume_below": [lambda f: write_part(f, records(range(30, 50), attempt=1), attempt=1)],
    "truncation": [lambda f: (f / "rank=0" / "attempt=0" / "part-00000020-00000039.parquet").unlink()],
    "replaced": [lambda f: write_part(f, records(range(20, 40), spike=30), name="part-00000020-00000039.parquet")],
    "two_in_succession": [lambda f: write_part(f, records(range(40, 50))),
                          lambda f: write_part(f, records(range(50, 70), spike=60))],
}


def _fresh(folder: Path, tmp: Path) -> dict:
    """A full recomputation of the folder, as a file holds it."""
    path = ev.write_evidence(ev.build_evidence(folder), tmp / "fresh.json")
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("change", sorted(STORE_CHANGES))
def test_the_watcher_of_a_store_folder_gives_a_fresh_judgment_after_each_change(tmp_path, change):
    folder = tmp_path / "runs" / RUN
    write_part(folder, records(range(20), spike=12))
    write_part(folder, records(range(20, 40)))
    steps = STORE_CHANGES[change]
    seen: list[tuple[dict, dict]] = []

    def on_update(evidence, path):
        watched = json.loads(Path(path).read_text(encoding="utf-8"))
        seen.append((watched, _fresh(folder, tmp_path)))
        if len(seen) <= len(steps):
            steps[len(seen) - 1](folder)

    ev.watch(folder, tmp_path / "watched.json", interval=0.0, polls=3 * (len(steps) + 1), on_update=on_update)
    assert len(seen) == len(steps) + 1, f"the watcher wrote {len(seen)} times, not {len(steps) + 1}"
    for look, (watched, fresh) in enumerate(seen):
        assert watched.pop("detection")["source"] == "python"
        assert sorted(watched) == sorted(fresh), look
        for key in watched:
            assert json.dumps(watched[key], sort_keys=True) == json.dumps(fresh[key], sort_keys=True), (look, key)
    # Each change was seen: every look's evidence differs from the one before it.
    assert all(seen[i][0] != seen[i - 1][0] for i in range(1, len(seen)))
