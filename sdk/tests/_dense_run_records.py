"""Records of a small dense model and the folders they are kept in, for two test files
(test_compare_after_resume.py and test_runs_listing_several_files.py): `records` builds step records,
with a gradient spike or a loss drift where asked; `manifest` writes a run's manifest beside its records;
`store_rank` makes a store's run folder whose ranks have no report. Not a test file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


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


def manifest(folder: Path, run_id: str, **fields) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{run_id}.run.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run_id, "project": "p", "name": run_id, "created_at": "2026-11-17T10:00:00Z",
        **fields}))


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
