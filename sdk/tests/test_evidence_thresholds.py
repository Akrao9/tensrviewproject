"""The thresholds a reader judges with: the Python detectors refuse what the Rust ones refuse, the command
line and the watchers refuse them before reading anything, and `all_ranks_evidence` takes only what a
server applies.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev
from tensorquill import server_detect as sd


# --------------------------------------------------------------------------------------------------
# Lane V3 (wave V): the evidence core's open rows, each held by a test that failed before its fix.
#
# - E6 / DET-15: the Python detectors took thresholds the Rust detectors refuse.
#
# Most tests need neither `pyarrow` nor the server binary; those that run the Rust detectors are
# skipped without them.
# --------------------------------------------------------------------------------------------------


ROOT = Path(__file__).resolve().parents[2]


def real_binary() -> Path | None:
    named = os.environ.get(sd.BINARY_ENV)
    if named:
        return Path(named)
    target = ROOT / "server" / "target"
    built = [p for p in (target / "debug" / sd.BINARY_NAME, target / "release" / sd.BINARY_NAME) if p.exists()]
    return max(built, key=lambda p: p.stat().st_mtime) if built else None


REAL = real_binary()
try:
    import pyarrow  # noqa: F401

    HAVE_ARROW = True
except ImportError:
    HAVE_ARROW = False
needs_rust = pytest.mark.skipif(REAL is None or not REAL.is_file() or not HAVE_ARROW,
                                reason="needs the server binary and pyarrow")


def moe_records(steps: int = 120) -> list[dict]:
    """One router that collapses at step 60: `moe_imbalance` and `starved_experts` at the defaults."""
    out = []
    for s in range(steps):
        counts = [30, 30, 30, 30] if s < 60 else [118, 1, 1, 0]
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                    "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "moe": {"router": counts},
                    "moe_top_k": {"router": 1}})
    return out


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def run_main(monkeypatch, capsys, *argv) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["tensorquill", *map(str, argv)])
    status = 0
    try:
        ev.main()
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else 1
    out = capsys.readouterr()
    return status, out.out, out.err


# --- E6 / DET-15: one options contract, the one `Thresholds::parse` in server/src/detect.rs keeps ---

# Each value the Rust rules refuse, with what their message says.
REFUSED = [
    ({"starve_window": 0}, "starve_window must be at least 1"),
    ({"starve_window": -1}, "starve_window must be"),
    ({"starve_window": 2.5}, "starve_window must be"),
    ({"starve_window": True}, "starve_window must be"),
    ({"update_window": 0}, "update_window must be"),
    ({"update_window": True}, "update_window must be"),
    ({"update_window": None}, "update_window must be"),
    ({"starve_window": None}, "starve_window must be"),
    ({"drift_tolerance": None}, "drift_tolerance must be"),
    ({"top_k": 0}, "top_k must be at least 1"),
    ({"top_k": -1}, "top_k must be at least 1"),
    ({"top_k": {"router": 0}}, "top_k must be at least 1"),
    ({"top_k": True}, "top_k must be"),
    ({"top_k": 2.5}, "top_k must be"),
    ({"overload_threshold": -1.0}, "overload_threshold must be a finite number of at least 0"),
    ({"overload_threshold": float("inf")}, "overload_threshold must be a finite number"),
    ({"overload_threshold": True}, "overload_threshold must be"),
    ({"overload_threshold": "0.5"}, "overload_threshold must be"),
    ({"drift_tolerance": -1.0}, "drift_tolerance must be a finite number of at least 0"),
    ({"starve_ratio": -0.5}, "starve_ratio must be a finite number of at least 0"),
    ({"starve_ratio": float("nan")}, "starve_ratio must be a finite number"),
]
# The smallest values the Rust rules take, and whole numbers where a fraction is asked for.
ACCEPTED = [
    {"overload_threshold": 0.0}, {"overload_threshold": 1}, {"drift_tolerance": 0.0}, {"starve_ratio": 0},
    {"starve_window": 1}, {"update_window": 1}, {"top_k": 1}, {"top_k": {"router": 1}}, {"top_k": None},
]


@pytest.mark.parametrize("option, reason", REFUSED)
def test_e6_the_python_detectors_refuse_what_the_rust_ones_refuse(option, reason):
    with pytest.raises(ValueError, match=reason):
        tensorquill.build_evidence(moe_records(), detectors="python", **option)


@pytest.mark.parametrize("option", ACCEPTED)
def test_e6_the_smallest_values_the_rust_rules_take_are_taken(option):
    tensorquill.build_evidence(moe_records(), detectors="python", **option)


@needs_rust
@pytest.mark.parametrize("option, reason", REFUSED)
def test_e6_the_rust_detectors_refuse_every_value_the_python_ones_refuse(option, reason):
    # The other half of the contract: nothing Python refuses is taken by Rust. Sent straight to the
    # binary (`server_report`), past `check_thresholds`, which `build_evidence` applies first.
    with pytest.raises(ValueError, match="the Rust detectors refuse these thresholds|cannot be sent as JSON"):
        sd.server_report(moe_records(), thresholds=option, binary=REAL)


@needs_rust
@pytest.mark.parametrize("option", ACCEPTED)
def test_e6_the_rust_detectors_take_every_value_the_python_ones_take(option):
    applied = sd.server_report(moe_records(), thresholds=option, binary=REAL)["thresholds"]
    assert all(ev._same_threshold(value, applied[name]) for name, value in option.items())
    tensorquill.build_evidence(moe_records(), detectors="rust", server_binary=REAL, **option)


@pytest.mark.parametrize("flag", [["--starve-window", "0"], ["--update-window", "0"], ["--top-k", "0"],
                                  ["--starve-ratio", "-0.5"], ["--overload-threshold", "nan"]])
def test_e6_the_command_line_refuses_them_as_a_usage_error_not_a_traceback(tmp_path, monkeypatch, capsys, flag):
    path = write_jsonl(tmp_path / "r.jsonl", moe_records())
    status, _, err = run_main(monkeypatch, capsys, path, "--detectors", "python", "-o", tmp_path / "out.json", *flag)
    assert status == 2 and "refuse these thresholds" in err
    assert not (tmp_path / "out.json").exists()


def test_e6_a_watcher_refuses_them_before_its_first_look(tmp_path):
    path = write_jsonl(tmp_path / "r.jsonl", moe_records())
    with pytest.raises(ValueError, match="starve_window must be at least 1"):
        ev.watch(path, tmp_path / "out.json", interval=0.0, polls=1, starve_window=0, detectors="python")
    assert not (tmp_path / "out.json").exists()


# --------------------------------------------------------------------------------------------------
# Lane X3 (wave X): the evidence core's open parts, each held by a test that failed before its fix.
#
# - Thresholds: `all_ranks_evidence` took any threshold a caller gave without checking it.
#
# None needs `pyarrow` or the server binary.
# --------------------------------------------------------------------------------------------------


# --- L6: a rank started again with nothing stored is not among the judged ranks ------------------

RUN = "x3run"


def _report(rank: int, attempt: int, last: int, incidents: list[dict] | None = None) -> dict:
    return {
        "schema_version": 1, "source": "tensorquill-server", "run_id": RUN, "rank": rank, "attempt": attempt,
        "last_step": last, "steps": last + 1, "incidents": incidents or [], "checked": list(ev.SERVER_KINDS),
        "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
    }


def _status(ranks: list[dict], summary: str = "active") -> dict:
    return {
        "schema_version": 1, "run_id": RUN, "summary": summary, "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": len(ranks), "missing_ranks": [],
        "ranks": [{"phase": "train", "state": "active", "severity": None, "stream": "open", **r} for r in ranks],
        "pauses": {}, "recommended_silent_seconds": None,
    }


def _store(tmp_path: Path, entries: list[dict], incidents: dict[int, list[dict]] | None = None) -> Path:
    """A run folder with one attempt-1 part and a current report per rank, and `entries` as the status."""
    run = tmp_path / "store" / "runs" / RUN
    for entry in entries:
        folder = run / f"rank={entry['rank']}" / "attempt=1"
        folder.mkdir(parents=True)
        (folder / "part-00000000-00000009.parquet").write_bytes(b"")
        report = _report(entry["rank"], 1, 9, (incidents or {}).get(entry["rank"]))
        (folder.parent / "incidents.json").write_text(json.dumps(report))
    status = _status(entries)
    status["incidents"] = []
    (run / "watchdog.json").write_text(json.dumps(status))
    return run


# --- Thresholds given to the all-ranks reader are checked at the call ---------------------------

REFUSED_BY_ALL_RANKS = [
    ({"overload_threshold": -0.1}, "overload_threshold must be a finite number of at least 0"),
    ({"overload_threshold": float("nan")}, "overload_threshold must be a finite number"),
    ({"overload_threshold": True}, "overload_threshold must be"),
    ({"overload_threshold": "0.5"}, "overload_threshold must be"),
    ({"drift_tolerance": float("inf")}, "drift_tolerance must be a finite number"),
    ({"drift_tolerance": -1}, "drift_tolerance must be a finite number of at least 0"),
    ({"starve_ratio": -0.5}, "starve_ratio must be a finite number of at least 0"),
    ({"starve_ratio": float("-inf")}, "starve_ratio must be a finite number"),
    ({"starve_window": 0}, "starve_window must be at least 1"),
    ({"starve_window": 2.0}, "starve_window must be at least 1 and a whole number"),
    ({"starve_window": True}, "starve_window must be"),
    ({"update_window": -3}, "update_window must be at least 1"),
    ({"top_k": 0}, "top_k must be at least 1"),
    ({"top_k": 2.5}, "top_k must be a whole number"),
    ({"top_k": "2"}, "top_k must be a whole number"),
    ({"top_k": {"router": 0}}, "top_k must be at least 1"),
    ({"top_k": {"router": 1.5}}, "top_k must be a whole number"),
]


@pytest.mark.parametrize("option, reason", REFUSED_BY_ALL_RANKS)
def test_thresholds_a_value_no_server_applies_is_refused_at_the_call(tmp_path, option, reason):
    run = _store(tmp_path, [{"rank": 0, "attempt": 1, "last_step": 9}])
    with pytest.raises(ValueError, match=f"the detectors refuse these thresholds: {reason}"):
        ev.all_ranks_evidence(run, **option)


@pytest.mark.parametrize("option, reason", REFUSED_BY_ALL_RANKS[:3])
def test_thresholds_are_refused_before_anything_is_read(tmp_path, option, reason):
    # The source does not exist: the threshold is what is refused, not the folder.
    with pytest.raises(ValueError, match=reason):
        ev.all_ranks_evidence(tmp_path / "nowhere", **option)


@pytest.mark.parametrize("option, reason", REFUSED_BY_ALL_RANKS[8:11])
def test_thresholds_watch_all_ranks_called_directly_refuses_them_before_its_first_look(tmp_path, option, reason):
    run = _store(tmp_path, [{"rank": 0, "attempt": 1, "last_step": 9}])
    out = tmp_path / "all.json"
    with pytest.raises(ValueError, match=reason):
        ev.watch_all_ranks(run, out, interval=0.0, polls=1, **option)
    assert not out.exists()


@pytest.mark.parametrize("option", [
    {}, {"overload_threshold": 0.0}, {"overload_threshold": 2}, {"drift_tolerance": 0}, {"starve_ratio": 0.0},
    {"starve_window": 1}, {"update_window": 1}, {"top_k": 1}, {"top_k": {"router": 2}},
    {"overload_threshold": None, "top_k": None},
])
def test_thresholds_the_values_a_server_applies_are_taken(tmp_path, option):
    run = _store(tmp_path, [{"rank": 0, "attempt": 1, "last_step": 9}])
    evidence = ev.all_ranks_evidence(run, **option)
    assert evidence["rank_count"] == 1
