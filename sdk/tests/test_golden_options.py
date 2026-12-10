"""Python's verdict under each detector option away from its default, frozen as files under `golden/options/`.

The golden files of `test_golden.py` hold the detectors at the defaults. Until Nov 30, 2026 each option value was
held only as "the Rust detectors give Python's result" (the deleted
`test_an_option_reaches_the_rust_rules_and_gives_pythons_result`), with "some record set moves" as its one Python claim, so a rule that read an option wrongly in
both engines alike, or in Python alone once Rust was gone, passed. Here 13 of the same option values (four of
`overload_threshold`, three each of `drift_tolerance`, `starve_window` and `starve_ratio`) are frozen on the same
record sets (the four `top_k` values and the set of all five went with `top_k` on Dec 6, 2026): every set of `CASES` with MoE counts or a replica spread,
and Gate 1's seeded fixture. Gate 1's held-out cases (unseen-1 to unseen-6), which the deleted test also read,
are left out: nothing built from them is frozen here. Since Dec 1, 2026 one more value, `below_precision="incident"`
(every stall an incident, a 16-bit weight's too), is frozen on the sets with a weight check, written by this tree; on
each of those sets it gives what the set's golden file held before the option (`test_stalled_precision.py`).

The files were first written by this module's `--write-golden` (`pytest tests/test_golden_options.py --write-golden`)
run in a checkout of commit 334f3c9 (Nov 30, 2026), the tree where the two engines were last held equal on these
values. They have since been rewritten in this tree as its Python rules and kind table changed (six commits from
Dec 1 to Dec 8, 2026, the last two 47ee1fd0, when `loss_mask_empty` joined, and 03e6a4d7), and the `top_k` files were
deleted on Dec 6, 2026, so they hold this tree's own Python answer, not the old engine pair's. A file holds, for each record set, the records' count
and hash, `incidents`, `kind_checks`, `not_checked`, `run_state`, and of the per-step MoE `samples` their count
and each one that flags an expert, with its rule (four of the values show only there on these sets), compared
as `test_golden.py` compares (numbers to 1e-12). `--write-golden` rewrites only these files, and only those that no longer hold.
"""

from __future__ import annotations

import functools
import importlib.util
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

import tensorquill

from _cases import CASES
from test_golden import brief, changes, parsed, records_hash, tagged, text

OPTIONS_FOLDER = Path(__file__).resolve().parent / "golden" / "options"
GENERATE = Path(__file__).resolve().parents[2] / "experiments" / "moe-bakeoff" / "generate.py"
JUDGED = ("incidents", "kind_checks", "not_checked", "run_state", "samples")
SEEDED = "gate 1 seeded"
OPTIONS: list[dict] = (
    [{"overload_threshold": v} for v in (0.0, 0.2, 0.5, 0.9)]
    + [{"drift_tolerance": v} for v in (0.0, 1e-3, 0.5)]
    + [{"starve_window": v} for v in (1, 10, 20)]
    + [{"starve_ratio": v} for v in (0.0, 0.5, 0.9)]
    # Every stall an incident, a 16-bit weight's too (Dec 1, 2026), on the sets with a weight check: written by this
    # tree, and held equal, set by set, to the golden files those sets had before the option (`test_stalled_precision`).
    + [{"below_precision": "incident"}]
)
STALL_OPTIONS = ("below_precision",)  # the options judged on the sets with a weight check, not the MoE and replica sets


def option_id(option: dict) -> str:
    return ",".join(f"{key}={value}" for key, value in option.items())


def file_name(option: dict) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", option_id(option).lower()).strip("-") + ".json"


@functools.lru_cache(maxsize=None)
def seeded() -> list[dict]:
    """Gate 1's seeded fixture, written and read back as `test_golden.records` does. Only this fixture is built:
    the bake-off's script makes each fixture's records on request."""
    spec = importlib.util.spec_from_file_location("moe_bakeoff_generate_options", GENERATE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    fixture = module.BY_NAME["seeded"]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "seeded.jsonl"
        sink = tensorquill.JsonlSink(path)
        sink.write(fixture.records())
        sink.close()
        return tensorquill.load_records(path, all_attempts=True)


@functools.lru_cache(maxsize=None)
def option_sets(names: tuple[str, ...] = ()) -> dict[str, list[dict]]:
    """The record sets the options `names` can change: those with MoE counts or a replica spread, or for a stall
    option (`STALL_OPTIONS`) those with a weight check."""
    if any(name in STALL_OPTIONS for name in names):
        return {name: records for name, records in CASES.items() if any("weights_unchanged" in r for r in records)}
    sets = {name: records for name, records in CASES.items()
            if any(r.get("moe") or r.get("replica_spread") for r in records)}
    return {**sets, SEEDED: seeded()}


FLAG_KEYS = ("step", "layer", "router", "missing", "overloaded", "dead", "starved", "overload_rule")


def flagged_samples(samples: list[dict]) -> dict:
    """What an option can change in the per-step MoE samples, kept small: how many samples there are, and each
    sample that flags an expert (overloaded, dead or starved) or is missing, with its rule. A sample's counts and
    diversity are read from the record, which no option changes."""
    flagged = [{key: s[key] for key in FLAG_KEYS if key in s} for s in samples
               if s.get("missing") or s.get("overloaded") or s.get("dead") or s.get("starved")]
    return {"count": len(samples), "flagged": flagged}


def document(option: dict) -> dict:
    """What the detectors give under `option` on every set, as its file is read back."""
    found: dict[str, Any] = {"option": option}
    for name, records in option_sets(tuple(option)).items():
        evidence = tensorquill.build_evidence(records, **option)
        found[f"{name} | records"] = {"count": len(records), "sha256": records_hash(records)}
        for key in JUDGED:
            found[f"{name} | {key}"] = evidence.get(key, [])
        found[f"{name} | samples"] = flagged_samples(evidence["samples"])
    return parsed(text(tagged(found)))


def write_options(folder: Path = OPTIONS_FOLDER) -> list[str]:
    """Make `folder` hold what the detectors give now for each option value; name the files written or removed. A
    file that still holds is left as it is, and nothing outside `folder` is touched."""
    folder.mkdir(parents=True, exist_ok=True)
    touched = []
    for option in OPTIONS:
        path, now = folder / file_name(option), document(option)
        try:
            held = parsed(path.read_text(encoding="utf-8"))
            current = set(held) == set(now) and not any(changes(held[key], now[key], key) for key in now)
        except (OSError, ValueError):
            current = False
        if not current:
            path.write_text(text(now), encoding="utf-8")
            touched.append(path.name)
    for path in sorted(folder.glob("*.json")):
        if path.name not in map(file_name, OPTIONS):
            path.unlink()
            touched.append(path.name)
    return touched


@pytest.fixture(scope="module", autouse=True)
def _rewritten(request):
    if request.config.getoption("--write-golden", default=False):
        touched = write_options()
        reporter = request.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(f"\n--write-golden wrote or removed {len(touched)} of {len(OPTIONS)} files in {OPTIONS_FOLDER}")


def test_the_option_sets_are_the_ones_frozen_and_hold_what_the_options_judge():
    assert sorted(path.name for path in OPTIONS_FOLDER.glob("*.json")) == sorted(map(file_name, OPTIONS))
    sets = option_sets()
    assert sorted(sets) == ["edge apart", "everything", SEEDED, "moe edges", "routing entropy"], sorted(sets)
    assert not any("unseen" in name for name in sets)
    recorded = {k for records in sets.values() for r in records for k in (r.get("moe_top_k") or {}).values()}
    assert 1 in recorded and any(k >= 3 for k in recorded), recorded
    assert any(r.get("replica_spread") for records in sets.values() for r in records)


@pytest.mark.parametrize("option", OPTIONS, ids=option_id)
def test_the_detectors_under_an_option_still_give_the_frozen_file(option):
    held = parsed((OPTIONS_FOLDER / file_name(option)).read_text(encoding="utf-8"))
    now = document(option)
    assert set(held) == set(now), sorted(set(held) ^ set(now))
    found = [change for key in now for change in changes(held[key], now[key], key)]
    assert found == [], "\n".join(brief(found)) + "\nif the change is meant, rewrite with --write-golden and read the diff"


@pytest.mark.parametrize("option", OPTIONS, ids=option_id)
def test_each_option_value_moves_an_incident_or_a_sample_on_some_set(option):
    """Without this a file could freeze an option that the detectors ignore. On these sets two values (overload
    0.0 and 0.2) move no incident, only which experts a step's sample flags."""
    def judged(evidence: dict) -> tuple:
        return evidence["incidents"], evidence["samples"]

    usual = {name: judged(tensorquill.build_evidence(records)) for name, records in option_sets(tuple(option)).items()}
    moved = [name for name, records in option_sets(tuple(option)).items()
             if judged(tensorquill.build_evidence(records, **option)) != usual[name]]
    assert moved, option
