"""The judge's report (one-engine contract, rule J5): a rank's report made in Python from a `RankJudge`'s
evidence (`judge.report_from_evidence`), read back through `read_server_report` and the store reader that exists
(`_report_evidence`), gives the evidence `build_evidence` gives on the same records, in everything a store reader
shows. Held over every golden record set and every list of records in the shared fixtures, one rank at a time,
with the same status handed to both sides. No server binary is needed: the report is written where the server
would store it, beside empty files named as the rank's parts.

The keys a report does not carry, as the Rust report did not (`NOT_CARRIED`), and the values it cannot carry as
they are (a NaN or an infinity is null, as in the Rust report, which `differences` allows; a lone surrogate is
U+FFFD; an integer a double cannot hold is null) are pinned here too, with the cross-rank object (J6) against the
Python functions it is made with, and each incident's `sentence`: the line the summaries print for it, which a report
carries for readers of the server and readers of the evidence leave out.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import time
from pathlib import Path

import pytest

import tensorquill
from tensorquill import activation_compare as ac
from tensorquill import evidence as ev
from tensorquill import judge as jd
from tensorquill.data_checks import _hashed_steps, _ranks_compared, detect_duplicate_batches
from tensorquill.identity import MalformedRecordError, is_scalar_record

from _records import differences

FIXTURES = Path(__file__).parent / "fixtures"
HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None

# What a store reader shows of one rank, compared key by key.
SHOWN = ("incidents", "kind_checks", "not_checked", "run_state", "skipped_updates", "checkpoint_tensors",
         "head_trends", "moe_source", *ev.MEASUREMENT_BLOCKS, "run_id", "rank", "overload_threshold",
         "starve_window", "starve_ratio", "watchdog", "run")
# What `build_evidence` gives and a report does not carry (the Rust report did not either): per-step data, which
# stays in the parts, and what one rank's view of a report never showed. `thresholds` moves under `detection`.
NOT_CARRIED = {"samples", "layer_count", "expert_count", "router_names", "top_k", "weight_trends", "superseded_rows",
               "replica", "memory", "thresholds", "ranks_in_source", "lines_left_out", "compute_at_risk"}


def _record_lists() -> dict[str, list[dict]]:
    """Every list of records in the shared fixtures (a list of objects that each have a `step` and a run ID or a
    schema version), by where it is."""
    found: dict[str, list[dict]] = {}

    def walk(value, where):
        if isinstance(value, list) and value and all(
                isinstance(item, dict) and "step" in item and ("schema_version" in item or "run_id" in item)
                for item in value):
            found[where] = value
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{where}/{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{where}[{index}]")

    for path in sorted(FIXTURES.rglob("*.json")):
        walk(json.loads(path.read_text(encoding="utf-8")), path.relative_to(FIXTURES).as_posix())
    return found


RECORD_LISTS = _record_lists()


def _golden_names() -> list[str]:
    if not HAS_PYARROW:
        return []
    from test_golden import NAMES

    return list(NAMES)


def _golden(name: str) -> list[dict]:
    from test_golden import records

    return records(name)


def _by_rank(records: list[dict]) -> dict[tuple, list[dict]]:
    """The records of each run and rank, in their order (a rank's report is of one run and one rank)."""
    out: dict[tuple, list[dict]] = {}
    for record in records:
        out.setdefault((ev.run_of(record), record.get("rank", 0)), []).append(record)
    return out


def _newest(records: list[dict]) -> tuple[int, int, list]:
    """The attempt and last step of the rank's newest part, as the server would name it, and its attempts in the
    order they first appear (`attempts.json`)."""
    training = [r for r in records if not is_scalar_record(r)]
    order = list(dict.fromkeys(r.get("attempt", 0) for r in training))
    effective = ev.resolve_attempts(training)
    newest = order[-1]
    return newest, max(int(r["step"]) for r in effective if r.get("attempt", 0) == newest), order


def _status(rank: int, attempt: int, last: int) -> dict:
    return {"schema_version": 1, "summary": "finished", "written_at_ms": int(time.time() * 1000), "world_size": 1,
            "ranks": [{"rank": rank, "state": "finished", "attempt": attempt, "last_step": last}]}


def _judged(records: list[dict]) -> tuple[dict, int, int, list]:
    """The report a judge fed `records` makes, with the newest attempt, its last step and the attempts' order."""
    judge = ev.RankJudge(samples=False)
    judge.feed(records)
    attempt, last, order = _newest(records)
    report = jd.report_from_evidence(judge.evidence(), attempt=attempt, last_step=last, steps=judge.count,
                                     moe_flagged=judge.moe_flagged())
    return report, attempt, last, order


def _read_back(base: Path, records: list[dict]) -> tuple[dict, dict, dict]:
    """The evidence read back from the report where the server would store it, `build_evidence`'s on the same
    records with the same status, and the report."""
    report, attempt, last, order = _judged(records)
    body = jd.report_body(report)
    folder = base / "runs" / str(report["run_id"]) / f"rank={report['rank']}"
    (folder / f"attempt={attempt}").mkdir(parents=True)
    (folder / f"attempt={attempt}" / f"part-{0:08}-{last:08}.parquet").write_bytes(b"")
    (folder / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": a} for a in order]}), encoding="utf-8")
    (folder / "incidents.json").write_bytes(body)
    look = ev.read_server_report(folder)
    assert look["state"] == "current", look
    status = ev.read_watchdog(_status(report["rank"], attempt, last))
    return ev._report_evidence(folder, look, status), tensorquill.build_evidence(records, watchdog=status), report


def _j5(base: Path, records: list[dict]) -> list[str]:
    got, want, _ = _read_back(base, records)
    found = []
    for key in SHOWN:
        if (key in want) != (key in got):
            found.append(f"{key}: in build_evidence {key in want}, read back {key in got}")
        elif key in want:
            found += differences(want[key], got[key], key)
    left = sorted(set(want) - set(got) - NOT_CARRIED)
    if left:
        found.append(f"keys of build_evidence not read back and not listed as not carried: {left}")
    return found


def _usable(records: list[dict]) -> bool:
    """Whether `build_evidence` judges these records (a fixture may hold records it refuses by design) and the run
    ID can name a store folder."""
    try:
        tensorquill.build_evidence(records)
    except (ValueError, MalformedRecordError, TypeError, KeyError):
        return False
    run = ev.run_of(records[0])
    return any(not is_scalar_record(r) for r in records) and re.fullmatch(r"[A-Za-z0-9._-]+|None", str(run)) is not None


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed (the golden record sets are made through it)")
@pytest.mark.parametrize("name", _golden_names() or ["(none)"])
def test_a_report_read_back_gives_build_evidence_on_each_golden_record_set(tmp_path, name):
    assert _j5(tmp_path, _golden(name)) == []


@pytest.mark.parametrize("where", sorted(RECORD_LISTS))
def test_a_report_read_back_gives_build_evidence_on_each_fixture_list(tmp_path, where):
    checked = 0
    for index, (_, records) in enumerate(_by_rank(RECORD_LISTS[where]).items()):
        if not _usable(records):
            continue
        assert _j5(tmp_path / str(index), records) == [], where
        checked += 1
    if not checked:
        pytest.skip("build_evidence refuses every rank of this list, by design of the fixture")


def test_the_report_holds_what_the_rust_report_held_and_names_its_engine():
    report, *_ = _judged([{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                           "grad_norm": 1.0, "loss": 1.0} for s in range(5)])
    assert {"schema_version", "source", "engine", "run_id", "rank", "attempt", "last_step", "steps", "rebuilds",
            "checked", "not_checked", "kind_checks", "thresholds", "moe_flagged", "memory", "head_trends",
            "incidents"} <= set(report)
    assert (report["source"], report["engine"], report["attempt"], report["last_step"], report["steps"]) == (
        "tensorquill-server", "python", 1, 4, 5)
    assert report["checked"] == list(ev.SERVER_KINDS) and set(report["kind_checks"]) == set(ev.SERVER_KINDS)
    assert report["thresholds"]["spike_sustain"] == ev.SPIKE_SUSTAIN
    assert {k: report["thresholds"][k] for k in ev.THRESHOLD_NAMES} == ev.THRESHOLD_DEFAULTS


def test_a_scalar_that_is_not_finite_reads_null_in_an_incidents_context_as_in_the_rust_report():
    """A rank's parts spell a NaN scalar "nan" (the capture's spelling) and its file holds a float;
    either way the incident's context carries null, as the Rust report did."""
    incident = {"kind": "grad_spike", "step": 3,
                "scalars": {"loss": {"value": "nan", "median_before": 1.0}, "x": {"value": math.inf, "median_before": None}}}
    report = jd.report_from_evidence({"run_id": "r", "rank": 0, "incidents": [incident]}, attempt=1, last_step=3, steps=4)
    back = json.loads(jd.report_body(report))
    assert back["incidents"][0]["scalars"] == {"loss": {"value": None, "median_before": 1.0},
                                               "x": {"value": None, "median_before": None}}


def test_what_json_cannot_carry_is_made_safe_for_every_reader_of_the_server():
    """I3b: the intake takes only what every reader reads back. A lone surrogate (which Python's json reads from an
    escape into a string, and writes back as that escape) is U+FFFD, a NaN or an infinity is null, and so is an
    integer no double holds; the body is strict JSON in UTF-8."""
    lone = "a" + chr(0xDC80) + "b"
    document = {"text": lone, lone: [math.nan, math.inf, -math.inf, 10 ** 400, 2 ** 64, (1, 2)], "n": 1.5}
    body = jd.report_body(document)
    text = body.decode("utf-8")
    assert "\\ud" not in text.lower()

    def refuse(token):
        raise ValueError(token)

    back = json.loads(text, parse_constant=refuse)
    assert back == {"text": "a�b", "a�b": [None, None, None, None, 2 ** 64, [1, 2]], "n": 1.5}


def _cross_lists() -> list[str]:
    return sorted(where for where, records in RECORD_LISTS.items()
                  if len({r.get("rank", 0) for r in records}) > 1 and len({ev.run_of(r) for r in records}) == 1)


@pytest.mark.parametrize("where", _cross_lists())
def test_the_cross_rank_object_is_what_the_python_functions_give_on_the_records(where):
    """J6: each rank's `RankCross` fed that rank's records, in two feeds where the judge takes the second forward,
    gives the object the status carries: `detect_duplicate_batches` of every rank's effective records without its
    `kind`, `ranks_compared`, and `compare_replicas` of every record as written, as the server's object, with the
    ranks' activations compared (`activation_across_ranks`) under its `probe` where any rank wrote a `replica_probe`."""
    records = RECORD_LISTS[where]
    try:
        expected_replica = ev.replica_across_ranks(records)
        resolved = ev.resolve_attempts([r for r in records if not is_scalar_record(r)])
    except (ValueError, MalformedRecordError, TypeError, KeyError):
        pytest.skip("the Python functions refuse these records, by design of the fixture")
    crosses = {}
    for (_, rank), own in _by_rank(records).items():
        cross = crosses[rank] = jd.RankCross(rank)
        judge = ev.RankJudge(rank=rank, samples=False)
        half = len(own) // 2
        try:
            first = judge.feed(own[:half])
            second = judge.feed(own[half:]) if first == "ok" else ev.START_OVER
        except (ValueError, MalformedRecordError, TypeError, KeyError):
            pytest.skip("RankJudge refuses these records, by design of the fixture")
        if second == "ok":
            cross.feed(own[:half])
            cross.feed(own[half:])
        else:
            cross.feed(own)
    made = jd.cross_rank_object(crosses, ev.DRIFT_TOLERANCE)
    found = detect_duplicate_batches(resolved)
    assert made["duplicate_batches"] == ({k: v for k, v in found.items() if k != "kind"} if found else None)
    assert made["ranks_compared"] == _ranks_compared(_hashed_steps(resolved))
    if expected_replica is None:
        expected_replica = ev._replica_object(ev.compare_replicas(records), ev.DRIFT_TOLERANCE)
    probe = ev.activation_across_ranks(records)
    probe = ac.status_section(probe) if probe is not None and ac.asked(probe) else None
    # The compare's numbers are as the records spell them ("nan"), on both sides: compared as they are.
    assert made["replica"].get("probe") == probe
    without = {k: v for k, v in made["replica"].items() if k != "probe"}
    assert differences(expected_replica, without, "replica") == []


CHECKPOINT = json.loads((FIXTURES / "checkpoint" / "cases.json").read_text(encoding="utf-8"))["cases"]
CHECKPOINT_RECORDS = sorted(name for name, body in CHECKPOINT.items() if body["group"] == "records")


def _status_beside(folder: Path, report: dict) -> None:
    status = {"schema_version": 1, "run_id": report["run_id"], "summary": "finished", "server_running": True,
              "refresh_seconds": 30.0, "written_at_ms": int(time.time() * 1000), "world_size": 1, "missing_ranks": [],
              "incidents": [], "ranks": [{"rank": report["rank"], "attempt": report["attempt"],
                                          "last_step": report["last_step"], "state": "finished"}]}
    (folder.parent / "watchdog.json").write_text(json.dumps(status), encoding="utf-8")


@pytest.mark.parametrize("name", CHECKPOINT_RECORDS)
def test_a_reports_checkpoint_tensors_reach_the_all_ranks_view_as_build_evidence_gives_them(tmp_path, name):
    """The block reaches `checkpoint_tensors_by_rank` through the reports (a report that dropped
    it survived before: no record list of the fixtures held one)."""
    records = [{"schema_version": 1, "run_id": "ckpt", **r} for r in CHECKPOINT[name]["records"]]
    want = tensorquill.build_evidence(records)
    got, _, report = _read_back(tmp_path, records)
    folder = tmp_path / "runs" / "ckpt" / f"rank={report['rank']}"
    _status_beside(folder, report)
    block = want.get("checkpoint_tensors")
    assert report.get("checkpoint_tensors") == block and got.get("checkpoint_tensors") == block
    view = ev.all_ranks_evidence(folder.parent)
    assert view.get("checkpoint_tensors_by_rank") == ([{"rank": report["rank"], "checkpoint_tensors": block}]
                                                      if block else None)


def test_some_checkpoint_case_holds_a_block():
    assert any(tensorquill.build_evidence([{"schema_version": 1, "run_id": "ckpt", **r}
                                           for r in CHECKPOINT[name]["records"]]).get("checkpoint_tensors")
               for name in CHECKPOINT_RECORDS)


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed (the golden record sets are made through it)")
def test_a_reports_moe_flagged_is_what_the_samples_say_and_reaches_detection(tmp_path):
    """`moe_flagged` is the count of samples with an overloaded or dead expert and the last step
    of one, as `compact` counts them from `build_evidence`'s samples, and `detection.moe_flagged` of the evidence
    read back is it (a report with zero survived before)."""
    from tensorquill.compact import _flagged

    flagged_somewhere = False
    for index, name in enumerate(_golden_names()):
        records = _golden(name)
        samples = tensorquill.build_evidence(records)["samples"]
        flagged = [s for s in samples if _flagged(s)]
        expected = {"samples": len(flagged), "last_step": max((int(s["step"]) for s in flagged), default=None)}
        got, _, report = _read_back(tmp_path / str(index), records)
        assert report["moe_flagged"] == expected, name
        assert got["detection"]["moe_flagged"] == expected, name
        flagged_somewhere |= bool(flagged)
    assert flagged_somewhere


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed (the golden record sets are made through it)")
def test_a_reports_memory_is_build_evidences_and_gives_the_all_ranks_imbalance(tmp_path):
    """`memory` is the evidence's latest reading, and the all-ranks view's `memory_imbalance`
    (`detect_memory_imbalance` over each judged rank's report's `memory`) is what it is over `build_evidence`'s
    (a report with null survived before)."""
    sets = [name for name in _golden_names() if tensorquill.build_evidence(_golden(name)).get("memory")]
    assert len(sets) >= 2, sets
    reports, wanted = {}, {}
    for index, name in enumerate(sets):
        records = _golden(name)
        want = tensorquill.build_evidence(records)
        _, _, report = _read_back(tmp_path / str(index), records)
        assert differences(want["memory"], report["memory"], name) == []
        reports[index], wanted[index] = report["memory"], want["memory"]
    found = 0
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            expected = ev.detect_memory_imbalance({0: wanted[a], 1: wanted[b]})
            assert ev.detect_memory_imbalance({0: reports[a], 1: reports[b]}) == expected
            found += expected is not None
    assert found, "no pair of the golden sets differs enough for an imbalance: the test would not bite"


@pytest.mark.parametrize("where", _cross_lists())
def test_the_comparison_kept_between_looks_is_the_python_functions_whatever_the_pieces(where):
    """A run's comparison kept between looks (`RunReplica`), given each rank's records three at a
    time with the ranks taking turns and the result looked at after each piece, then one rank forgotten and given
    all its records again, gives what `compare_replicas` gives on all the records (`legacy` in step order), and
    nothing is spoiled by giving a rank the same observations again."""
    records = RECORD_LISTS[where]
    try:
        expected = ev.compare_replicas(records)
    except (ValueError, MalformedRecordError, TypeError, KeyError):
        pytest.skip("the Python functions refuse these records, by design of the fixture")
    if "legacy" in expected:
        expected["legacy"] = sorted(expected["legacy"], key=lambda e: (e["step"], e["rank"]))
    by_rank = {rank: [jd._replica_part(r) for r in own if jd._observed(r)] for (_, rank), own in _by_rank(records).items()}
    kept = jd.RunReplica(ev.DRIFT_TOLERANCE)
    longest = max((len(own) for own in by_rank.values()), default=0)
    for start in range(0, longest, 3):
        for rank, own in sorted(by_rank.items()):
            kept.take(rank, own[start:start + 3])
        kept.current()

    def result():
        found = dict(kept.current())
        if "legacy" in found:
            found["legacy"] = sorted(found["legacy"], key=lambda e: (e["step"], e["rank"]))
        return found

    assert differences(expected, result(), "pieces") == []
    first = min(by_rank)
    kept.forget(first)
    kept.take(first, by_rank[first])
    kept.settle()
    assert not kept.spoiled
    assert differences(expected, result(), "forgotten and given again") == []


def _observed_row(rank: int, step: int, group: list[int], fp: float = 1.0) -> dict:
    return {"schema_version": 1, "run_id": "r", "rank": rank, "attempt": 1, "step": step,
            "replica": {"v": 1, "launch": "l", "group": group, "params": {"w": {"fp": [fp, 2.0, 0.5]}}}}


def _result(kept) -> dict:
    found = dict(kept.current())
    if "legacy" in found:
        found["legacy"] = sorted(found["legacy"], key=lambda e: (e["step"], e["rank"]))
    return found


def _expected(records) -> dict:
    found = ev.compare_replicas(records)
    if "legacy" in found:
        found["legacy"] = sorted(found["legacy"], key=lambda e: (e["step"], e["rank"]))
    return found


@pytest.mark.parametrize("how", ["later_launch", "ended"])
def test_a_step_a_rank_never_gives_is_let_go_once_the_rank_is_past_it_or_ended(how):
    """A group of three of which rank 2 gives no observation. Its steps read insufficient, as
    `compare_replicas` says at every look; once rank 2 observes under a launch known to come after this one
    (`later_launch`), or the status says rank 2 ended (`ended`), the step is final and its observations are let go,
    and the result does not change."""
    kept = jd.RunReplica(ev.DRIFT_TOLERANCE)
    given: list[dict] = []
    for step in range(0, 200, 10):
        rows = [_observed_row(rank, step, [0, 1, 2], 1.0 + (0.5 if (rank, step) == (1, 60) else 0.0)) for rank in (0, 1)]
        for rank in (0, 1):
            kept.take(rank, [jd._replica_part(rows[rank])])
        given += rows
        if how == "later_launch":  # rank 2 observes under a launch rank 0's attempts give as after this one
            kept.look_at({0: [(0, step, frozenset({"l"})), (0, 0, frozenset({"later"}))], 1: [(0, step, frozenset({"l"}))],
                          2: [(0, 0, frozenset({"later"}))]}, ())
        assert differences(_expected(given), _result(kept), f"step {step}") == []
    held = [key for key, seen in kept.cells.items() if key not in kept.final]
    if how == "later_launch":
        assert held == []  # every step final: only digests kept
    else:
        assert len(held) == 20
        kept.look_at({}, {2})
        assert differences(_expected(given), _result(kept), "ended") == []
        assert [key for key in kept.cells if key not in kept.final] == []
    assert all(isinstance(value, bytes) and len(value) == 16 for key in kept.final for value in kept.cells[key].values())
    # An observation for a step rank 2 was taken to be past spoils the comparison: it is made again from the records.
    kept.take(2, [jd._replica_part(_observed_row(2, 60, [0, 1, 2]))])
    assert kept.spoiled


def test_past_is_judged_within_the_launch_never_from_another_attempts_steps():
    """A rank whose attempt 1 under launch L1 reached step 79 is not past step 50 of launch L2 (its attempt 2, under
    L2, has not come yet); it is past L1's step 50, and once its attempt 2 observed under L2 up to step 60, past L2's
    50 and not its 70. A rank that never named a launch is past it only once it observed under a launch known to
    come after it (a rank whose attempts named both, in that order) or ended; an attempt that named no launch, however
    far it went, and the order launches reached the comparison in, count for nothing."""
    kept = jd.RunReplica(ev.DRIFT_TOLERANCE)
    kept.look_at({1: [(0, 79, frozenset({"L1"}))]}, ())
    assert kept._past(1, "L1", 50) and not kept._past(1, "L2", 50)
    kept.look_at({1: [(0, 79, frozenset({"L1"})), (40, 60, frozenset({"L2"}))]}, ())
    assert kept._past(1, "L2", 50) and not kept._past(1, "L2", 70) and kept._past(1, "L1", 50)
    # Rank 2 named only L2: past L1 once a rank's attempts give L1 before L2, never before.
    kept.look_at({2: [(0, 9, frozenset({"L2"}))]}, ())
    assert not kept._past(2, "L1", 5)
    kept.look_at({2: [(0, 9, frozenset({"L2"}))], 0: [(0, 9, frozenset({"L1"})), (0, 9, frozenset({"L2"}))]}, ())
    assert kept._past(2, "L1", 5) and not kept._past(2, "L3", 5)
    # The other way round, L2 then L1 in rank 0's attempts: rank 2 under L2 is not past L1.
    kept.look_at({2: [(0, 9, frozenset({"L2"}))], 0: [(0, 9, frozenset({"L2"})), (0, 9, frozenset({"L1"}))]}, ())
    assert not kept._past(2, "L1", 5)
    # An attempt that named no launch is past nothing, however far it went.
    kept.look_at({1: [(0, 90, frozenset())]}, ())
    assert not kept._past(1, "L2", 50)
    kept.look_at({}, {1})
    assert kept._past(1, "L2", 10**9)


def test_a_late_gathered_spread_for_a_final_step_makes_its_share_again_without_spoiling():
    """Rank 2 gives only gathered spreads scoped to ranks 0 and 1's group, after their steps were
    final. Each spread changes what the step's group covers: its share is made again from what was kept, the result
    is `compare_replicas`' on every record so far, and nothing is spoiled."""
    kept = jd.RunReplica(ev.DRIFT_TOLERANCE)
    given: list[dict] = []
    for step in range(0, 100, 10):
        rows = [_observed_row(rank, step, [0, 1], 1.0 + (0.5 if (rank, step) == (1, 60) else 0.0)) for rank in (0, 1)]
        for rank in (0, 1):
            kept.take(rank, [jd._replica_part(rows[rank])])
        given += rows
    kept.current()
    assert len(kept.final) == 10
    for step in range(0, 100, 10):
        spread = {"schema_version": 1, "run_id": "r", "rank": 2, "attempt": 1, "step": step,
                  "replica_spread": {"w": [1.0, 0.0] if step == 60 else [0.0, 0.0]},
                  "replica_spread_scope": {"launch": "l", "group": [0, 1]}}
        kept.take(2, [jd._replica_part(spread)])
        given.append(spread)
        assert differences(_expected(given), _result(kept), f"spread at {step}") == []
        assert not kept.spoiled


def test_a_final_step_given_another_observation_spoils_the_comparison():
    rows = [{"schema_version": 1, "run_id": "r", "rank": rank, "attempt": 1, "step": 0,
             "replica": {"v": 1, "launch": "l", "group": [0, 1], "params": {"w": {"fp": [1.0, 2.0]}}}} for rank in (0, 1)]
    kept = jd.RunReplica(ev.DRIFT_TOLERANCE)
    kept.take(0, [rows[0]])
    kept.take(1, [rows[1]])
    kept.current()
    assert ("l", 0) in kept.final and not kept.spoiled
    kept.forget(1)
    kept.take(1, [{**rows[1], "replica": {**rows[1]["replica"], "params": {"w": {"fp": [3.0, 2.0]}}}}])
    kept.settle()
    assert kept.spoiled


def test_an_incidents_file_that_is_not_utf8_reads_unreadable(tmp_path):
    """Before, `read_text` raised `UnicodeDecodeError` (a `ValueError`) out of every reader."""
    folder = tmp_path / "runs" / "r" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / "part-00000000-00000004.parquet").write_bytes(b"")
    (folder / "incidents.json").write_bytes(b'{"schema_version": 1, "source": "\xff\xfe"}')
    look = ev.read_server_report(folder)
    assert (look["state"], look["reason"]) == ("unreadable", "incidents.json is not UTF-8 text")


# --- each incident's sentence ----------------------------------------------------------------------
# A report gives each incident the line a summary prints for it (`sentence`), for readers of the server, which serves
# the report as stored; readers of the evidence leave it out (the read-back tests above hold that, since each report
# there carries sentences).

_MOE_KINDS = ("moe_imbalance", "starved_experts")


def _every_rank_set() -> list[tuple[str, list[dict]]]:
    sets = [(where, own) for where, records in sorted(RECORD_LISTS.items()) for own in _by_rank(records).values()]
    sets += [(name, own) for name in _golden_names() for own in _by_rank(_golden(name)).values()]
    return [(where, own) for where, own in sets if _usable(own)]


def test_each_incident_of_a_report_carries_the_line_the_summaries_print_for_it():
    """Over every golden record set and fixture list, each incident a report holds has `sentence`: the line one rank's
    summary prints for it, and for every kind the line the all-ranks summary prints for its group (one rank, so no
    rank's numbers are named). `moe_imbalance` and `starved_experts` have the all-ranks line, which is one line
    made from the incident: one rank's summary tells them over several lines with the routers' samples."""
    kinds, wrong = set(), []
    for where, records in _every_rank_set():
        judge = ev.RankJudge(samples=False)
        judge.feed(records)
        evidence = judge.evidence()
        report = jd.report_from_evidence(evidence, attempt=1, last_step=0, steps=judge.count)
        rank_lines = set(ev.incident_summary(evidence).splitlines())
        combined = ev.combine_rank_evidence({evidence.get("rank") or 0: evidence})
        group_lines = set(ev.incident_summary({**combined, "view": ev.ALL_RANKS_VIEW}).splitlines())
        for incident in report["incidents"]:
            kinds.add(incident["kind"])
            sentence = incident.get("sentence")
            if not isinstance(sentence, str) or f"  - {sentence}" not in group_lines:
                wrong.append((where, incident["kind"], sentence))
            elif incident["kind"] not in _MOE_KINDS and sentence not in rank_lines:
                wrong.append((where, incident["kind"], sentence))
    assert wrong == []
    # The fixture lists alone hold no starved_experts or memory_growth; the golden record sets (read through pyarrow) do.
    assert {"grad_spike", "moe_imbalance", "replica_drift", "non_finite"} <= kinds
    assert not HAS_PYARROW or {"starved_experts", "memory_growth"} <= kinds


def test_a_sentence_is_made_from_the_incident_before_its_values_are_made_safe():
    """A NaN in an incident is null on the wire, and its sentence keeps the words made from the evidence's value."""
    incident = {"kind": "non_finite", "step": 3, "layers": ["a"], "gradients": [], "scalars": {"loss": {"value": math.nan}}}
    report = jd.report_from_evidence({"run_id": "r", "rank": 0, "incidents": [incident]}, attempt=1, last_step=3, steps=4)
    back = json.loads(jd.report_body(report))["incidents"][0]
    assert back["sentence"] == ev.incident_line(incident) == "NaN or Inf at step 3 in a"
    assert back["scalars"] == {"loss": {"value": None}}


def test_a_sentence_is_cut_at_its_cap_with_an_ellipsis_and_is_safe_for_the_wire():
    """A sentence longer than `SENTENCE_CAP` characters is cut to that length, its last character an ellipsis; one at
    the cap is whole; a lone surrogate in it is U+FFFD on the wire."""
    cap = jd.SENTENCE_CAP
    assert cap == 1000
    head = "NaN or Inf at step 3 in "
    long = {"kind": "non_finite", "step": 3, "layers": ["x" * 5000], "gradients": []}
    exact = {"kind": "non_finite", "step": 3, "layers": ["y" * (cap - len(head))], "gradients": []}
    odd = {"kind": "non_finite", "step": 3, "layers": ["a" + chr(0xDC80)], "gradients": []}
    report = jd.report_from_evidence({"run_id": "r", "rank": 0, "incidents": [long, exact, odd]}, attempt=1,
                                     last_step=3, steps=4)
    back = json.loads(jd.report_body(report))["incidents"]
    assert len(back[0]["sentence"]) == cap and back[0]["sentence"] == (head + "x" * 5000)[:cap - 1] + "…"
    assert back[1]["sentence"] == head + "y" * (cap - len(head)) and len(back[1]["sentence"]) == cap
    assert back[2]["sentence"] == head + "a" + chr(0xFFFD)


def test_an_incident_the_describing_function_cannot_read_is_reported_without_a_sentence():
    """A sentence that cannot be made (here an incident without the keys its line reads) leaves the key out of that
    incident only; the rank's report is still made. (Since Dec 6, 2026 an incident `_describe` cannot read gets the
    plain "Incident at step N: kind" line, AUDIT.md B-17; the starved-experts line has no such fallback, so it is used
    here.)"""
    broken = {"kind": "starved_experts", "step": 3, "experts": [{}]}
    good = {"kind": "non_finite", "step": 4, "layers": ["a"], "gradients": []}
    report = jd.report_from_evidence({"run_id": "r", "rank": 0, "incidents": [broken, good]}, attempt=1, last_step=4,
                                     steps=5)
    assert [("sentence" in i) for i in report["incidents"]] == [False, True]
    assert {k: v for k, v in report["incidents"][0].items() if k != "proven"} == broken


def test_a_report_with_or_without_sentences_reads_back_the_same(tmp_path):
    """A reader of the evidence leaves each `sentence` out, so a report from a judge without the key (an older one)
    and one with it read back to the same report and evidence."""
    records = next(own for _, own in _every_rank_set() if len(_judged(own)[0]["incidents"]) >= 2)
    report, attempt, last, order = _judged(records)
    assert all("sentence" in i for i in report["incidents"])
    older = {**report, "incidents": [{k: v for k, v in i.items() if k != "sentence"} for i in report["incidents"]]}
    looks = []
    for name, made in (("with", report), ("without", older)):
        folder = tmp_path / name / "runs" / str(report["run_id"]) / f"rank={report['rank']}"
        (folder / f"attempt={attempt}").mkdir(parents=True)
        (folder / f"attempt={attempt}" / f"part-{0:08}-{last:08}.parquet").write_bytes(b"")
        (folder / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": a} for a in order]}), encoding="utf-8")
        (folder / "incidents.json").write_bytes(jd.report_body(made))
        look = ev.read_server_report(folder)
        assert look["state"] == "current"
        looks.append((look["report"], ev._report_evidence(folder, look, None)))
    assert looks[0][0] == looks[1][0]
    assert looks[0][1]["incidents"] == looks[1][1]["incidents"]
    assert not any("sentence" in i for i in looks[0][1]["incidents"])


ENTROPY_CASES = json.loads((Path(__file__).parent / "fixtures" / "token_entropy" / "cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(name for name, case in ENTROPY_CASES.items() if "capture" in case))
def test_each_refused_router_of_the_token_entropy_cases_reads_back_from_the_report_as_not_checked(tmp_path, name):
    """A router whose token entropy the capture refused (`fixtures/token_entropy/cases.json`'s cases with a
    `capture` field) is read back from the judge's report as the case's `not_checked` entry, with the kind
    unavailable, as `build_evidence` gives it."""
    case = ENTROPY_CASES[name]
    got, want, _ = _read_back(tmp_path, case["records"])
    entries = [n for n in got["not_checked"] if n.get("check") == "token_entropy"]
    assert entries == [case["expected"]["not_checked"]]
    assert got["kind_checks"]["routing_entropy_collapse"]["value"] == "unavailable"
    assert got["not_checked"] == want["not_checked"]
