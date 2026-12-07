"""A stall of a weight held as a 16-bit float (BF16 or float16): reported, and not an incident by default.

The kind stays and the stall is still reported, but a stall of a weight held as a 16-bit float, where an update below
the weight's precision rounds away, does not mark the run unhealthy and does not fire the trigger by default. Such stalls are listed under `kind_checks.stalled_weights.below_precision` with that
reason, shown by every reader, and are not incidents; every other stall is judged as before.
`below_precision="incident"` (`build_evidence`, the command line, the watcher and its trigger, the judge's
`--thresholds`) makes them incidents as before, and a report lists the value it was made with, so one made with one
value is not read as the other.

Here: the shared cases (`fixtures/stalled_precision/cases.json`, written by hand from the rule), the option, the
report, the capture's `weights_unchanged_16bit`, and each reader (the one-rank command line and its evidence file,
the all-ranks view, `runs` in text and `--json`, `compare`, the compact file and the MCP server).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill import judge as jd
from tensorquill.trigger import Trigger

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "stalled_precision" / "cases.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
FIXTURES = FIXTURE.parent
OPTIONS = ("shown", "incident")
SRC = Path(__file__).resolve().parents[1] / "src"
LINE = "Stalled weights held as 16-bit floats"


def shape(incident: dict | None) -> dict | None:
    """An incident as the cases spell it."""
    if incident is None:
        return None
    found = {key: incident[key] for key in ("step", "parameters", "stalled", "stalled_total")}
    found["onsets"] = [[onset["step"], onset["parameters"]] for onset in incident["onsets"]]
    for key in ("below_precision_count", "dtype_not_read", "classed_at"):
        if key in incident:
            found[key] = incident[key]
    return found


def shaped(incident: dict | None, expected: dict | None) -> dict | None:
    """`shape`, with the incident's `optimizer` where the case gives one."""
    found = shape(incident)
    if found is not None and expected is not None and "optimizer" in expected:
        found["optimizer"] = incident["optimizer"]
    return found


def stalled(evidence: dict) -> dict | None:
    return next((i for i in evidence["incidents"] if i["kind"] == "stalled_weights"), None)


def records_of(name: str) -> list[dict]:
    """The case's records, those of its `unread_extra_json` steps as the store's reader gives back a row whose
    `extra_json` could not be read (the column's keys absent, the record marked)."""
    from tensorquill import flight

    unread = set(CASES[name].get("unread_extra_json") or ())
    out = []
    for record in CASES[name]["records"]:
        if record["step"] in unread:
            row = flight.record_to_row(dict(record))
            row["extra_json"] = "{bad json"
            record = flight.row_to_record(row)
        out.append(dict(record))
    return out


# --- the shared cases ------------------------------------------------------------------------


def test_the_cases_are_the_ones_named():
    assert sorted(CASES) == sorted([
        "all_bf16_below_precision_healthy", "all_fp16_below_precision", "all_fp32_incident",
        "mixed_named_16bit_below_precision", "mixed_fp32_named_incident", "bf16_then_fp32_later_onset",
        "no_weight_dtypes_as_before", "mixed_without_names_as_before", "resume_starts_the_streaks_again",
        "float64_and_complex_as_before", "run_state_and_trigger_quiet", "bf16_held_by_no_optimizer_is_an_incident",
        "bf16_ownership_not_established_is_shown", "unread_onset_float32_classed_at_the_next_check",
        "unread_onset_bf16_classed_at_the_next_check", "unread_onset_stall_ends_with_no_row_able_to_say",
        "unread_onset_resume_ends_the_stall", "unread_every_row_of_the_stall",
        "unread_onset_facts_from_the_row_that_classed_it", "unread_onset_two_classed_into_one_onset",
        "unread_late_stall_classed_into_an_onset_that_holds_another",
    ])


def _upto(name: str, option: str) -> list[dict]:
    """The case's records, for `shown_at_onset` only those up to its onset row."""
    records = records_of(name)
    if option == "shown_at_onset":
        return [r for r in records if r["step"] <= CASES[name]["onset_step"]]
    return records


def _judged(name: str, option: str) -> dict:
    """The evidence of the case's records (`_upto`) with `option` (`shown_at_onset`: "shown"), checked against a
    `RankJudge` fed them one record at a time: nothing waits for more records, so the evidence so far is the case's."""
    records, value = _upto(name, option), ("shown" if option == "shown_at_onset" else option)
    evidence = tensorquill.build_evidence(records, below_precision=value)
    judge = ev.RankJudge(below_precision=value)
    for record in records:
        assert judge.feed([dict(record)]) == "ok"
    assert shape(stalled(judge.evidence())) == shape(stalled(evidence))
    assert judge.evidence()["kind_checks"] == evidence["kind_checks"]
    return evidence


@pytest.mark.parametrize("option", [*OPTIONS, "shown_at_onset"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_each_case_gives_what_the_rule_says(name, option):
    expected = CASES[name]["expected"].get(option)
    if expected is None:
        assert option == "shown_at_onset"  # only the cases of an unread onset say what the onset row reads
        return
    evidence = _judged(name, option)
    assert shaped(stalled(evidence), expected["incident"]) == expected["incident"]
    assert evidence["kind_checks"]["stalled_weights"].get("below_precision") == expected["below_precision"]
    assert evidence["kind_checks"]["stalled_weights"]["value"] == expected["kind_value"]
    # The kind marks the run unhealthy only through its incident (a resume's own checks may make the run degraded).
    unhealthy = {kind for reason in evidence["run_state"]["reasons"] if reason.get("state") == "unhealthy"
                 for kind in reason.get("kinds") or ()}
    assert ("stalled_weights" in unhealthy) is expected["unhealthy"]
    assert (evidence["run_state"]["state"] == "unhealthy") is expected["unhealthy"]
    # A trigger fires on an invariant by default; `--fire-kind stalled_weights` names the kind, and fires on no more.
    for trigger in (Trigger("true"), Trigger("true", kinds=["stalled_weights"])):
        assert any(trigger._fires(i) for i in evidence["incidents"]) is expected["trigger_fires"]
    # The whole-run function gives the same incident.
    value = "shown" if option == "shown_at_onset" else option
    assert shaped(tensorquill.detect_stalled_weights(_upto(name, option), below_precision=value),
                  expected["incident"]) == expected["incident"]
    # The summary shows what is shown, and only then.
    shown = [line for line in tensorquill.incident_summary(evidence).splitlines() if line.startswith(LINE)]
    assert len(shown) == (1 if expected["below_precision"] else 0)


def test_the_summary_line_names_the_stalls_the_reason_and_the_option():
    evidence = tensorquill.build_evidence(records_of("run_state_and_trigger_quiet"))
    (line,) = [line for line in tensorquill.incident_summary(evidence).splitlines() if line.startswith(LINE)]
    assert line == (
        "Stalled weights held as 16-bit floats, shown and not an incident: 2 parameters unchanged on 3 weight checks in"
        " a row from step 39 (w, n): an update below the weight's 16-bit precision rounds away; 1 of them had changed"
        " before; an optimizer that stepped holds them. below_precision=\"incident\" (--below-precision incident) makes"
        " them incidents.")
    # The incident of a float32 stall says how many 16-bit ones are shown apart.
    later = tensorquill.build_evidence(records_of("bf16_then_fp32_later_onset"))
    assert "1 more held as 16-bit floats are shown apart, not in this incident" in ev._describe(stalled(later))


def test_the_incident_names_the_weight_dtype_the_record_gives_and_none_it_does_not():
    """Where an optimizer holds every stalled parameter, the line names the dtype the record's `weight_dtypes` gives
    for every trainable parameter, and none when the record gives several or none. Before, it said bf16 whatever the
    weights were, in a float32 run too."""
    incident = stalled(tensorquill.build_evidence(records_of("all_fp32_incident")))
    incident["optimizer"] = {"state": "known", "not_held": [], "not_held_count": 0, "held_count": incident["stalled"]}
    assert incident["weight_dtypes"] == {"float32": 2}

    def line(dtypes):
        given = {key: value for key, value in incident.items() if key != "weight_dtypes"}
        return ev._describe({**given, **({"weight_dtypes": dtypes} if dtypes is not None else {})})

    assert "; an optimizer holds all of them, so check for updates too small for the weight dtype (float32) or a zero" \
        " learning rate" in line({"float32": 2})
    assert "the weights are bfloat16, so check for updates too small for that precision or a zero learning rate" \
        in line({"bfloat16": 2})
    for dtypes in ({"bfloat16": 1, "float32": 1}, None):
        assert "so check for updates too small for the weight dtype or a zero learning rate" in line(dtypes)
    for dtypes in ({"float32": 2}, {"bfloat16": 1, "float32": 1}, None):
        assert "bf16" not in line(dtypes) and "bfloat16" not in line(dtypes)


# --- the option ------------------------------------------------------------------------------


def test_a_value_the_option_does_not_take_is_refused_everywhere(tmp_path):
    records = records_of("all_bf16_below_precision_healthy")
    for bad in ("Shown", "", None, True, 1):
        with pytest.raises(ValueError, match="below_precision must be one of shown, incident"):
            tensorquill.build_evidence(records, below_precision=bad)
        with pytest.raises(ValueError, match="below_precision"):
            ev.RankJudge(below_precision=bad)
    with pytest.raises(ValueError, match="below_precision"):
        tensorquill.detect_stalled_weights(records, below_precision="never")
    with pytest.raises(ValueError, match="below_precision"):
        ev.read_server_report(tmp_path, below_precision="never")
    with pytest.raises(ValueError, match="below_precision"):
        jd._checked_thresholds({"below_precision": "never"})
    assert jd._checked_thresholds({"below_precision": "incident"}) == {"below_precision": "incident"}
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    done = command(path, "--below-precision", "never", cwd=tmp_path)
    assert done.returncode == 2 and "--below-precision: invalid choice: 'never'" in done.stderr


def test_the_evidence_and_the_report_list_the_value_judged_with():
    records = records_of("all_bf16_below_precision_healthy")
    assert "thresholds" not in tensorquill.build_evidence(records)  # the default: the evidence is as before
    asked = tensorquill.build_evidence(records, below_precision="incident")
    assert asked["thresholds"]["below_precision"] == "incident"
    for evidence, value in ((tensorquill.build_evidence(records), "shown"), (asked, "incident")):
        report = jd.report_from_evidence(evidence, attempt=1, last_step=59, steps=60)
        assert report["thresholds"]["below_precision"] == value
        assert ev.applied_thresholds(report)["below_precision"] == value and ev.thresholds_assumed(report) == []
    assert ev.thresholds_line(asked) == ("Thresholds that are not the defaults: the detectors ran here with"
                                         " below_precision 'incident' (default: 'shown').")


def stored_report(tmp_path: Path, report: dict) -> Path:
    """A rank's folder of a store holding `report`, current: one part, whose name only is read."""
    folder = tmp_path / "store" / "runs" / str(report["run_id"]) / f"rank={report['rank']}"
    (folder / "attempt=1").mkdir(parents=True, exist_ok=True)
    (folder / "attempt=1" / f"part-0-{report['last_step']}.parquet").write_bytes(b"")
    (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def test_a_report_made_with_one_value_is_not_read_as_the_other(tmp_path):
    records = records_of("all_bf16_below_precision_healthy")
    shown = jd.report_from_evidence(tensorquill.build_evidence(records), attempt=1, last_step=59, steps=60)
    folder = stored_report(tmp_path, shown)
    assert ev.read_server_report(folder)["state"] == "current"
    assert ev.read_server_report(folder, below_precision="shown")["state"] == "current"
    other = ev.read_server_report(folder, below_precision="incident")
    assert other["state"] == "other_thresholds"
    assert other["reason"] == "the server applied below_precision 'shown' where 'incident' was asked for"
    # A report that does not list the value was made before the option, when every stall was an incident.
    older = {**shown, "thresholds": {k: v for k, v in shown["thresholds"].items() if k != "below_precision"}}
    folder = stored_report(tmp_path / "older", older)
    assert ev.applied_thresholds(older)["below_precision"] == "incident"
    assert ev.thresholds_assumed(older) == ["below_precision"]
    assert ev.read_server_report(folder, below_precision="incident")["state"] == "current"
    assert ev.read_server_report(folder, below_precision="shown")["state"] == "other_thresholds"


def test_a_watchers_trigger_fires_on_a_16bit_stall_only_when_asked_for_incidents(tmp_path):
    """On a local file the watcher judges with the value it is given: by default the stall is shown and nothing fires;
    with "incident" it is an incident and the trigger fires. (Over a store's report: the real-server test below.)"""
    records = records_of("all_bf16_below_precision_healthy")
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    for option, fires in (({}, False), ({"below_precision": "incident"}, True)):
        out = tmp_path / f"{bool(option)}.evidence.json"
        trigger = Trigger("true", state_path=tmp_path / f"{out.name}.fired.json")
        ev.watch(path, out, interval=0.0, polls=1, trigger=trigger, **option)
        trigger.close(wait=5)
        assert any(d["kind"] == "stalled_weights" for d in trigger.deliveries) is fires, option
        written = json.loads(out.read_text())
        assert (stalled(written) is not None) is fires
        assert ("below_precision" in written["kind_checks"]["stalled_weights"]) is not fires


def _every_step(dtypes: dict, last: int = 40, run: str = "stallonset") -> list[dict]:
    """Two parameters with `dtypes` on every row and a weight check on every step: `a` is unchanged from step 10 on,
    so its stall's onset is step 12 (checks 10, 11 and 12)."""
    out = []
    for step in range(last):
        record = {"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": step, "ts": float(step),
                  "grad_norms": {"a": 1.0, "b": 1.0}, "grad_norm": 2.0 ** 0.5, "weight_dtypes": dict(dtypes)}
        if step:
            record["weights_unchanged"] = ["a"] if step >= 10 else []
        out.append(record)
    return out


def _unread_at(records: list[dict], steps: set) -> list[dict]:
    from tensorquill import flight

    out = []
    for record in records:
        row = flight.record_to_row(dict(record))
        if record["step"] in steps:
            row["extra_json"] = "{bad json"
        out.append(flight.row_to_record(row))
    return out


@pytest.mark.parametrize("dtypes", [{"float32": 2}, {"bfloat16": 2}], ids=["float32", "bfloat16"])
def test_a_stall_whose_onset_row_cannot_say_its_dtype_is_classed_at_the_next_check_that_can(dtypes):
    """Only the onset row (step 12) is stored with its `extra_json` unreadable, and 27 readable rows follow. Fed the
    records so far, a judge at every split gives `build_evidence` on them: at step 12 the stall is not yet classed and
    is the incident, dated at its onset, its dtype not read (the kind unavailable for the row not read); from step 13,
    which can say, a float32 stall stays the incident as before the option, now classed, and a BF16 one leaves it and
    is shown from its onset."""
    records = _unread_at(_every_step(dtypes), {12})
    for upto in (12, 13, 14, 40):
        evidence = tensorquill.build_evidence(records[:upto])
        for size in (1, 5):
            judge = ev.RankJudge()
            for at in range(0, upto, size):
                assert judge.feed([dict(r) for r in records[at:min(at + size, upto)]]) == "ok"
            assert shape(stalled(judge.evidence())) == shape(stalled(evidence)), (upto, size)
            assert judge.evidence()["kind_checks"] == evidence["kind_checks"], (upto, size)
        check = evidence["kind_checks"]["stalled_weights"]
        if upto <= 13:
            assert "below_precision" not in check
            assert check["value"] == ("unavailable" if upto == 13 else "checked")
            if upto == 12:
                assert stalled(evidence) is None
            else:
                assert (stalled(evidence)["step"], stalled(evidence)["dtype_not_read"]) == (12, ["a"])
                assert "classed_at" not in stalled(evidence) and evidence["run_state"]["state"] == "unhealthy"
        elif "float32" in dtypes:
            assert shape(stalled(evidence))["step"] == 12 and evidence["run_state"]["state"] == "unhealthy"
            assert "dtype_not_read" not in stalled(evidence) and stalled(evidence)["classed_at"] == {"a": 13}
            # Taken in late, the stall reads as it would had it been classed at its onset: the same steps counted,
            # onsets and first check as the reading of every stall, but for the row that classed it.
            every = stalled(tensorquill.build_evidence(records[:upto], below_precision="incident"))
            late = {k: v for k, v in stalled(evidence).items() if k != "classed_at"}
            late["onsets"] = [{k: v for k, v in onset.items() if k != "classed_at"} for onset in late["onsets"]]
            assert {k: v for k, v in late.items() if k not in ("optimizer", "weight_dtypes")} == {
                k: v for k, v in every.items() if k not in ("optimizer", "weight_dtypes")}
        else:
            assert stalled(evidence) is None and check["below_precision"]["step"] == 12
            assert check["below_precision"]["weight_dtypes"] == dtypes  # from the row that said


def seed_lists():
    """`fixtures/stalled_precision/make_seed_differential.py`, the generator of the lists the earlier rule was run on."""
    import importlib.util

    path = FIXTURES / "make_seed_differential.py"
    spec = importlib.util.spec_from_file_location("make_seed_differential", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_at_every_prefix_what_the_earlier_rule_raised_is_raised_or_shown_as_16bit_and_held():
    """900 generated lists (float32, BF16 or mixed weights; ownership held, partly unheld, not established or not
    recorded; rows unreadable at random, from none to all; a resume in some), against what the stall rule raised before
    the 16-bit rule (`seed_differential.json`, written by that rule's code). At every prefix: each parameter it raised
    is in the incident at the same onset, or under `below_precision`, and then only when the list holds it as 16-bit
    and held by an optimizer that stepped or of ownership not recorded; nothing else is in either, and no parameter is
    in both. With `below_precision="incident"` the incident names exactly what it raised. Nothing waits: a stall whose
    onset row cannot say is in the incident from the onset. And at every prefix where none is unclassed (no
    `dtype_not_read`), the incident and the `below_precision` entry are what the same records with every row readable
    give, but for `classed_at`: a stall classed late reads as it would had its onset row said. And at every prefix
    where each 16-bit and held parameter stalled so far is under `below_precision`, the incident is what the same
    stored rows give with those parameters never found unchanged, but for `classed_at` and `below_precision_count`:
    a 16-bit stall that leaves the incident leaves the rest of it as it would be had it never been in it (its step,
    so its identity and the trigger's key, among them)."""
    generator = seed_lists()
    frozen = json.loads((FIXTURES / "seed_differential.json").read_text(encoding="utf-8"))["lists"]
    made_lists = generator.make_lists()
    assert len(made_lists) == len(frozen) == 900
    moved = raised_unread = prefixes = compared = apart_compared = left_after_a_move = 0
    for index, (made, seed) in enumerate(zip(made_lists, frozen)):
        assert generator.digest(made) == seed["digest"], index
        sixteen_held = set(made["sixteen_held"])
        rule, readable, without = ev._StalledWeights(), ev._StalledWeights(), ev._StalledWeights()
        was_raised: set[str] = set()
        never = generator.as_stored({**made, "records": [_never_unchanged(r, sixteen_held) for r in made["records"]]})
        for end, (record, whole, apart) in enumerate(zip(generator.as_stored(made), made["records"], never), 1):
            rule.feed([record])
            readable.feed([dict(whole)])
            without.feed([apart])
            before = {(onset, name) for at, onset, name in seed["raised"] if at <= end}
            found = rule.result("shown") or {}
            raised = {(onset["step"], name) for onset in found.get("onsets", ()) for name in onset["parameters"]}
            shown = set((rule.below_precision("shown") or {}).get("parameters", ()))
            names = {name for _, name in raised}
            assert raised <= before, (index, end)
            assert names | shown == {name for _, name in before} and not names & shown, (index, end)
            assert shown <= sixteen_held, (index, end)
            every = rule.result("incident") or {}
            assert {(onset["step"], name) for onset in every.get("onsets", ()) for name in onset["parameters"]} == before
            moved += len(shown & was_raised)
            was_raised |= names
            raised_unread += len(found.get("dtype_not_read", ()))
            prefixes += 1
            if not found.get("dtype_not_read"):
                assert _without_classed_at(rule.result("shown")) == readable.result("shown"), (index, end)
                assert _without_classed_at(rule.below_precision("shown")) == readable.below_precision("shown"), (index, end)
                compared += 1
            if {name for _, name in before} & sixteen_held <= shown:
                rest = _without_classed_at(rule.result("shown"))
                if rest is not None:
                    rest.pop("below_precision_count", None)
                assert rest == _without_classed_at(without.result("shown")), (index, end)
                apart_compared += 1
                left_after_a_move += bool(shown & was_raised and names)
    # The lists reach the late class: stalls raised at an unread onset, and some of them moved to below_precision.
    assert moved >= 50 and raised_unread >= 500 and prefixes > 20_000 and compared > 10_000, (
        moved, raised_unread, prefixes, compared)
    # ... and a 16-bit stall moved out of an incident that holds other parameters still, on many prefixes.
    assert apart_compared > 10_000 and left_after_a_move > 200, (apart_compared, left_after_a_move)


def _never_unchanged(record: dict, names: set) -> dict:
    """`record` with `names` left out of its unchanged lists (their gradients kept), as if they never stalled."""
    out = dict(record)
    for key in ("weights_unchanged", "weights_unchanged_16bit"):
        if isinstance(out.get(key), list):
            out[key] = [name for name in out[key] if name not in names]
    return out


def _without_classed_at(found: dict | None) -> dict | None:
    if found is None:
        return None
    out = {key: value for key, value in found.items() if key != "classed_at"}
    if "onsets" in out:
        out["onsets"] = [{key: value for key, value in onset.items() if key != "classed_at"} for onset in out["onsets"]]
    return out


def _mixed(b_from: int, unread: set, last: int = 20, run: str = "mixedonset") -> list[dict]:
    """`a` (BF16, held: ownership not recorded) unchanged from step 10, its onset 12; `b` (float32) unchanged from
    `b_from`; mixed dtypes on every row, the rows of `unread` stored with `extra_json` unreadable."""
    out = []
    for step in range(last):
        record = {"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": step, "ts": float(step),
                  "grad_norms": {"a": 1.0, "b": 1.0}, "grad_norm": 2.0 ** 0.5,
                  "weight_dtypes": {"bfloat16": 1, "float32": 1}}
        if step:
            unchanged = (["a"] if step >= 10 else []) + (["b"] if step >= b_from else [])
            record["weights_unchanged"] = unchanged
            record["weights_unchanged_16bit"] = [name for name in unchanged if name == "a"]
        out.append(record)
    return _unread_at(out, unread)


def _fired_steps(tmp_path: Path, records: list[dict], ends: tuple, all_ranks: bool) -> list:
    """The steps the trigger fired `stalled_weights` at, a watcher (one rank, or `--rank all`) looking once at each
    report the judge makes on the records up to each of `ends` (one part each), one trigger throughout."""
    run = records[0]["run_id"]
    folder = tmp_path / "store" / "runs" / run
    trigger = Trigger("true", state_path=tmp_path / f"{run}{all_ranks}.fired.json")
    out = tmp_path / f"{run}{all_ranks}.evidence.json"
    for end in ends:
        shutil.rmtree(folder, ignore_errors=True)
        report = jd.report_from_evidence(tensorquill.build_evidence(records[:end]), attempt=1,
                                         last_step=records[end - 1]["step"], steps=end)
        stored_report(tmp_path, report)
        (folder / "watchdog.json").write_text(json.dumps({
            "schema_version": 1, "summary": "running", "world_size": 1,
            "ranks": [{"rank": 0, "state": "active", "last_step": records[end - 1]["step"]}]}), encoding="utf-8")
        if all_ranks:
            ev.watch_all_ranks(folder, out, interval=0.0, polls=1, trigger=trigger)
        else:
            ev.watch(folder / "rank=0", out, interval=0.0, polls=1, trigger=trigger)
    trigger.close(wait=5)
    return [d["step"] for d in trigger.deliveries if d["kind"] == "stalled_weights"]


@pytest.mark.parametrize("all_ranks", [False, True], ids=["one rank", "all ranks"])
def test_a_float32_stall_beside_a_16bit_one_whose_shared_onset_row_was_not_read_fires_once(tmp_path, all_ranks):
    """BF16 `a` and float32 `b` stall together from step 10 (onset 12), and the onset row is unreadable: the incident
    at 12 names both, their dtypes not read; at 13, which can say, `a` moves under `below_precision` and `b` stays,
    at the same step, 12, as with every row readable. The trigger, which fires on a new rank, kind and step, fires
    once, as it does on the readable rows."""
    records = _mixed(10, {12})
    assert _fired_steps(tmp_path, records, (13, 14, 20), all_ranks) == [12]
    readable = _mixed(10, set(), run="mixedonsetread")
    assert _fired_steps(tmp_path, readable, (13, 14, 20), all_ranks) == [12]
    last = tensorquill.build_evidence(records)
    assert [(i["step"], i["parameters"]) for i in last["incidents"] if i["kind"] == "stalled_weights"] == [(12, ["b"])]
    assert last["kind_checks"]["stalled_weights"]["below_precision"]["parameters"] == ["a"]


@pytest.mark.parametrize("all_ranks", [False, True], ids=["one rank", "all ranks"])
def test_a_16bit_stall_raised_at_its_unread_onset_before_a_float32_one_begins_fires_for_each(tmp_path, all_ranks):
    """BF16 `a`'s onset row (12) is unreadable and float32 `b` stalls one check later (onset 13): at 12 the incident
    is `a`'s alone, its dtype not read, and the trigger fires on it (the cost the README states); at 13 `a` moves
    under `below_precision` and `b`'s own incident, at 13 as with every row readable, fires. With every row
    readable it fires once, at 13."""
    records = _mixed(11, {12}, run="staggered")
    assert _fired_steps(tmp_path, records, (13, 14, 20), all_ranks) == [12, 13]
    readable = _mixed(11, set(), run="staggeredread")
    assert _fired_steps(tmp_path, readable, (13, 14, 20), all_ranks) == [13]


def test_through_a_real_server_and_judge_a_float32_stall_whose_onset_row_could_not_be_read_is_raised(tmp_path):
    """Rows sent over DoPut, the onset row's `extra_json` stored as text that does not parse: the judge beside the
    server reads the parts, classes the stall at the next readable check (float32) and reports the incident at its
    onset, step 12, as a judge before the 16-bit rule did."""
    pytest.importorskip("pyarrow.flight")
    from _judge_harness import start_server
    from test_cross_rank_columns_not_read import _put
    from test_flight_e2e import BINARY
    from test_streamed_record_sets import FAST

    from tensorquill import flight

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    server = start_server(tmp_path / "store", *FAST)
    try:
        rows = []
        for record in _every_step({"float32": 2}, run="stallonsetserver"):
            row = flight.record_to_row(record)
            if record["step"] == 12:
                row["extra_json"] = "{bad json"
            rows.append(row)
        _put(server.endpoint, "stallonsetserver", 0, rows)
        report_file = tmp_path / "store" / "runs" / "stallonsetserver" / "rank=0" / "incidents.json"
        deadline = time.monotonic() + 30
        while True:
            try:
                report = json.loads(report_file.read_text(encoding="utf-8"))
                if report["last_step"] == 39:
                    break
            except (FileNotFoundError, ValueError):
                pass
            assert time.monotonic() < deadline, "no report on the rows the server stored"
            time.sleep(0.05)
    finally:
        assert server.terminate() == 0
    [found] = [i for i in report["incidents"] if i["kind"] == "stalled_weights"]
    assert (found["step"], found["parameters"]) == (12, ["a"]) and "dtype_not_read" not in found
    assert report["kind_checks"]["stalled_weights"]["value"] == "unavailable"


def _unreadable_step(monkeypatch, step: int) -> None:
    """The sender stores the row of `step` with its `extra_json` as text that does not parse, as a sender other than
    this SDK's can."""
    from tensorquill import flight, flight_rows

    made = flight._row

    def row(record, *args, **kwargs):
        found = made(record, *args, **kwargs)
        if record.get("step") == step and isinstance(found, dict):
            found["extra_json"] = "{bad json"
        return found

    monkeypatch.setattr(flight_rows, "_row", row)


def _until(what: str, check, seconds: float = 30.0):
    deadline = time.monotonic() + seconds
    while True:
        found = check()
        if found:
            return found
        assert time.monotonic() < deadline, what
        time.sleep(0.1)


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _send(path: Path, endpoint: str, run: str, sender: str) -> bool:
    """Send the file and end the rank: `old`, a sender that declares no `end_version` (the server ends the rank when its
    stream ends), or `end`, one that does and sends `rank_end` on an empty last batch."""
    from tensorquill.flight import FlightSender, send_file

    if sender == "old":
        return send_file(path, endpoint, run, timeout=30.0)
    return FlightSender(path, endpoint, run, 0, sends_end=True).close(30.0)


def test_through_a_real_server_and_judge_a_bf16_stall_is_raised_at_its_unread_onset_and_shown_after_the_next_part(
        tmp_path, monkeypatch):
    """Steps 0 to 12 with BF16 weights, the onset row (12) stored unreadable: the judge's report on that part raises
    the stall at 12, its dtype not read. The next part (step 13, which can say) moves it: no incident, shown from its
    onset with the row that classed it, in the report and in the all-ranks view's line."""
    pytest.importorskip("pyarrow.flight")
    from _judge_harness import start_server
    from test_flight_e2e import BINARY
    from test_streamed_record_sets import FAST

    from tensorquill.flight import FlightSender

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    run = "stallonsetnext"
    _unreadable_step(monkeypatch, 12)
    path = tmp_path / f"{run}.rank0.jsonl"
    records = _every_step({"bfloat16": 2}, last=14, run=run)
    path.write_text("".join(json.dumps(r) + "\n" for r in records[:13]))
    store = tmp_path / "store"
    folder = store / "runs" / run / "rank=0"
    server = start_server(store, *FAST)
    sender = FlightSender(path, server.endpoint, run, 0, batch_seconds=0.05, poll_seconds=0.02)
    try:
        at_onset = _until("a report on the onset part", lambda: (
            (found := _read(folder / "incidents.json")).get("last_step") == 12 and found))
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(records[13]) + "\n")
        after = _until("a report on the next part", lambda: (
            (found := _read(folder / "incidents.json")).get("last_step") == 13 and found))
        view = ev.all_ranks_evidence(folder.parent)
    finally:
        sender.close(5.0)
        assert server.terminate() == 0
    [raised] = [i for i in at_onset["incidents"] if i["kind"] == "stalled_weights"]
    assert (raised["step"], raised["parameters"], raised["dtype_not_read"]) == (12, ["a"], ["a"])
    assert "below_precision" not in at_onset["kind_checks"]["stalled_weights"]
    assert not [i for i in after["incidents"] if i["kind"] == "stalled_weights"]
    shown = after["kind_checks"]["stalled_weights"]["below_precision"]
    assert (shown["step"], shown["parameters"], shown["classed_at"]) == (12, ["a"], {"a": 13})
    (line,) = [line for line in tensorquill.incident_summary(view).splitlines() if line.startswith(LINE)]
    assert "classed at a later check, their onset row not read (a at step 13)" in line, line


@pytest.mark.parametrize("given", [{"below_precision": "incident"}, None])
def test_a_judge_judges_again_a_report_made_with_the_other_value(tmp_path, given):
    """A judge that starts finds a stored report made with another `below_precision` (or none, from before the
    option, read as "incident"), all else equal: it judges the rank again, and its report lists its own value."""
    pytest.importorskip("pyarrow.flight")
    from _judge_harness import start_server
    from test_flight_e2e import BINARY
    from test_streamed_record_sets import FAST, Stream

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    stream = Stream(tmp_path, *FAST, "--thresholds", json.dumps({"below_precision": "incident"}), run="stallagain")
    try:
        first = stream.send([{**r, "run_id": "stallagain"} for r in records_of("all_bf16_below_precision_healthy")])
    finally:
        assert stream.server.terminate() == 0
    assert first["thresholds"]["below_precision"] == "incident" and [i["kind"] for i in first["incidents"]] == [
        "stalled_weights"]
    if given is None:  # the report a judge before the option wrote: no below_precision listed
        document = json.loads(stream.incidents_file.read_text(encoding="utf-8"))
        del document["thresholds"]["below_precision"]
        stream.incidents_file.write_text(json.dumps(document), encoding="utf-8")
    server = start_server(stream.store, *FAST)  # the defaults: "shown"
    try:
        deadline = time.monotonic() + 30
        while True:
            report = json.loads(stream.incidents_file.read_text(encoding="utf-8"))
            if report["thresholds"].get("below_precision") == "shown":
                break
            assert time.monotonic() < deadline, "the rank was not judged again"
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    assert report["incidents"] == [] and report["kind_checks"]["stalled_weights"]["below_precision"]["count"] == 1


# --- the capture -----------------------------------------------------------------------------


class Mixed(nn.Module):
    """A BF16 scale near 1.0, which an update of 1e-6 cannot move, beside a float32 layer that moves."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
        self.lin = nn.Linear(8, 1)

    def forward(self, x):
        return self.lin((x * self.norm).float()).pow(2).mean()


def train(tmp_path: Path, model: nn.Module, optimizer, steps: int = 8, **options) -> list[dict]:
    path = tmp_path / "r.jsonl"
    session = tensorquill.init(model, run_id="mixed", capture="full", weights=1, every=4,
                               sink=tensorquill.JsonlSink(path), **options)
    torch.manual_seed(0)
    for _ in range(steps):
        optimizer.zero_grad()
        model(torch.randn(4, 8)).backward()
        optimizer.step()
    session.close()
    return tensorquill.load_records(path)


def test_a_mixed_model_writes_the_names_of_its_16bit_stalled_weights(tmp_path):
    """The names come from each parameter's own dtype at the weight check, on the host; the record writes them
    only beside a mixed `weight_dtypes`, and the stall is shown, not raised."""
    torch.manual_seed(0)
    model = Mixed()
    records = train(tmp_path, model, torch.optim.SGD(model.parameters(), lr=1e-6))
    checks = [r for r in records if "weights_unchanged" in r]
    assert checks and all(r["weight_dtypes"] == {"bfloat16": 1, "float32": 2} for r in checks)
    assert all(r["weights_unchanged"] == ["norm"] and r["weights_unchanged_16bit"] == ["norm"] for r in checks)
    assert "weights_unchanged_16bit" not in records[0]  # the first check compares nothing
    evidence = tensorquill.build_evidence(records)
    assert stalled(evidence) is None and evidence["run_state"]["state"] == "healthy"
    assert evidence["kind_checks"]["stalled_weights"]["below_precision"]["parameters"] == ["norm"]


class TwoLayers(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first, self.second = nn.Linear(8, 8), nn.Linear(8, 1)

    def forward(self, x):
        return self.second(self.first(x)).pow(2).mean()


def test_one_dtype_writes_no_names_and_a_float32_stall_is_an_incident(tmp_path):
    """A float32 parameter left out of the optimizer stalls: the incident as before, and the trigger fires."""
    torch.manual_seed(0)
    model = TwoLayers()
    optimizer = torch.optim.SGD(model.second.parameters(), lr=0.1)  # `first` is left out
    records = train(tmp_path, model, optimizer)
    assert not any("weights_unchanged_16bit" in r for r in records)
    evidence = tensorquill.build_evidence(records)
    incident = stalled(evidence)
    assert incident is not None and set(incident["parameters"]) == {"first.weight", "first.bias"}
    assert "below_precision" not in evidence["kind_checks"]["stalled_weights"]
    assert any(Trigger("true")._fires(i) for i in evidence["incidents"])


def test_under_W_error_the_capture_runs_to_the_end_and_writes_the_names(tmp_path):
    """Capture never raises into training, also under `python -W error`: a warning given while the names are read
    would have raised here. (That the read adds no device sync: `test_replica_settings.py`.)"""
    script = tmp_path / "train.py"
    script.write_text(
        "import sys, warnings, torch\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from test_stalled_precision import Mixed, train\n"
        "from pathlib import Path\n"
        "model = Mixed()\n"
        "records = train(Path(sys.argv[1]), model, torch.optim.SGD(model.parameters(), lr=1e-6))\n"
        "assert records[-1]['weights_unchanged_16bit'] == ['norm'], records[-1]\n"
        "print('ok')\n")
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into an error before the capture runs: that one warning is let through, as the other such tests do.
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", str(script),
                           str(tmp_path)], capture_output=True, text=True, timeout=300,
                          env={**_env(), "PYTHONPATH": str(SRC)})
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr[-2000:]


# --- the readers -----------------------------------------------------------------------------


def _env() -> dict:
    import os

    return {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}


def command(*args, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "tensorquill", *map(str, args)], cwd=cwd, capture_output=True,
                          text=True, timeout=300, env={**_env(), "PYTHONPATH": str(SRC)})


def local_file(tmp_path: Path, name: str = "run_state_and_trigger_quiet", run: str = "stall16") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{run}.rank0.jsonl"
    path.write_text("".join(json.dumps({**r, "run_id": run}) + "\n" for r in records_of(name)))
    return path


def test_the_one_rank_command_line_shows_them_in_its_text_and_its_evidence_file(tmp_path):
    path = local_file(tmp_path)
    done = command(path, "-o", tmp_path / "e.json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert any(line.startswith(LINE) for line in done.stdout.splitlines()), done.stdout
    assert "Run state: healthy" in done.stdout or "healthy" in done.stdout
    written = json.loads((tmp_path / "e.json").read_text())
    assert written["kind_checks"]["stalled_weights"]["below_precision"]["count"] == 2 and stalled(written) is None
    asked = command(path, "-o", tmp_path / "i.json", "--below-precision", "incident", cwd=tmp_path)
    assert asked.returncode == 0 and not any(line.startswith(LINE) for line in asked.stdout.splitlines())
    written = json.loads((tmp_path / "i.json").read_text())
    assert stalled(written)["parameters"] == ["w"] and "below_precision" not in written["kind_checks"]["stalled_weights"]


def judged_store(tmp_path: Path, ranks: dict[int, str], run: str = "stall16run") -> Path:
    """A run folder of a store, each rank's report made by the judge's own function from that case's records."""
    for rank, name in ranks.items():
        records = [{**r, "run_id": run, "rank": rank} for r in records_of(name)]
        evidence = tensorquill.build_evidence(records)
        report = jd.report_from_evidence(evidence, attempt=1, last_step=records[-1]["step"], steps=len(records))
        stored_report(tmp_path, report)
    folder = tmp_path / "store" / "runs" / run
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "summary": "finished", "world_size": len(ranks),
        "ranks": [{"rank": rank, "state": "finished", "last_step": 59} for rank in ranks]}), encoding="utf-8")
    return folder


def test_the_all_ranks_view_joins_the_ranks_and_says_which(tmp_path):
    folder = judged_store(tmp_path, {0: "run_state_and_trigger_quiet", 1: "all_bf16_below_precision_healthy"})
    view = ev.all_ranks_evidence(folder)
    check = view["kind_checks"]["stalled_weights"]
    assert check["below_precision"] == {
        "ranks": [0, 1], "step": 39, "parameters": ["n", "w"], "count": 2, "reason": ev.BELOW_PRECISION_REASON,
        # rank 0's capture recorded who holds its weights, rank 1's did not
        "optimizer": {"state": "unknown", "ranks": [1], "reason": "not recorded by this capture"}}
    assert set(check["below_precision_by_rank"]) == {"0", "1"}
    assert check["below_precision_by_rank"]["1"]["parameters"] == ["n"]
    assert view["run_state"]["state"] == "healthy" and view["incident_groups"] == []
    (line,) = [line for line in tensorquill.incident_summary(view).splitlines() if line.startswith(LINE)]
    assert line.startswith(f"{LINE} on ranks 0-1, shown and not an incident: 2 parameters on a rank at most")
    assert "; whether an optimizer that stepped holds them is not known on rank 1 (not recorded by this capture)." in line, line
    done = command(folder, "--rank", "all", "-o", tmp_path / "all.json", cwd=tmp_path)
    assert done.returncode == 0 and any(line.startswith(LINE) and "whether an optimizer that stepped holds them is not known on rank 1 (not recorded by this capture)" in line
                                        for line in done.stdout.splitlines()), done.stdout
    held = ev.all_ranks_evidence(judged_store(tmp_path / "held", {0: "run_state_and_trigger_quiet"}))
    (line,) = [line for line in tensorquill.incident_summary(held).splitlines() if line.startswith(LINE)]
    assert "; an optimizer that stepped holds them." in line, line
    assert json.loads((tmp_path / "all.json").read_text())["kind_checks"]["stalled_weights"]["below_precision"]["ranks"] == [0, 1]


def test_runs_lists_them_in_its_text_and_its_json(tmp_path):
    path = local_file(tmp_path / "local", run="stall16local")
    assert command(path, cwd=tmp_path).returncode == 0  # `runs` reads the evidence file written beside the records
    for source in (tmp_path / "local", judged_store(tmp_path, {0: "all_bf16_below_precision_healthy"}).parents[1]):
        done = command("runs", source, cwd=tmp_path)
        assert done.returncode == 0, done.stderr
        assert "stalled_weights shows" in done.stdout and "held as 16-bit floats" in done.stdout, done.stdout
        assert ("an optimizer that stepped holds them" if source.name == "local" else
                "whether an optimizer that stepped holds them is not known") in done.stdout, done.stdout
        listed = command("runs", source, "--json", cwd=tmp_path)
        rows = json.loads(listed.stdout)
        rows = rows["runs"] if isinstance(rows, dict) else rows
        (row,) = rows
        assert row["below_precision"]["count"] >= 1 and row["run_state"] == "healthy", row


def test_compare_shows_the_run_that_has_them(tmp_path):
    bf16 = local_file(tmp_path / "a", "all_bf16_below_precision_healthy", run="bf16")
    fp32 = local_file(tmp_path / "b", "all_fp32_incident", run="fp32")
    done = command("compare", bf16, fp32, "-o", tmp_path / "c.json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    result = json.loads((tmp_path / "c.json").read_text())
    shown = result["checked"]["below_precision"]
    assert list(shown) == [next(iter(result["checked"]["ranks_read"]))] and shown[next(iter(shown))]["count"] == 1
    assert "held as 16-bit floats" in done.stdout, done.stdout
    assert "whether an optimizer that stepped holds them is not known (not recorded by this capture)" in done.stdout


def test_the_compact_file_keeps_them(tmp_path):
    path = local_file(tmp_path)
    done = command(path, "--compact", "-o", tmp_path / "c.json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    compact = json.loads((tmp_path / "c.json").read_text())
    assert compact["kind_checks"]["stalled_weights"]["below_precision"]["count"] == 2


def test_through_a_real_server_the_names_reach_the_store_the_judge_and_every_rank_view(tmp_path):
    """The whole chain: records sent over Arrow Flight, stored as parts (`weights_unchanged_16bit` in `extra_json`),
    judged by the judge beside the server, its report taken by the intake, and read back by the all-ranks view."""
    pytest.importorskip("pyarrow.flight")
    from test_flight_e2e import BINARY
    from test_streamed_record_sets import FAST, Stream

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    stream = Stream(tmp_path, *FAST, run="stallchain")
    records = [{**r, "run_id": "stallchain"} for r in records_of("bf16_then_fp32_later_onset")]
    quiet = Stream(tmp_path, *FAST, run="stallquiet", server=stream.server)
    try:
        report = stream.send(records)
        quiet.send([{**r, "run_id": "stallquiet"} for r in records_of("all_bf16_below_precision_healthy")])
    finally:
        assert stream.server.terminate() == 0
    stored = tensorquill.load_records(stream.incidents_file.parent)
    assert [r.get("weights_unchanged_16bit") for r in stored] == [r.get("weights_unchanged_16bit") for r in records]
    assert report["thresholds"]["below_precision"] == "shown"
    assert report["kind_checks"]["stalled_weights"]["below_precision"]["parameters"] == ["n"]
    assert [(i["kind"], i["step"], i["parameters"]) for i in report["incidents"] if i["kind"] == "stalled_weights"] == [
        ("stalled_weights", 59, ["w"])]
    view = ev.all_ranks_evidence(stream.store / "runs" / "stallchain")
    assert view["kind_checks"]["stalled_weights"]["below_precision"]["ranks"] == [0]
    assert any(line.startswith(LINE) for line in tensorquill.incident_summary(view).splitlines())

    # A watcher on the all-BF16 rank: taking the judge's report, nothing fires; asking for "incident", the report
    # (made with "shown") is other_thresholds, the rank's parts are judged here with "incident", and the stall fires.
    folder = quiet.incidents_file.parent
    for option, fires in (({}, False), ({"below_precision": "incident"}, True)):
        out = tmp_path / f"watch-{bool(option)}.json"
        trigger = Trigger("true", state_path=tmp_path / f"watch-{bool(option)}.fired.json")
        ev.watch(folder, out, interval=0.0, polls=1, trigger=trigger, **option)
        trigger.close(wait=10)
        written = json.loads(out.read_text())
        assert written["detection"]["state"] == ("other_thresholds" if option else "current")
        assert written["detection"]["source"] == ("python" if option else "server")
        assert any(d["kind"] == "stalled_weights" for d in trigger.deliveries) is fires
    # The all-ranks view judges nothing itself: asked for "incident" over a report made with "shown", the rank is
    # unknown, and the view says why (it does not read the rank as clean).
    asked = ev.all_ranks_evidence(quiet.store / "runs" / "stallquiet", below_precision="incident")
    assert asked["unknown_ranks"] == [0] and asked["ranks_by_state"] == {"other_thresholds": [0]}
    assert "other_thresholds" in tensorquill.incident_summary(asked)


def test_the_mcp_server_shows_them_in_its_summary(tmp_path):
    """The MCP answers carry the summary, which has the line. (The `kind_checks` keys the tools pass on are listed
    in the page for agents, which this change does not edit: `below_precision` is not among them yet.)"""
    from tensorquill import mcp_server

    path = local_file(tmp_path)
    answer = mcp_server.list_incidents(mcp_server.Source(path), {})
    assert any(line.startswith(LINE) and "an optimizer that stepped holds them" in line
               for line in answer["summary"].splitlines())
    assert not [i for i in answer.get("incidents") or () if i.get("kind") == "stalled_weights"]
    folder = judged_store(tmp_path, {0: "run_state_and_trigger_quiet", 1: "all_bf16_below_precision_healthy"})
    status = mcp_server.get_all_ranks_status(mcp_server.Source(folder), {})
    (line,) = [line for line in status["summary"].splitlines() if line.startswith(LINE)]
    assert line.startswith(f"{LINE} on ranks 0-1, shown and not an incident") and "whether an optimizer that stepped holds them is not known on rank 1 (not recorded by this capture)" in line
