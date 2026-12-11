"""A checkpoint loaded inside one training attempt (a rollback in the same process) is judged by `resume_incomplete`'s rule.

Lane H1 of the 0.1.0 fixes (Dec 5, 2026), on the owner's reproduction: a load at step 20 of a 30-step attempt that
left out `2.weight` was recorded (`checkpoint.load.tensors.missing`), yet no incident was raised, the kind read
`checked` and the evidence had no `checkpoint_tensors`. Only a load on the first row of a later attempt was judged.

Now a load recorded on any later row of an attempt is judged by the same rule as one at the start of a later attempt:
the same kind, findings, thresholds and sentence, at the step of the record that carries the load. Three parts of the
rule compare the checkpoint with the run's position, which at an attempt's start is the attempt's first step (the
`start_step` a resumed job passes) and inside an attempt is not recorded (the step counts on): the scheduler's
`last_epoch` (`position`), the optimizer's step counter (`step_reset`) and the loss scale (`initial_scale`). Inside
an attempt each is not judged where its outcome rests on that position (the scheduler whenever its `last_epoch` is
recorded, the step counter at 1 or less, the scale back at the run's first), and the kind then reads `unavailable`
with an entry of `not_checked` that names the load's step. A complete load with none of those inputs reads `checked` and raises
nothing. The data comparison (`resume_data_mismatch`) is not changed: it is judged at an attempt's start only.

Held here: the owner's case through `build_evidence`, `RankJudge.feed` cut before, at and after the load (the
prefix rule) and the judge's report read back; a complete load; two loads in one attempt; a load inside an attempt
beside a resume at the next one's start; the tensor states that read `unavailable` at an attempt's start; the three
parts above; and every reader (the command line's text, `--watch`, the MCP answers, `compare` and the report's
sentence and `proven`).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill import judge as jd
from tensorquill import kind_support
from tensorquill.sink import MemorySink

from _reader_helpers import call
from test_judge_report import _read_back
from test_lane_ad11_costs import _text
from test_rank_judge import _hold_the_prefix_rule

KIND = "resume_incomplete"


# --- the owner's run, through a real session --------------------------------------------------


def owner_records(left_out: str | None = "2.weight", *, complete: bool = False) -> list[dict[str, Any]]:
    """nn.Sequential(Linear, ReLU, Linear) trained 30 steps in one attempt, with a load at step 20 that leaves
    `left_out` out of the model's state (`strict=False`). `complete`: the load holds the model, an SGD optimizer
    with momentum (so its state is not empty), the RNG state and a sampler's position, and leaves nothing out; that
    run trains on a mean-square loss at a learning rate of 0.01, so no other kind fires (the owner's summed loss at
    0.1 with momentum raised a gradient and an activation spike, with or without the load)."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="c", sink=sink, capture="full", heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01 if complete else 0.1, momentum=0.9 if complete else 0.0)
    for step in range(30):
        if step == 20:
            state = {k: v.clone() for k, v in model.state_dict().items() if k != left_out}
            checkpoint: dict[str, Any] = {"model": state}
            if complete:
                checkpoint.update(optimizer=copy.deepcopy(optimizer.state_dict()), rng=torch.get_rng_state(),
                                  sampler={"epoch": 1})
            session.checkpoint(checkpoint, event="load", model_state=state)
            model.load_state_dict(state, strict=left_out is None)
            if complete:
                optimizer.load_state_dict(checkpoint["optimizer"])
        out = model(torch.randn(3, 4))
        loss = out.pow(2).mean() if complete else out.sum()  # a loss that settles, for the healthy twin
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    session.close()
    return sink.records


def _incident(evidence: dict[str, Any]) -> dict[str, Any] | None:
    found = [i for i in evidence["incidents"] if i["kind"] == KIND]
    assert len(found) <= 1
    return found[0] if found else None


def test_the_owners_load_inside_one_attempt_raises_resume_incomplete_at_its_step():
    records = owner_records()
    [attempt] = {r["attempt"] for r in records}
    [load] = [r for r in records if "load" in (r.get("checkpoint") or {})]
    assert load["step"] == 20 and load["checkpoint"]["load"]["tensors"]["missing"] == {"count": 1, "names": ["2.weight"]}
    evidence = ev.build_evidence(records)
    hit = _incident(evidence)
    assert hit is not None and hit["step"] == 20 and hit["resumes"] == 1
    [change] = hit["changes"]
    assert (change["step"], change["attempt"], change["source"]) == (20, attempt, "load")
    # The checkpoint holds the model only. Inside an attempt only what the checkpoint holds is judged (round 4): the
    # tensor it leaves out is named; no component is expected beside it.
    assert [(f["component"], f["finding"]) for f in change["findings"]] == [("model", "missing_tensors")]
    assert change["findings"][-1] == {"component": "model", "finding": "missing_tensors", "count": 1,
                                      "tensors": ["2.weight"]}
    block = evidence["checkpoint_tensors"]
    assert block["resumes"] == 1
    [entry] = block["entries"]
    assert (entry["step"], entry["attempt"], entry["state"], entry["missing"]) == (
        20, attempt, "compared", {"count": 1, "names": ["2.weight"]})
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert "model 1 trainable tensor not in the checkpoint: 2.weight" in ev.incident_line(hit)
    assert ev.incident_line(hit).startswith("Checkpoint loaded at step 20 did not bring everything back")


@pytest.mark.parametrize("cut", [19, 20, 21, 25])
def test_the_owners_case_fed_in_two_pieces_cut_before_at_and_after_the_load_gives_build_evidence(cut):
    """The record of step 20 (index 20) carries the load: cut before it, after it (the load the last record fed), and
    later. After each feed the judge's evidence is `build_evidence` on everything fed so far."""
    records = owner_records()
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in records[:cut]]) == "ok"
    assert _text(judge.evidence()) == _text(ev.build_evidence([dict(r) for r in records[:cut]]))
    assert judge.feed([dict(r) for r in records[cut:]]) == "ok"
    assert _text(judge.evidence()) == _text(ev.build_evidence([dict(r) for r in records]))
    assert (_incident(judge.evidence()) is not None) is True


def test_the_owners_case_judged_in_pieces_has_the_load_exactly_when_its_record_was_fed():
    """Fed in two pieces at every cut, the judge gives `build_evidence` on what it was fed, and the load's incident is
    there exactly when the record of step 20 was fed (round 2: the every-size test this replaces passed with the
    load not judged at all, since both sides then agreed on nothing)."""
    records = owner_records()
    for cut in range(1, len(records) + 1):
        judge = ev.RankJudge()
        assert judge.feed([dict(r) for r in records[:cut]]) == "ok"
        got = judge.evidence()
        assert _text(got) == _text(ev.build_evidence([dict(r) for r in records[:cut]])), cut
        assert (_incident(got) is not None) is (cut > 20), cut
        if cut < len(records):
            assert judge.feed([dict(r) for r in records[cut:]]) == "ok"
            assert _incident(judge.evidence()) is not None, cut


def test_the_owners_case_read_back_from_the_judges_report_is_build_evidence(tmp_path):
    records = owner_records()
    got, want, report = _read_back(tmp_path, records)
    assert _incident(got) == _incident(want) and _incident(want) is not None
    assert got["checkpoint_tensors"] == want["checkpoint_tensors"]
    assert got["kind_checks"][KIND] == want["kind_checks"][KIND]
    [sent] = [i for i in report["incidents"] if i["kind"] == KIND]
    assert sent["sentence"] == ev.incident_line(_incident(want)) and sent["proven"] == kind_support.proven(KIND)


def test_a_complete_load_inside_an_attempt_raises_nothing_and_the_kind_reads_checked():
    records = owner_records(None, complete=True)
    evidence = ev.build_evidence(records)
    # The optimizer is SGD with momentum: it keeps state and no step counter, so whether it was loaded inside an attempt
    # cannot be told from the records, and that is listed (round 4); the tensors are compared all the same.
    assert evidence["incidents"] == [] and evidence["run_state"]["state"] == "degraded"
    [listed] = evidence["not_checked"]
    assert listed["check"] == "resume_state" and listed["reason"].endswith(
        "whether the optimizer was loaded (it keeps state and no step counter)")
    # The comparison was made, and the evidence says so, as for a complete load at an attempt's start.
    [entry] = evidence["checkpoint_tensors"]["entries"]
    assert entry["state"] == "compared" and entry["step"] == 20 and "missing" not in entry
    # Apart from that block the evidence is what the same run gives with no tensors compared at its load.
    bare = copy.deepcopy(records)
    for record in bare:
        if "load" in (record.get("checkpoint") or {}):
            del record["checkpoint"]["load"]["tensors"]
    without = ev.build_evidence(bare)
    assert {k: v for k, v in evidence.items() if k != "checkpoint_tensors"} == without


# --- records built by hand ------------------------------------------------------------------------

FIRST, SECOND = 1000, 2000
COMPONENTS = {
    "model": {"tensors": 2, "keys_hash": "c0ffee", "keys": ["model"]},
    "optimizer": {"entries": 2, "param_groups": 1, "keys": ["optimizer"]},
    "rng": {"keys": ["rng"]},
    "data": {"keys": ["sampler"]},
}


def compared(*missing: str) -> dict[str, Any]:
    out: dict[str, Any] = {"state": "compared", "entry": "model", "by": "loader", "model": 2, "trainable": 2,
                           "checkpoint": 2 - len(missing), "matched": 2 - len(missing)}
    if missing:
        out["missing"] = {"count": len(missing), "names": sorted(missing)}
    return out


def load(tensors: Any = None, components: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"components": dict(COMPONENTS if components is None else components)}
    if tensors is not None:
        out["tensors"] = tensors
    return out


def rows(spans: list[tuple[int, range]], loads: dict[tuple[int, int], dict[str, Any]] | None = None,
         **extra: Any) -> list[dict[str, Any]]:
    """Each `(attempt, steps)` span's rows in order, with `loads[(attempt, step)]` as that row's `checkpoint.load`."""
    out = []
    for attempt, steps in spans:
        for step in steps:
            row = {"schema_version": 1, "run_id": "h1", "rank": 0, "attempt": attempt, "step": step,
                   "ts": 1000.0 + step, "lr": [1e-3], "grad_norm": 1.0, **copy.deepcopy(extra)}
            if loads and (attempt, step) in loads:
                row["checkpoint"] = {"load": copy.deepcopy(loads[(attempt, step)])}
            out.append(row)
    return out


def missing(*names: str) -> dict[str, Any]:
    return {"component": "model", "finding": "missing_tensors", "count": len(names), "tensors": sorted(names)}


def test_two_loads_in_one_attempt_are_each_judged_one_complete_and_one_not():
    """As two resumes at attempts' starts: one incident for the kind, `resumes` counting the loads with findings and
    `changes` listing each; `checkpoint_tensors` has an entry for every load compared."""
    records = rows([(FIRST, range(30))], {(FIRST, 15): load(compared()), (FIRST, 22): load(compared("b"))})
    evidence = ev.build_evidence(records)
    hit = _incident(evidence)
    assert (hit["step"], hit["resumes"]) == (22, 1)
    assert [(c["step"], c["findings"]) for c in hit["changes"]] == [(22, [missing("b")])]
    assert [e["step"] for e in evidence["checkpoint_tensors"]["entries"]] == [15, 22]
    assert evidence["checkpoint_tensors"]["resumes"] == 2
    assert evidence["kind_checks"][KIND]["value"] == "checked"


def test_two_incomplete_loads_in_one_attempt_are_two_changes_of_one_incident():
    records = rows([(FIRST, range(30))], {(FIRST, 15): load(compared("a")), (FIRST, 22): load(compared("b"))})
    hit = _incident(ev.build_evidence(records))
    assert (hit["step"], hit["resumes"]) == (15, 2)
    assert [(c["step"], c["attempt"], c["findings"]) for c in hit["changes"]] == [
        (15, FIRST, [missing("a")]), (22, FIRST, [missing("b")])]
    assert "; 2 resumes affected" in ev.incident_line(hit)


@pytest.mark.parametrize("resumed_at", [25, 15], ids=["after the load", "before the load"])
def test_a_load_inside_an_attempt_and_a_resume_at_the_next_attempts_start_are_both_judged(resumed_at):
    """The second attempt resumes after the first one's load, or at a step before it (rolling the load's step back):
    neither hides the other."""
    records = rows([(FIRST, range(30)), (SECOND, range(resumed_at, resumed_at + 10))],
                   {(FIRST, 20): load(compared("a")), (SECOND, resumed_at): load(compared("b"))})
    evidence = ev.build_evidence(records)
    hit = _incident(evidence)
    assert hit["resumes"] == 2 and hit["step"] == min(20, resumed_at)
    assert sorted((c["step"], c["attempt"], c["findings"][0]["tensors"]) for c in hit["changes"]) == sorted(
        [(20, FIRST, ["a"]), (resumed_at, SECOND, ["b"])])
    assert sorted((e["step"], e["attempt"]) for e in evidence["checkpoint_tensors"]["entries"]) == sorted(
        [(20, FIRST), (resumed_at, SECOND)])
    # The second attempt replaces steps the first one stored, so a judge fed in pieces starts over there (the prefix
    # rule's own case): fed in pieces of every size it gives `build_evidence` on what it was fed.
    assert _hold_the_prefix_rule(f"a load and a resume at {resumed_at}", records) > 0


def _fed(records, cut):
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in records[:cut]]) == "ok"
    assert judge.feed([dict(r) for r in records[cut:]]) == "ok"
    return judge.evidence()


UNAVAILABLE = [
    ("names_differ", {"state": "unavailable", "why": "names_differ", "closest": None}, None),
    ("not_identified", {"state": "unavailable", "why": "not_identified"}, {k: v for k, v in COMPONENTS.items() if k != "model"}),
    ("model_not_readable", {"state": "unavailable", "why": "model_not_readable"}, None),
    ("ambiguous", {"state": "unavailable", "why": "ambiguous", "candidates": ["a", "b"]}, None),
]


@pytest.mark.parametrize("why,tensors,components", UNAVAILABLE, ids=[u[0] for u in UNAVAILABLE])
def test_a_tensor_state_that_reads_unavailable_at_an_attempts_start_reads_the_same_inside_an_attempt(
        why, tensors, components):
    at_start = rows([(FIRST, range(20)), (SECOND, range(20, 30))], {(SECOND, 20): load(tensors, components)})
    inside = rows([(FIRST, range(30))], {(FIRST, 20): load(tensors, components)})
    found = {}
    for name, records in (("start", at_start), ("inside", inside)):
        evidence = ev.build_evidence(records)
        hit = _incident(evidence)
        [entry] = evidence["checkpoint_tensors"]["entries"]
        assert (entry["state"], entry["why"], entry["step"]) == ("unavailable", why, 20)
        found[name] = (hit["changes"][0]["findings"] if hit else None,
                       {k: v for k, v in entry.items() if k != "attempt"},
                       evidence["kind_checks"][KIND]["value"], evidence.get("not_checked", []))
    # At an attempt's start, as at 2fb75ebc: a model not identified is named (the model is expected), the others read
    # in the checkpoint_tensors block alone. Inside an attempt no component is expected, and a comparison of the tensors
    # that could not be made is listed (round 4).
    assert (found["start"][0] is not None) is (why == "not_identified") and found["start"][3] == []
    assert found["inside"][0] is None and found["inside"][1] == found["start"][1]
    [listed] = found["inside"][3]
    assert listed["check"] == "resume_state" and listed["reason"].endswith(f"not compared: {why}")


# --- the parts that compare the checkpoint with the run's position --------------------------------


def _position_case(where: str, part: str) -> list[dict[str, Any]]:
    """A load at step 20 whose record holds one part's input: inside attempt FIRST, or at SECOND's start."""
    components = dict(COMPONENTS)
    extra: dict[str, Any] = {}
    record_extra: dict[str, Any] = {}
    if part == "scheduler":
        components["scheduler"] = {"last_epoch": 10, "step_count": 11, "keys": ["scheduler"]}
    elif part == "optimizer":
        record_extra["optimizer"] = {"entries_before": 2, "entries_after": 2, "step_after": 1.0}
    elif part == "scale":
        components["scaler"] = {"scale": 65536.0, "growth_tracker": 0, "keys": ["scaler"]}
        extra["grad_scale"] = 1024.0
    spans = [(FIRST, range(30))] if where == "inside" else [(FIRST, range(20)), (SECOND, range(20, 30))]
    records = rows(spans, {(spans[-1][0], 20): load(compared(), components)}, **extra)
    for record in records:
        if part == "scheduler":
            record["lr"] = [1e-3 * (0.5 ** (record["step"] // 5))]  # a schedule: the scheduler is expected
        if part == "scale" and record["step"] in (0, 20):
            record["grad_scale"] = 65536.0  # the initial scale, again at the load
        if record["step"] == 20:
            record["checkpoint"].update(record_extra)
    return records


FINDING = {"scheduler": ("scheduler", "position"), "optimizer": ("optimizer", "step_reset"),
           "scale": ("scaler", "initial_scale")}
WORDS = {"scheduler": "the scheduler's last_epoch", "optimizer": "the optimizer's step counter",
         "scale": "the loss scale"}


def _findings_of(evidence):
    hit = _incident(evidence)
    return [(f["component"], f["finding"]) for c in (hit or {}).get("changes", ()) for f in c["findings"]]


def test_a_schedulers_last_epoch_is_compared_at_a_start_and_inside_an_attempt_only_at_a_save():
    """Round 4: inside an attempt only with the same scheduler's at the save the load repeats, and with no save that
    places it, listed. At an attempt's start (lane evidence, Dec 11, 2026) a `last_epoch` far from the resumed step is
    compared with that step only where a save of the run shows the scheduler stepped once an optimizer step (here one
    after step 4 holding `last_epoch` 5); with no save it is listed, as a scheduler stepped once an epoch counts epochs."""
    start = ev.build_evidence(_position_case("start", "scheduler"))
    assert ("scheduler", "position") not in _findings_of(start)
    assert "resume_state" in [e["check"] for e in start["not_checked"]]
    shown = _position_case("start", "scheduler")
    for record in shown:
        if record["step"] == 4:
            record["checkpoint"] = {"save": {"after_step": 4, "components": {"scheduler": {"last_epoch": 5}}}}
    assert ("scheduler", "position") in _findings_of(ev.build_evidence(shown))
    inside = ev.build_evidence(_position_case("inside", "scheduler"))
    assert _incident(inside) is None
    assert sorted(e["check"] for e in inside["not_checked"]) == ["resume_lr", "resume_state"]
    assert "the scheduler of the checkpoint loaded inside attempt" in inside["kind_checks"][KIND]["reason"]


def test_a_loss_scale_back_at_the_first_inside_an_attempt_is_listed_where_nothing_places_the_load():
    start = ev.build_evidence(_position_case("start", "scale"))
    hit = _incident(start)
    assert FINDING["scale"] in [(f["component"], f["finding"]) for f in hit["changes"][0]["findings"]]
    assert start["kind_checks"][KIND]["value"] == "checked"
    unplaced = _position_case("inside", "scale")
    inside = ev.build_evidence(unplaced)
    assert _incident(inside) is None
    check = inside["kind_checks"][KIND]
    assert check["value"] == "unavailable" and check["check"] == "resume_state"
    assert "step 20" in check["reason"] and WORDS["scale"] in check["reason"], check["reason"]
    [entry] = inside["not_checked"]
    assert (entry["step"], entry["rank"]) == (20, 0)
    # A check that could not be made: the run reads degraded, and says which.
    assert inside["run_state"]["state"] == "degraded"
    assert [r["checks"] for r in inside["run_state"]["reasons"] if r["code"] == "not_checked"] == [["resume_state"]]
    assert _text(inside) == _text(_fed(unplaced, 20))


def test_a_step_counter_back_at_one_past_the_first_steps_is_named_inside_an_attempt():
    """Fix (a) of round 4: a step counter back at 1 where the run is past its first steps is `step_reset`, whether or
    not the checkpoint holds a counter of its own."""
    inside = ev.build_evidence(_position_case("inside", "optimizer"))
    assert FINDING["optimizer"] in [(f["component"], f["finding"]) for f in _incident(inside)["changes"][0]["findings"]]


@pytest.mark.parametrize("part", ["optimizer", "scale"])
def test_a_step_counter_or_a_scale_that_no_position_could_read_as_reset_reads_as_the_records_allow(part):
    """A scale that is not back at the run's first is no question at any place. An optimizer whose checkpoint holds
    state and no step counter cannot be shown loaded or not, and that is listed (round 4)."""
    records = _position_case("inside", part)
    if part == "optimizer":
        records[20]["checkpoint"]["optimizer"]["step_after"] = 21.0
    else:
        records[20]["grad_scale"] = 1024.0
    evidence = ev.build_evidence(records)
    assert _incident(evidence) is None
    if part == "scale":
        assert evidence.get("not_checked", []) == [] and evidence["run_state"]["state"] == "healthy"
    else:
        assert [e["check"] for e in evidence["not_checked"]] == ["resume_state"]


def test_a_complete_adam_load_inside_an_attempt_reads_checked():
    """Adam keeps a step counter, so the snapshot of the process's first load has `step_after` past 1: judged."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="c", sink=sink, capture="full", heartbeat_seconds=None)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(30):
        if step == 20:
            state = {"model": {k: v.clone() for k, v in model.state_dict().items()},
                     "optimizer": copy.deepcopy(optimizer.state_dict()), "rng": torch.get_rng_state(),
                     "sampler": {"epoch": 1}}
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
        loss = model(torch.randn(3, 4)).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    session.close()
    [load] = [r for r in sink.records if "load" in (r.get("checkpoint") or {})]
    assert load["checkpoint"]["optimizer"]["step_after"] > 1
    evidence = ev.build_evidence(sink.records)
    assert evidence["incidents"] == [] and evidence.get("not_checked", []) == []
    assert evidence["kind_checks"][KIND]["value"] == "checked" and evidence["run_state"]["state"] == "healthy"


def test_an_optimizer_that_started_empty_is_judged_inside_an_attempt_and_its_step_counter_is_not_asked_for():
    """`empty` reads the snapshot alone; `step_reset` is the rule's other branch and is not reached."""
    records = rows([(FIRST, range(30))], {(FIRST, 20): load(compared())})
    records[20]["checkpoint"]["optimizer"] = {"entries_before": 0, "entries_after": 2, "step_after": 1.0}
    evidence = ev.build_evidence(records)
    assert _incident(evidence)["changes"][0]["findings"] == [
        {"component": "optimizer", "finding": "empty", "entries_after": 2}]
    assert evidence["kind_checks"][KIND]["value"] == "checked"


# --- every reader -----------------------------------------------------------------------------


def _command(monkeypatch, capsys, *args: str) -> str:
    monkeypatch.setattr(sys, "argv", ["tensorquill", *args])
    capsys.readouterr()
    ev.main()
    return capsys.readouterr().out


def test_every_reader_says_the_same_of_a_load_inside_an_attempt(tmp_path, monkeypatch, capsys):
    records = owner_records()
    capture = tmp_path / "loaded" / "c.rank0.jsonl"
    capture.parent.mkdir()
    capture.write_text("".join(json.dumps(r) + "\n" for r in records))
    healthy = tmp_path / "healthy" / "c.rank0.jsonl"
    healthy.parent.mkdir()
    healthy.write_text("".join(json.dumps(r) + "\n" for r in records if "checkpoint" not in r))
    want = ev.build_evidence(tensorquill.load_records(capture))
    line = ev.incident_line(_incident(want))
    assert "Checkpoint loaded at step 20" in line and "2.weight" in line

    # The command line's text and evidence file.
    out = tmp_path / "evidence.json"
    text = _command(monkeypatch, capsys, str(capture), "-o", str(out))
    assert line in text, text
    written = json.loads(out.read_text())
    assert _incident(written)["changes"] == _incident(want)["changes"]
    assert written["checkpoint_tensors"] == want["checkpoint_tensors"]
    assert written["kind_checks"][KIND]["value"] == "checked"

    # The watcher's line.
    lines: list[str] = []
    ev.watch(capture, tmp_path / "watched.json", interval=0.0, polls=1,
             on_update=lambda evidence, path: lines.append(ev.incident_summary(evidence)))
    assert lines and line in lines[-1], lines

    # The MCP answers.
    answer = call(capture, "list_incidents")
    [listed] = [i for i in answer["incidents"] if i["kind"] == KIND]
    assert listed["step"] == 20 and answer["checkpoint_tensors"] == want["checkpoint_tensors"]
    one = call(capture, "get_incident", {"id": listed["id"]})
    assert one["checkpoint_tensors"] == want["checkpoint_tensors"]

    # `compare`, the run with the load as A and the same run without it as B.
    said = _command(monkeypatch, capsys, "compare", str(capture), str(healthy), "-o", str(tmp_path / "compare.json"))
    # The owner's summed loss raises a gradient and an activation spike in both runs; the load's incident is A's alone.
    assert "A only: resume_incomplete (observation), first at A step 20" in said, said
    assert "resume_incomplete: checked (1 records) in A; not configured in B" in said, said
    compared = json.loads((tmp_path / "compare.json").read_text())
    assert compared["runs"][0]["incidents"] == compared["runs"][1]["incidents"] + 1, compared["runs"]

    # The report's sentence and `proven`, which the page shows.
    report = jd.report_from_evidence(want, attempt=records[0]["attempt"], last_step=29, steps=30)
    [sent] = [i for i in report["incidents"] if i["kind"] == KIND]
    assert sent["sentence"] == line and sent["proven"] == kind_support.proven(KIND)
