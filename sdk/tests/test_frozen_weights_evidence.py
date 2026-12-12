"""The frozen-parameter rule (`evidence_frozen.py`) read over records, apart from the capture that writes them
(`test_frozen_weights_capture.py`): the prefix rule through `RankJudge` at every cut and through `feed_all`,
records written before the check, an unavailable check, the Flight row and back, the judge's report read back as a
store reader reads it, the summary's sentence, and the old reader (this tree at `eb7f98b6`, before the kind) given
the new records. Added by the frozen-parameter work of Dec 12, 2026 (row 126).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import tensorquill
from tensorquill import evidence as ev
from tensorquill.evidence_frozen import FROZEN_KIND, describe
from tensorquill.flight_rows import record_to_row, row_to_record

from test_frozen_weights_capture import model_and_clone, train
from test_judge_report import _j5

KIND = FROZEN_KIND


def _silent(step, session):
    if step == 4:
        with torch.no_grad():
            session_model = session._frozen_watch._model()
            session_model.backbone[0].weight.add_(1e-3)


@pytest.fixture(scope="module")
def detected(tmp_path_factory):
    model, _ = model_and_clone()
    records, _ = train(tmp_path_factory.mktemp("detected"), model, at=_silent)
    return records


@pytest.fixture(scope="module")
def healthy(tmp_path_factory):
    model, _ = model_and_clone()
    records, _ = train(tmp_path_factory.mktemp("healthy"), model)
    return records


def _view(evidence):
    return ([i for i in evidence["incidents"] if i["kind"] == KIND], evidence["kind_checks"][KIND],
            evidence.get("run_state", {}).get("state"))


def test_the_detected_records_raise_one_incident_dated_to_its_window(detected):
    found, check, _ = _view(tensorquill.build_evidence(detected))
    assert len(found) == 1 and (found[0]["since_step"], found[0]["step"]) == (3, 5)
    assert found[0]["parameters"] == ["backbone.0.weight"] and check["value"] == "checked"
    assert found[0]["evidence"]["backbone.0.weight"]["positions_changed"] > 0


@pytest.mark.parametrize("which", ["healthy", "detected"])
def test_every_prefix_judged_by_a_rank_judge_fed_in_two_parts_is_build_evidence_on_it(which, request):
    records = request.getfixturevalue(which)
    for cut in range(len(records) + 1):
        for split in (0, cut // 2, cut):
            judge = ev.RankJudge(samples=False)
            assert judge.feed(records[:split]) == "ok" and judge.feed(records[split:cut]) == "ok"
            assert _view(judge.evidence()) == _view(tensorquill.build_evidence(records[:cut])), (cut, split)
    judge = ev.RankJudge(samples=False)
    judge.feed_all(lambda: iter([records[:3], records[3:7], records[7:]]))
    assert _view(judge.evidence()) == _view(tensorquill.build_evidence(records))


def test_a_cut_before_the_first_changed_check_has_no_incident_and_the_last_has_it(detected):
    at = next(n for n, r in enumerate(detected) if (r.get("frozen_weights") or {}).get("changed"))
    assert not _view(tensorquill.build_evidence(detected[:at]))[0]
    assert _view(tensorquill.build_evidence(detected[:at + 1]))[0]


def test_records_written_before_the_check_read_the_kind_as_not_configured(detected):
    old = [{k: v for k, v in r.items() if k != "frozen_weights"} for r in detected]
    evidence = tensorquill.build_evidence(old)
    found, check, _ = _view(evidence)
    assert not found and check["value"] == "not_configured" and "coverage" not in check
    assert not [e for e in evidence.get("not_checked", ()) if e.get("check") == "frozen_weights"]
    assert KIND in ev.kinds_by_value(evidence)["not_configured"]


def test_an_unavailable_check_reads_unavailable_and_degrades_the_run(healthy):
    records = [dict(r) for r in healthy]
    for r in records:
        if "frozen_weights" in r:
            r["frozen_weights"] = {"v": 1, "unavailable": "every frozen parameter is refused"}
    evidence = tensorquill.build_evidence(records)
    found, check, state = _view(evidence)
    assert not found and check["value"] == "unavailable" and state == "degraded"
    assert [e["kinds"] for e in evidence["not_checked"] if e["check"] == "frozen_weights"] == [[KIND]]


def test_the_coverage_says_what_was_compared_and_how(healthy):
    cover = tensorquill.build_evidence(healthy)["kind_checks"][KIND]["coverage"]
    assert cover["method"] == "sampled_positions_and_norm" and cover["samples"] == 64
    assert (cover["watched"], cover["checks"], cover["compared_checks"]) == (4, 6, 5)
    assert "sampled positions" in cover["limits"]


@pytest.mark.parametrize("which", ["healthy", "detected"])
def test_each_record_goes_through_a_flight_row_and_back_unchanged_in_extra_json(which, request):
    for record in request.getfixturevalue(which):
        row = record_to_row(record)
        if "frozen_weights" in record:
            assert "frozen_weights" in json.loads(row["extra_json"])
        assert row_to_record(row) == record


@pytest.mark.parametrize("which", ["healthy", "detected"])
def test_the_judges_report_read_back_is_the_evidence(which, request, tmp_path):
    assert _j5(tmp_path, request.getfixturevalue(which)) == []


def test_the_summary_says_the_window_and_never_a_step_of_its_own(detected):
    found = _view(tensorquill.build_evidence(detected))[0][0]
    sentence = describe(found)
    assert sentence.startswith("Frozen parameter backbone.0.weight changed value after step 3 and by step 5 (")
    assert "sampled positions differ" in sentence
    assert sentence in ev.incident_summary(tensorquill.build_evidence(detected))
    assert describe({"parameters": ["w"], "step": 9, "evidence": {"w": {"positions_changed": 1}}}) == \
        "Frozen parameter w changed value by step 9 (1 of None sampled positions differ)"


def test_a_real_server_stores_the_records_and_its_report_and_status_carry_the_kind_as_an_invariant(detected, tmp_path):
    """The records over Flight into a real server's store, judged by the worker beside it: the report carries the
    incident with its class and sentence, the server's run state names it, and the all-ranks look agrees."""
    from test_incident_classes import _server, wait_for_reasons

    twa = _server()
    from test_server_reports import QUICK_STATUS

    run = twa.Run(tmp_path, *twa.FAST, *QUICK_STATUS)
    run.send(0, [{**r, "run_id": twa.RUN} for r in detected])
    report = json.loads(run.report_file(0).read_text())
    [incident] = [i for i in report["incidents"] if i["kind"] == KIND]
    assert (incident["class"], incident["since_step"], incident["step"]) == ("invariant", 3, 5)
    assert incident["sentence"].startswith("Frozen parameter backbone.0.weight changed value after step 3 and by step 5")
    assert report["kind_checks"][KIND]["value"] == "checked"
    found = wait_for_reasons(twa, run, "unhealthy", ["incidents"])
    assert found["reasons"][0]["kinds"] == [KIND]
    evidence, summary = twa.look(run, tmp_path / "look")
    [group] = [g for g in evidence["incident_groups"] if g["incident"]["kind"] == KIND]
    assert group["class"] == "invariant" and "after step 3 and by step 5" in summary


def test_the_mcp_server_lists_the_incident_and_gives_it_by_its_id(detected, tmp_path):
    from test_mcp_server import Client

    path = tmp_path / "data" / "frozen.rank0.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in detected), encoding="utf-8")
    (tmp_path / "cwd").mkdir()
    client = Client(path, cwd=tmp_path / "cwd", log=tmp_path / "mcp.log")
    try:
        client.initialize()
        listed = client.call("list_incidents")
        [listed_one] = [i for i in listed["incidents"] if i["kind"] == KIND]
        found = client.call("get_incident", id=listed_one["id"])
        assert client.close() == 0
    finally:
        client.kill()
    assert listed_one["class"] == "invariant" and listed_one["step"] == 5
    assert found["incident"]["since_step"] == 3 and found["incident"]["parameters"] == ["backbone.0.weight"]


OLD = "eb7f98b6"


def test_the_tree_before_the_kind_reads_the_new_records_without_failing(detected, tmp_path):
    """New records given to the SDK as it was before the kind: it reads them, raises nothing and reports no
    incident of a kind it does not know (the key is one it does not read)."""
    git = shutil.which("git")
    root = Path(__file__).resolve().parents[2]
    if git is None or subprocess.run([git, "-C", str(root), "cat-file", "-e", OLD], capture_output=True).returncode:
        pytest.skip("the commit before the kind is not in this clone")
    archive = subprocess.run([git, "-C", str(root), "archive", OLD, "sdk/src"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], input=archive.stdout, check=True)
    records = tmp_path / "run.rank0.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in detected), encoding="utf-8")
    script = ("import json, sys, tensorquill\n"
              "e = tensorquill.build_evidence([json.loads(l) for l in open(sys.argv[1])])\n"
              "print(json.dumps([sorted(i['kind'] for i in e['incidents']), len(e['kind_checks']), "
              "e['run_state']['state']]))")
    out = subprocess.run([sys.executable, "-c", script, str(records)], capture_output=True, text=True,
                         env={"PYTHONPATH": str(tmp_path / "sdk" / "src"), "PATH": "/usr/bin:/bin"}, check=True)
    kinds, count, state = json.loads(out.stdout.strip().splitlines()[-1])
    assert KIND not in kinds and count == 36 and state in ("healthy", "unknown")
