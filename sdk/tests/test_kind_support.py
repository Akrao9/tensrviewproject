"""How each incident kind's rule has been proven (`kind_support`), and where that is said: a row for every kind the
evidence classes, from the three values only, each not "untested" naming its source; each incident of a judge's report carries it as `proven`, which the
readers of the evidence leave out, as they do `sentence`; the command line prints it under each incident in one
rank's summary and the all-ranks summary; the MCP server gives it beside the class; and the page's words cover exactly
the three values.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import judge as jd
from tensorquill import kind_support as ks
from tensorquill import mcp_server

from test_judge_report import _every_rank_set, _judged

ROOT = Path(__file__).resolve().parents[2]


def test_every_kind_the_evidence_classes_has_a_row_of_a_known_value():
    assert list(ks.KIND_PROVEN) == list(ev.INCIDENT_CLASSES)
    wrong = {kind: value for kind, value in ks.KIND_PROVEN.items() if value not in ks.PROVEN_VALUES}
    assert wrong == {}
    assert ks.PROVEN_VALUES == ("gpu", "cpu", "untested")
    assert set(ks.PROVEN_WORDS) == set(ks.PROVEN_VALUES)
    assert ks.proven("activation_spike") == "gpu" and ks.proven("made_up") is None and ks.proven(None) is None


# Words that name the GPU a run was on, as the repository's lines write them.
GPU_WORDS = ("GPU", "A100", "L40S", "CUDA", "RTX PRO 6000")


def test_every_row_but_an_untested_one_quotes_what_it_rests_on_and_each_phrase_is_in_its_file_today():
    """A row's value rests on phrases quoted from the repository: one from the check script, which plants the failure,
    and the lines that record its runs. Each phrase must be in its file as written today, so a line later corrected
    breaks the row; a "gpu" row must quote a line that names a GPU, and no sentence or table cell holding one of its
    phrases may say that it did not run there."""
    assert set(ks.KIND_EVIDENCE) == set(ks.KIND_SOURCE) == {k for k, v in ks.KIND_PROVEN.items() if v != "untested"}
    wrong = []
    for kind, quoted in ks.KIND_EVIDENCE.items():
        if not any(path.startswith("sdk/examples/") for path, _ in quoted):
            wrong.append((kind, "no phrase from the check script"))
        for path, phrase in quoted:
            file = ROOT / path
            if len(phrase) < 15:
                wrong.append((kind, path, "a phrase too short to say anything", phrase))
            elif not file.is_file():
                wrong.append((kind, path, "no such file"))
            elif phrase not in file.read_text(encoding="utf-8"):
                wrong.append((kind, path, "not in the file", phrase))
        if ks.KIND_PROVEN[kind] == "gpu" and not any(
                word in phrase for path, phrase in quoted if not path.startswith("sdk/examples/") for word in GPU_WORDS):
            wrong.append((kind, "a gpu row that quotes no line naming a GPU"))
        if not ks.KIND_SOURCE[kind].strip():
            wrong.append((kind, "no words"))
        if ks.KIND_PROVEN[kind] == "gpu":
            for path, phrase in quoted:
                if path.startswith("sdk/examples/") or not (ROOT / path).is_file():
                    continue
                for said in _sentences_around(phrase, (ROOT / path).read_text(encoding="utf-8")):
                    if _says_not_on_a_gpu(said):
                        wrong.append((kind, path, "a gpu row quoting a sentence that says it did not run there", said))
    assert wrong == []


# Words that say a thing did not run on a GPU, within one sentence or table cell: a negation before "on a GPU" (or on
# an A100, an L40S, any GPU), "never run", "yet to run", "CPU only" or "CPU-only", "untried" beside a GPU's name, or
# "not run", "not tested" or "not verified" followed by one.
GPU_NAMES = r"(?:GPUs?|A100|L40S|CUDA|NCCL|RTX PRO 6000)"
NOT_ON_A_GPU = (
    r"\b(?:not|never|none|nothing|neither)\b[^.;|]{0,80}?\bon (?:a|an|any|the|one) " + GPU_NAMES + r"\b",
    r"\bnever (?:been )?run\b",
    r"\byet to (?:be )?run\b",
    r"\bCPU[- ]only\b",
    r"\buntried\b[^.;|]{0,60}?" + GPU_NAMES + "|" + GPU_NAMES + r"[^.;|]{0,60}?\buntried\b",
    r"\bnot (?:yet )?(?:been )?(?:run|tested|verified)\b[^.;|]{0,40}?" + GPU_NAMES,
)


def _says_not_on_a_gpu(sentence):
    return any(re.search(pattern, sentence, re.I) for pattern in NOT_ON_A_GPU)


def _sentences_around(phrase, text):
    """Each sentence or table cell of `text` that holds `phrase`: from the boundary before it (". ", ";", "|" or a line's
    start) to the one after it."""
    found, start = [], text.find(phrase)
    while start >= 0:
        end = start + len(phrase)
        before = max(text.rfind(mark, 0, start) for mark in (". ", ";", "|", "\n"))
        after = [at for at in (text.find(mark, end) for mark in (". ", ";", "|", "\n")) if at >= 0]
        found.append(text[before + 1:min(after, default=len(text))])
        start = text.find(phrase, start + 1)
    return found


@pytest.mark.parametrize("said, flagged", [
    ("Not run on a GPU; tested on CPU only", True),
    ("the replica check has not run on any GPU", True),
    ("The script's CUDA path is untried on a GPU", True),
    ("a CPU-only check of the rule", True),
    ("the hang check has yet to run on an L40S", True),
    ("The NCCL path has never run", True),
    ("but not against a planted failure of their own kind on a GPU", True),
    ("Run on a GPU on Nov 24, 2026 (`ec089de`), not since: two ranks over NCCL", False),
    ("Run on a GPU: `routing-entropy` found the seeded collapse at step 250, and `compile-gate-toy` showed no graph break,"
     " recompile or CUDA-graph skip with both on", False),
])
def test_the_words_that_say_a_thing_did_not_run_on_a_gpu(said, flagged):
    assert _says_not_on_a_gpu(said) is flagged


@pytest.mark.parametrize("change", [
    lambda e: {**e, "activation_spike": ()},  # a row with nothing quoted
    lambda e: {**e, "activation_spike": e["activation_spike"][1:]},  # without its check script
    lambda e: {**e, "activation_spike": (*e["activation_spike"][:1], ("sdk/README.md", "Tested on CPU only"))},  # gpu, no GPU
    lambda e: {**e, "replica_drift": (*e["replica_drift"], ("sdk/README.md", "a line this file does not hold"))},
    lambda e: {**e, "replica_drift": (*e["replica_drift"], ("sdk/NO_SUCH_FILE.md", "a line of a file that is gone"))},
    # a gpu row quoting a line that names a GPU and says it did not run there
    lambda e: {**e, "activation_spike": (*e["activation_spike"],
                                         ("sdk/README.md", "Not run on a GPU; tested on CPU only where PyTorch can train it there"))},
    # ... or whose sentence says so around a phrase that does not
    lambda e: {**e, "collective_hang": (*e["collective_hang"], ("GPU_RUN_SHEET.md", "and everything after `87dbd39`"))},
])
def test_the_check_of_the_quotes_fails_for_each_fault(change, monkeypatch):
    monkeypatch.setattr(ks, "KIND_EVIDENCE", change(dict(ks.KIND_EVIDENCE)))
    with pytest.raises(AssertionError):
        test_every_row_but_an_untested_one_quotes_what_it_rests_on_and_each_phrase_is_in_its_file_today()


@pytest.mark.parametrize("table", [
    {k: v for k, v in ks.KIND_PROVEN.items() if k != "non_finite"},  # a kind without a row
    {**ks.KIND_PROVEN, "non_finite": "tpu"},  # a row of a value not known
    {**ks.KIND_PROVEN, "made_up": "gpu"},  # a row of a kind the evidence does not class
])
def test_the_check_of_the_table_fails_for_a_missing_row_or_an_unknown_value(table, monkeypatch):
    monkeypatch.setattr(ks, "KIND_PROVEN", table)
    with pytest.raises(AssertionError):
        test_every_kind_the_evidence_classes_has_a_row_of_a_known_value()


def test_each_incident_of_a_report_carries_its_kinds_proven_value_and_the_wire_keeps_it():
    kinds = set()
    for where, records in _every_rank_set():
        report, _, _, _ = _judged(records)
        back = json.loads(jd.report_body(report))
        for incident in back["incidents"]:
            kinds.add(incident["kind"])
            assert incident.get("proven") == ks.KIND_PROVEN[incident["kind"]], (where, incident["kind"])
    assert {"grad_spike", "non_finite", "replica_drift"} <= kinds


def test_an_incident_of_a_kind_the_table_does_not_hold_is_reported_without_the_key(monkeypatch):
    monkeypatch.setattr(ks, "KIND_PROVEN", {k: v for k, v in ks.KIND_PROVEN.items() if k != "non_finite"})
    incidents = [{"kind": "non_finite", "step": 4, "layers": ["a"], "gradients": []},
                 {"kind": "grad_spike", "step": 3}]
    report = jd.report_from_evidence({"run_id": "r", "rank": 0, "incidents": incidents}, attempt=1, last_step=4, steps=5)
    assert [i.get("proven") for i in report["incidents"]] == [None, "gpu"]
    assert "proven" not in report["incidents"][0]


def test_a_report_with_or_without_proven_reads_back_the_same(tmp_path):
    """A reader of the evidence leaves `proven` out, so a report from a judge without the key (an older one) and one
    with it read back to the same report and evidence, as `build_evidence` gives it."""
    records = next(own for _, own in _every_rank_set() if len(_judged(own)[0]["incidents"]) >= 2)
    report, attempt, last, order = _judged(records)
    assert all("proven" in i for i in report["incidents"])
    older = {**report, "incidents": [{k: v for k, v in i.items() if k != "proven"} for i in report["incidents"]]}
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
    assert not any("proven" in i for i in looks[0][1]["incidents"])


def _evidence(incidents):
    return {"schema_version": 1, "run_id": "r", "rank": 0, "incidents": incidents, "samples": []}


# An incident as a detector gives it, with the keys its line reads: here an activation spike (gpu) and a repeated
# epoch order (cpu); a non-finite value (untested) needs only its layers.
def _incident(kind):
    for _, records in _every_rank_set():
        found = next((i for i in ev.build_evidence(records)["incidents"] if i["kind"] == kind), None)
        if found is not None:
            return {k: v for k, v in found.items() if k != "scalars"}  # no scalar lines between it and its proven line
    raise AssertionError(f"no record set gives {kind}")


DRIFT = {"kind": "replica_drift", "step": 5, "class": "invariant"}
NAN = {"kind": "non_finite", "step": 6, "class": "invariant", "layers": ["blocks.0"], "gradients": []}


def test_one_ranks_summary_prints_how_the_rule_was_proven_under_each_incident():
    incidents = [_incident("activation_spike"), NAN, _incident("epoch_order_repeated")]
    lines = ev.incident_summary(_evidence(incidents)).splitlines()
    for incident in incidents:
        at = lines.index(ev.incident_line(incident))
        assert lines[at + 1] == "  " + ks.PROVEN_WORDS[ks.KIND_PROVEN[incident["kind"]]], lines
    assert "  Rule proven: caught a planted failure on a GPU run." in lines
    assert "  Rule proven: not yet tried on a planted failure." in lines
    assert "  Rule proven: caught a planted failure on CPU only." in lines
    # A kind this version does not know gets no such line.
    made_up = ev.incident_summary(_evidence([{"kind": "made_up", "step": 9}]))
    assert "Rule proven" not in made_up


def test_the_all_ranks_summary_prints_it_under_each_group():
    incidents = [_incident("grad_spike"), NAN]
    one = ev.build_evidence([])
    one.update(_evidence(incidents))
    combined = ev.combine_rank_evidence({0: one})
    lines = ev.incident_summary({**combined, "view": ev.ALL_RANKS_VIEW}).splitlines()
    for incident in incidents:
        at = next(n for n, line in enumerate(lines) if line == f"  - {ev.incident_line(incident)}")
        assert lines[at + 1] == "    " + ks.PROVEN_WORDS[ks.KIND_PROVEN[incident["kind"]]], lines


def test_the_all_ranks_summary_prints_it_under_each_incident_of_the_run_as_a_whole():
    one = ev.build_evidence([])
    one.update(_evidence([]))
    combined = ev.combine_rank_evidence({0: one})
    combined["run_incidents"] = [dict(NAN)]
    lines = ev.incident_summary({**combined, "view": ev.ALL_RANKS_VIEW}).splitlines()
    at = lines.index(ev.incident_line(NAN))
    assert lines[at + 1] == "  " + ks.PROVEN_WORDS["untested"], lines


def test_the_mcp_server_gives_it_beside_the_class(tmp_path):
    path = tmp_path / "run.evidence.json"
    path.write_text(json.dumps(_evidence([DRIFT, NAN, {"kind": "made_up", "step": 9}])), encoding="utf-8")
    source = mcp_server.Source(path)
    listed = mcp_server.list_incidents(source, {})
    assert [(i["id"], i.get("proven")) for i in listed["incidents"]] == [
        ("replica_drift@5", "gpu"), ("non_finite@6", "untested"), ("made_up@9", None)]
    assert "proven" not in listed["incidents"][2]
    got = mcp_server.get_incident(source, {"id": "non_finite@6"})
    assert got["proven"] == "untested" and got["proven_meaning"] == ks.PROVEN_WORDS["untested"]
    assert "proven" not in mcp_server.get_incident(source, {"id": "made_up@9"})


def test_the_page_has_words_for_exactly_the_three_values():
    path = ROOT / "server" / "ui" / "js" / "logic" / "kinds.js"
    if not path.is_file():
        pytest.skip("server/ not in this checkout")
    block = re.search(r"export const PROVEN_LABELS = \{(.*?)\n\};", path.read_text(encoding="utf-8"), re.S)
    assert block, "PROVEN_LABELS not found in logic/kinds.js"
    assert tuple(re.findall(r"^\s*([a-z_]+): \"", block.group(1), re.M)) == ks.PROVEN_VALUES
