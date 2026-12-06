"""The cross-rank activation compare (`replica_activation_mismatch`, `activation_compare.py`): the shared cases
(`fixtures/replica_probe/cases.json`, written by hand by `make_cases.py`) through `compare_probes` and the run's
`kind_checks` entry, the rules each case holds, and the bounds of the result.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import activation_compare as ac
from tensorquill import evidence as ev

CASES = json.loads((Path(__file__).parent / "fixtures" / "replica_probe" / "cases.json").read_text())


def _subset(found: object, expected: object, path: str = "") -> list[str]:
    """Where `found` lacks a key of `expected` or holds another value under it; a list item by item."""
    if isinstance(expected, dict) and isinstance(found, dict):
        return [p for key, value in expected.items()
                for p in (_subset(found[key], value, f"{path}.{key}") if key in found else [f"{path}.{key} missing"])]
    if isinstance(expected, list) and isinstance(found, list) and expected and isinstance(expected[0], dict):
        if len(found) != len(expected):
            return [f"{path}: {len(found)} items != {len(expected)}"]
        return [p for i, (a, b) in enumerate(zip(found, expected)) for p in _subset(a, b, f"{path}[{i}]")]
    return [] if found == expected else [f"{path}: {found!r} != {expected!r}"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_shared_case(name: str) -> None:
    case = CASES[name]
    found = ac.compare_probes(case["records"])
    expected = dict(case["expected"])
    check_value = expected.pop("check")
    assert _subset(found, expected) == [], (_subset(found, expected), found)
    check, gap = ac.kind_check(found)
    assert check["value"] == check_value, check
    assert (gap is not None) == (check["value"] == "unavailable"), (check, gap)
    if gap is not None:
        assert gap["kinds"] == [ac.KIND] and gap["reason"] == check["reason"] and check["reason"]


def test_the_cases_are_the_ones_named() -> None:
    assert sorted(CASES) == sorted([
        "three_ranks_equal", "three_ranks_one_block_differs_rank_named", "two_ranks_differ_inconclusive",
        "weights_differ_not_compared", "no_replica_observation_at_probe_step", "buffers_differ_not_compared",
        "buffers_not_recorded", "probe_failed_on_one_rank_missing", "one_rank_no_peer", "device_name_differs_not_peers",
        "block_shape_differs_block_not_compared", "input_signature_differs", "probe_callable_input_not_read",
        "cuda_difference_evidence_only", "sharded_model_unavailable", "two_launches_not_compared",
        "nonfinite_block_stands_apart", "consecutive_differences_one_incident", "frozen_parameter_not_observed",
        "replica_params_subset_not_compared", "parameters_not_recorded"])


def test_the_reasons_say_why() -> None:
    """The unavailable reasons name the cause: a sharded model, a GPU, a callable probe, buffers that differ, none
    compared."""
    reason = lambda name: ac.kind_check(ac.compare_probes(CASES[name]["records"]))[0]["reason"]  # noqa: E731
    assert "sharded" in reason("sharded_model_unavailable") and "ranks 0, 1" in reason("sharded_model_unavailable")
    assert "has not been measured" in reason("cuda_difference_evidence_only") and "cuda" in reason("cuda_difference_evidence_only")
    assert "callable" in reason("probe_callable_input_not_read")
    assert reason("weights_differ_not_compared") == "none of the 1 probe step was compared: the latest, step 999, weights_differ"
    assert reason("buffers_differ_not_compared") == (
        "none of the 1 probe step was compared: the latest, step 999, buffers_differ: " + ac.BUFFERS_WORDS)
    assert "BatchNorm" in ac.BUFFERS_WORDS and "SyncBatchNorm" in ac.BUFFERS_WORDS
    assert reason("frozen_parameter_not_observed") == (
        "none of the 1 probe step was compared: the latest, step 999, parameters_not_all_observed: the replica"
        " observation the check rests on covered 2 of the 3 parameters of the probed module (left out: frozen.weight), "
        + ac.PARAMETERS_WORDS)
    assert reason("replica_params_subset_not_compared").endswith(
        "covered 2 of the 7 parameters of the probed module (left out: emb.weight, head.weight, head.bias, norm.weight,"
        " norm.bias), " + ac.PARAMETERS_WORDS)


def test_the_reasons_are_tried_in_the_order_written() -> None:
    """`WHYS` is the order `_entry` tries them in, and the docstring's and the README's order: a step that fails all of
    them reads the first, and taking each away in turn shows the next."""
    records = json.loads(json.dumps(CASES["three_ranks_equal"]["records"]))
    for record in records:
        record["replica"]["settings"] = {"deterministic": record["rank"] == 0}
    records[1]["replica_probe"]["device_name"] = "another"
    records[1]["replica_probe"]["input"]["sig"] = "1"
    order = ["device", "settings", "input", "weights_differ", "parameters_not_recorded", "parameters_not_all_observed",
             "buffers_not_recorded", "buffers_differ"]
    records[1]["replica"]["params"]["w"]["sig"] = "1"
    held = records[1]["replica_probe"].pop("parameters")
    del records[1]["replica_probe"]["buffers"]
    seen = []
    fixes = [lambda: records[1]["replica_probe"].update(device_name=None),
             lambda: [r["replica"].update(settings={"deterministic": False}) for r in records],
             lambda: records[1]["replica_probe"]["input"].update(sig=records[0]["replica_probe"]["input"]["sig"]),
             lambda: records[1]["replica"]["params"]["w"].update(sig=records[0]["replica"]["params"]["w"]["sig"]),
             lambda: records[1]["replica_probe"].update(parameters={**held, "count": held["count"] + 1}),
             lambda: records[1]["replica_probe"].update(parameters=held),
             lambda: records[1]["replica_probe"].update(buffers={"sig": "9", "count": 3}),
             lambda: records[1]["replica_probe"].update(buffers=records[0]["replica_probe"]["buffers"])]
    for fix in fixes:
        seen.append(ac.step_entries(records)[0].get("why"))
        fix()
    assert seen == order and ac.step_entries(records)[0]["result"] == "agree"
    assert [w for w in ac.WHYS if w in order] == order
    assert ac.WHYS.index("launch") < ac.WHYS.index("missing") < ac.WHYS.index("device") < ac.WHYS.index("blocks")
    docs = ac.__doc__.replace("\n", " ")
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    readme = readme[readme.index("## Cross-rank activation compare"):readme.index("## Streaming to an ingest server")]
    for text in (docs, readme):
        text = text[text.index("**Peers.**"):text.index("**Difference.**")]
        places = [text.index(f"(`{why}`") for why in ("launch", "missing", "device", "settings", "input",
                                                       "no_replica_observation", "weights_differ",
                                                       "parameters_not_recorded", "parameters_not_all_observed",
                                                       "buffers_not_recorded", "buffers_differ", "blocks")]
        assert places == sorted(places), places


def test_a_rank_set_aside_under_a_launch_its_earlier_attempt_kept() -> None:
    """A rank's later attempt under a launch its earlier attempt named is set aside, never compared: here its rows
    would differ from rank 1's, and nothing is raised."""
    records = list(CASES["three_ranks_equal"]["records"])
    later = json.loads(json.dumps(records[2]))
    later["attempt"] += 900000
    later["replica_probe"]["blocks"]["blocks.0"]["sig"] = "31337"
    found = ac.compare_probes(records + [later])
    assert found["incidents"] == [] and found["set_aside"] == [
        {"rank": 2, "attempt": later["attempt"], "step": 999, "launch": records[2]["replica_probe"]["launch"]}]
    assert found["agree"]["count"] == 1


def test_a_record_without_a_launch_is_not_compared() -> None:
    records = json.loads(json.dumps(CASES["three_ranks_equal"]["records"]))
    records[1]["replica_probe"]["launch"] = None
    entries = ac.step_entries(records)
    launch = records[0]["replica_probe"]["launch"]
    assert [(e["launch"], e["observed"], e["result"], e.get("missing")) for e in entries] == [
        (None, [1], "not_compared", [0, 2]), (launch, [0, 2], "agree", [1])]
    assert entries[0]["why"] == "launch"


def _view(records: list[dict]) -> dict:
    by_rank: dict[int, list] = {}
    for record in records:
        by_rank.setdefault(record["rank"], []).append(record)
    return ev.combine_rank_evidence({rank: ev.build_evidence(own) for rank, own in by_rank.items()},
                                    replica_records=records)


def test_the_local_view_raises_the_first_incident_and_names_the_rank() -> None:
    view = _view(CASES["three_ranks_one_block_differs_rank_named"]["records"])
    [found] = [i for i in view["run_incidents"] if i["kind"] == ac.KIND]
    assert found["class"] == "invariant" and found["attribution"] == {"verdict": "attributed", "outliers": [2]}
    assert view["kind_checks"][ac.KIND]["value"] == "checked" and view["run_state"]["state"] == "unhealthy"
    assert view["activation_across_ranks"]["incidents"][0]["step"] == 999
    summary = ev._all_ranks_summary(view)
    assert "rank 2 stands apart from the others" in summary and "blocks.1" in summary
    assert "the same probe input, with parameters and buffers that hash equal on these ranks" in summary
    assert "Activation compare: 1 of 1 probe steps compared; outputs differ at 1 step (999 to 999), first in blocks.1." in summary


def test_a_batchnorm_run_raises_nothing_and_every_reader_says_why() -> None:
    view = _view(CASES["buffers_differ_not_compared"]["records"])
    assert not [i for i in view["run_incidents"] if i["kind"] == ac.KIND]
    check = view["kind_checks"][ac.KIND]
    assert (check["value"], check["check"]) == ("unavailable", "replica_probe") and "BatchNorm" in check["reason"]
    assert {"state": "degraded", "code": "not_checked", "checks": ["replica_probe"],
            "detail": "not checked: replica_probe"} in view["run_state"]["reasons"]
    assert "buffers_differ: the ranks' buffers differed" in ev._all_ranks_summary(view)
    from tensorquill.compact import compact_evidence

    assert "BatchNorm" in json.dumps(compact_evidence(view))


def test_on_a_gpu_the_run_reads_degraded_and_raises_nothing() -> None:
    view = _view(CASES["cuda_difference_evidence_only"]["records"])
    assert not [i for i in view["run_incidents"] if i["kind"] == ac.KIND]
    check = view["kind_checks"][ac.KIND]
    assert (check["value"], check["check"]) == ("unavailable", "replica_probe") and "has not been measured" in check["reason"]
    # Degraded for it (these files name no last step, so the state itself reads unknown: no step judged).
    assert {"state": "degraded", "code": "not_checked", "checks": ["replica_probe"],
            "detail": "not checked: replica_probe"} in view["run_state"]["reasons"]
    assert "(evidence only: not raised)" in ev._all_ranks_summary(view)


def test_equal_ranks_read_checked_and_healthy() -> None:
    view = _view(CASES["three_ranks_equal"]["records"])
    assert view["kind_checks"][ac.KIND]["value"] == "checked" and view["run_state"]["state"] != "unhealthy"
    assert not [i for i in view["run_incidents"] if i["kind"] == ac.KIND]


def test_records_without_the_compare_leave_the_kind_not_configured_and_no_key() -> None:
    records = [{k: v for k, v in r.items() if k != "replica_probe"} for r in CASES["three_ranks_equal"]["records"]]
    view = _view(records)
    assert view["kind_checks"][ac.KIND]["value"] == "not_configured" and "activation_across_ranks" not in view


def test_an_object_over_the_intake_s_cap_keeps_the_compare_cut_to_a_stub() -> None:
    """The judge's object over the intake's cap is sent without the replica comparison (`Judge._not_made`); the
    activation compare stays, cut to a stub that keeps its counts and first incident, so the kind still reads as it
    was judged."""
    import types

    from tensorquill import judge as jd

    records = CASES["three_ranks_one_block_differs_rank_named"]["records"]
    made = {"duplicate_batches": None, "ranks_compared": [], "replica": {
        "v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [], "covers": {}, "made_with": {},
        "probe": ac.compare_probes(records)}}
    sent = json.loads(jd.Judge._not_made(types.SimpleNamespace(_say=lambda *_: None), "r", made, "its object is too large"))
    assert sent["replica"]["probe"]["incidents"][0]["step"] == 999 and "not_made" in sent["replica"]
    assert ac.kind_check(sent["replica"]["probe"])[0]["value"] == "checked"


def test_numerical_settings_that_differ_where_every_rank_recorded_them_are_not_peers() -> None:
    """The settings a replica observation records (beside the probe record, on the same step) must be equal where
    every compared rank recorded them; a rank that recorded none leaves them out of the comparison."""
    records = json.loads(json.dumps(CASES["three_ranks_one_block_differs_rank_named"]["records"]))
    for record in records:
        record["replica"]["settings"] = {"deterministic": False, "tf32_matmul": False}
    found = ac.compare_probes(records)
    assert found["differ"]["count"] == 1
    assert found["incidents"][0]["numerical_settings"] == {"same": True, "values": records[0]["replica"]["settings"]}
    records[1]["replica"]["settings"] = {"deterministic": True, "tf32_matmul": False}
    assert [(e["result"], e.get("why")) for e in ac.step_entries(records)] == [("not_compared", "settings")]
    assert ac.compare_probes(records)["incidents"] == []
    del records[1]["replica"]["settings"]
    found = ac.compare_probes(records)
    assert found["differ"]["count"] == 1 and "numerical_settings" not in found["incidents"][0]


def _failed(record: dict, error: str = "RuntimeError: boom") -> dict:
    """`record` as a rank whose probe raised writes it: `replica_probe` with the error and no block."""
    probe = record["replica_probe"]
    return {**{k: v for k, v in record.items() if k != "replica_probe"}, "probe": {"error": error},
            "replica_probe": {"v": 1, "launch": probe["launch"], "group": probe["group"], "error": error}}


def test_probes_that_all_failed_read_unavailable_with_why() -> None:
    records = [_failed(r) for r in CASES["three_ranks_equal"]["records"]]
    [entry] = ac.step_entries(records)
    assert (entry["result"], entry["why"], entry["observed"], entry["missing"]) == ("not_compared", "missing", [], [0, 1, 2])
    assert entry["missing_why"] == {str(r): "its probe failed: RuntimeError: boom" for r in (0, 1, 2)}
    check, gap = ac.kind_check(ac.compare_probes(records))
    assert check["value"] == "unavailable" and "rank 0: its probe failed: RuntimeError: boom" in check["reason"]
    assert gap is not None


def test_a_failure_names_the_rank_missing_only_at_its_own_launch() -> None:
    """A rank whose probe failed under another launch at the same step is missing at this one without that why."""
    records = json.loads(json.dumps(CASES["three_ranks_equal"]["records"]))
    other = _failed(records[2])
    other["replica_probe"]["launch"] = "another-launch"
    by_launch = {e["launch"]: e for e in ac.step_entries(records[:2] + [other])}
    mine = by_launch[records[0]["replica_probe"]["launch"]]
    assert mine["missing"] == [2] and "missing_why" not in mine
    assert by_launch["another-launch"]["missing_why"] == {"2": "its probe failed: RuntimeError: boom"}


def _many_blocks(records: list[dict], count: int, differ_on: int | None) -> list[dict]:
    out = json.loads(json.dumps(records))
    for record in out:
        record["replica_probe"]["blocks"] = {
            f"blocks.{i:02d}": {"shape": [2], "dtype": "float32", "sig": str(i + (1000 if record["rank"] == differ_on else 0)),
                                "std": 0.5, "abs_max": 1.0, "nonfinite": 0} for i in range(count)}
    return out


def test_an_incident_names_twenty_blocks_and_counts_them_all() -> None:
    found = ac.compare_probes(_many_blocks(CASES["three_ranks_equal"]["records"], 25, differ_on=2))
    [entry], [incident] = found["differ"]["entries"], found["incidents"]
    assert len(entry["blocks_differ"]) == ac.LISTED == 20 and entry["blocks_differ_total"] == 25
    assert incident["blocks"] == [f"blocks.{i:02d}" for i in range(20)] and incident["blocks_total"] == 25
    assert set(incident["numbers"]) == set(incident["blocks"])
    assert "and 22 more" in ac.describe(incident)


def _steps(records: list[dict], steps) -> list[dict]:
    out = []
    for step in steps:
        for record in json.loads(json.dumps(records)):
            record["step"] = step
            out.append(record)
    return out


def test_the_coverage_lists_the_latest_twenty_steps_not_compared_and_counts_the_rest() -> None:
    check, _ = ac.kind_check(ac.compare_probes(_steps(CASES["input_signature_differs"]["records"], range(25))))
    coverage = check["coverage"]
    assert (coverage["steps"], coverage["compared"], coverage["not_compared_omitted"]) == (25, 0, 5)
    assert [g["step"] for g in coverage["not_compared"]] == list(range(5, 25))


def test_a_block_one_rank_could_not_read_is_left_out_and_none_comparable_is_not_compared() -> None:
    records = json.loads(json.dumps(CASES["three_ranks_equal"]["records"]))
    del records[1]["replica_probe"]["blocks"]["blocks.1"]
    records[1]["replica_probe"]["unread"] = {"blocks.1": "its output holds no floating-point tensor"}
    [entry] = ac.step_entries(records)
    assert entry["result"] == "agree" and entry["blocks_compared"] == 1
    assert entry["blocks_not_compared"] == {"blocks.1": "not read on rank 1"}
    for record in records:
        for row in record["replica_probe"]["blocks"].values():
            row["shape"] = [record["rank"] + 1]
    [entry] = ac.step_entries(records)
    assert (entry["result"], entry["why"]) == ("not_compared", "blocks")


def test_blocks_that_name_different_ranks_give_no_rank() -> None:
    records = json.loads(json.dumps(CASES["three_ranks_equal"]["records"]))
    records[2]["replica_probe"]["blocks"]["blocks.0"]["sig"] = "1"
    records[1]["replica_probe"]["blocks"]["blocks.1"]["sig"] = "2"
    [incident] = ac.compare_probes(records)["incidents"]
    assert incident["attribution"] == {"verdict": "inconclusive", "why": "blocks_disagree", "by_block": {
        "blocks.0": {"verdict": "attributed", "outliers": [2]}, "blocks.1": {"verdict": "attributed", "outliers": [1]}}}
    assert "which rank is wrong is not known (blocks_disagree)" in ac.describe(incident)


# --- the bounds ------------------------------------------------------------------------------------------------------


def test_differing_steps_are_bounded_and_one_run_of_them_is_one_incident() -> None:
    """At 8 ranks and 48 blocks, a rank differing at every one of 2,000 probe steps: one incident (the first step,
    with the last and the count), the first FULL entries, and a result whose size does not depend on the steps."""
    base = []
    for rank in range(8):
        record = json.loads(json.dumps(CASES["three_ranks_equal"]["records"][0]))
        record["rank"] = rank
        for key in ("replica_probe", "replica"):
            record[key]["group"] = list(range(8))
        base.append(record)
    base = _many_blocks(base, 48, differ_on=3)
    sizes = {}
    for count in (10, 2000):
        found = ac.compare_probes(_steps(base, range(count)))
        assert found["differ"]["count"] == count and len(found["differ"]["entries"]) == ac.FULL
        [incident] = found["incidents"]
        assert (incident["step"], incident["last_step"], incident["steps"]) == (0, count - 1, count)
        sizes[count] = len(json.dumps(found))
    assert sizes[2000] - sizes[10] < 40, sizes  # only the step numbers in it grew
    assert sizes[2000] < ac.SECTION_BYTES


def test_incidents_that_alternate_are_kept_to_the_first_twenty_and_counted() -> None:
    records = []
    for step in range(60):
        for record in json.loads(json.dumps(CASES["three_ranks_equal"]["records"])):
            record["step"] = step
            # Rank 1 and rank 2 differ by turns: every step is a new run.
            if record["rank"] == 1 + step % 2:
                record["replica_probe"]["blocks"]["blocks.0"]["sig"] = "1"
            records.append(record)
    found = ac.compare_probes(records)
    assert len(found["incidents"]) == ac.INCIDENTS and found["incidents_total"] == 60
    assert [i["step"] for i in found["incidents"]] == list(range(20))
    # A judge keeps no more of them than it shows, however many steps it let go.
    compare = ac.ProbeCompare()
    for record in records:
        compare.take(record["rank"], [ac.probe_part(record)])
    compare.finalize(lambda rank, launch, step: True)
    assert len(compare.fold.closed) <= ac.INCIDENTS and compare.result() == found


def test_a_result_over_its_cap_is_cut_and_says_so() -> None:
    found = ac.compare_probes(_many_blocks(CASES["three_ranks_equal"]["records"], 25, differ_on=2))
    cut = ac.bounded(found, limit=2000)
    assert cut["cut"]["limit_bytes"] == 2000 and cut["cut"]["lists"]
    assert cut["incidents"][0]["step"] == 999 and cut["differ"]["count"] == 1
    assert ac.kind_check(cut)[0]["value"] == "checked"
    assert ac.bounded(found) is found  # under the cap: as it was


@pytest.mark.parametrize("withheld", [1, 5, 5000])
def test_what_the_readers_say_of_differences_withheld_is_bounded(withheld: int) -> None:
    """Differences withheld for a row not read: the kind's reason, the view's JSON and the compact file stay small at
    1, 5 and 5,000 of them."""
    held = [{"kind": ac.KIND, "step": step, "launch": "L", "group": [0, 1],
             "not_read": [{"rank": 1, "column": "extra_json", "step": step}]} for step in range(withheld)]
    found = {"v": 2, "steps": {"count": withheld, "first": 0, "last": withheld - 1},
             "compared": {"count": withheld, "can_raise": withheld}, "incidents": [],
             "not_raised": held[:ac.NOT_RAISED], "not_raised_steps": {"count": withheld, "first": 0, "last": withheld - 1}}
    words = ac.not_raised_words(found)
    assert len(words) < 1500, len(words)
    if withheld > 1:
        assert words.startswith(f"{withheld} differences in the activations were seen and not raised, from step 0 to"
                                f" step {withheld - 1}".replace(" to step ", " to "))
    view = {"kind_checks": {ac.KIND: {"value": "checked", "enough_history": True, "needs": ac.NEEDS}}}
    unread = {"1": {"extra_json": {"records": withheld, "first_step": 0, "last_step": withheld - 1, "kinds": ["replica_drift"]}}}
    ev._fold_activation(view, found, [], [], replica={"columns_not_read": unread})
    reason = view["kind_checks"][ac.KIND]["reason"]
    assert len(reason) < 2000 and len(json.dumps(view)) < 12_000, (len(reason), len(json.dumps(view)))
    from tensorquill.compact import compact_evidence

    assert len(json.dumps(compact_evidence(view))) < 12_000



def test_the_compare_is_cut_before_the_replica_comparison_is_left_out(monkeypatch) -> None:
    """An object over the intake's cap: the activation compare is cut to its stub first, and the replica comparison
    stays wherever the rest then fits; only past that is the comparison left out."""
    from tensorquill import judge as jd

    probe = ac.compare_probes(_many_blocks(CASES["three_ranks_equal"]["records"], 25, differ_on=2))
    drift = [{"step": 1, "parameters": ["w"], "source": "replica"}]
    made = {"duplicate_batches": None, "ranks_compared": [], "replica": {
        "v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": drift, "probe": probe}}
    whole_size = len(jd._object_body(made))
    monkeypatch.setattr(jd, "INTAKE_CAP", whole_size - 1)
    monkeypatch.setattr(jd, "PROBE_STUB", 1500)
    kept, body, whole = jd._within_cap(made)
    assert whole and kept["replica"]["replica_drift"] == drift and kept["replica"]["probe"]["cut"]["limit_bytes"] == 1500
    assert kept["replica"]["probe"]["incidents"][0]["step"] == 999
    # A comparison within 200 bytes of the cap: the stub does not fit beside it, the line that says the compare was
    # not sent does, and the comparison is kept; the kind reads unavailable with why, and the server's entry is there.
    bare = {**made, "replica": {k: v for k, v in made["replica"].items() if k != "probe"}}
    monkeypatch.setattr(jd, "INTAKE_CAP", len(jd._object_body(bare)) + 200)
    kept, body, whole = jd._within_cap(made)
    assert whole and len(body) <= jd.INTAKE_CAP and kept["replica"]["replica_drift"] == drift
    assert kept["replica"]["probe"] == ac.not_sent(probe) and kept["replica"]["probe"]["not_checked"]["check"] == "replica_probe"
    assert kept["replica"]["probe"]["incidents"] == [{"kind": ac.KIND, "step": 999}]  # the first, still raised
    assert ac.describe(ac.first_incident(kept["replica"]["probe"])).startswith("At step 999 the ranks' activation compare")
    check, gap = ac.kind_check(kept["replica"]["probe"])
    assert check["value"] == "unavailable" and gap["reason"] == (
        "the activation compare's result was not sent: " + ac.NOT_SENT_WORDS["over_cap"])
    # Within 20 bytes: not even that line fits; the compare is left out and the comparison still kept.
    monkeypatch.setattr(jd, "INTAKE_CAP", len(jd._object_body(bare)) + 20)
    kept, body, whole = jd._within_cap(made)
    assert whole and "probe" not in kept["replica"] and kept["replica"]["replica_drift"] == drift
    # Over the cap without the compare: the comparison is left out, and what is handed on keeps the stub.
    monkeypatch.setattr(jd, "INTAKE_CAP", 100)
    kept, body, whole = jd._within_cap(made)
    assert whole is False and kept["replica"]["probe"]["cut"]["limit_bytes"] == 1500


def test_a_cut_result_with_nothing_compared_says_its_reasons_counted() -> None:
    """With nothing compared and the list of the latest steps not compared cut, the reason gives the steps not
    compared counted by why, and says the list was cut: never a step of None."""
    found = {"v": 2, "steps": {"count": 7, "first": 0, "last": 6}, "compared": {"count": 0, "can_raise": 0},
             "not_compared": {"count": 7, "by_why": {"weights_differ": 5, "launch": 2}, "latest": []},
             "cut": {"limit_bytes": 100, "lists": ["not_compared.latest"]}}
    check, gap = ac.kind_check(found)
    assert check["value"] == "unavailable" and "None" not in check["reason"], check
    assert check["reason"] == ("none of the 7 probe steps was compared (launch on 2, weights_differ on 5); the list of"
                               " the latest steps not compared was cut to keep the result within its size")


def test_a_rank_judged_again_that_gives_a_final_step_otherwise_spoils_the_compare() -> None:
    """A rank judged again gives its parts again: the same ones for a step already folded leave the compare as it was;
    another one sets `spoiled`, and the judge then makes the compare again from every rank's parts."""
    records = CASES["three_ranks_equal"]["records"]
    parts = {r["rank"]: ac.probe_part(r) for r in records}
    for changed in (False, True):
        compare = ac.ProbeCompare()
        for rank, part in parts.items():
            compare.take(rank, [part])
        compare.finalize(lambda rank, launch, step: True)
        assert not compare.cells and compare.result()["agree"]["count"] == 1
        compare.forget(2)
        again = json.loads(json.dumps(parts[2]))
        if changed:
            again["probe"]["blocks"]["blocks.0"]["sig"] = "31337"
        compare.take(2, [again])
        compare.settle()
        assert compare.spoiled is changed
        assert compare.result()["agree"]["count"] == 1
    late = ac.ProbeCompare()
    for rank, part in parts.items():
        if rank != 2:
            late.take(rank, [part])
    late.finalize(lambda rank, launch, step: True)  # rank 2 thought past the step
    late.take(2, [parts[2]])  # and then it comes: the folded step was judged without it
    assert late.spoiled


def _no_launch(part: dict, attempt: int) -> dict:
    out = json.loads(json.dumps(part))
    out["probe"].pop("launch", None)
    out["attempt"] = attempt
    return out


@pytest.mark.parametrize("shape", ["a probe that failed", "no launch, two attempts at the step"])
def test_a_rank_judged_again_that_gives_the_same_parts_never_spoils_the_compare(shape) -> None:
    """A step is told by what was given it, the same way when it is final and when the rank gives it again: a probe
    that failed by its reason, step and launch (all a cell keeps of it), and a rank that gives one step twice (two
    attempts under no launch) by its last part, as the cell keeps it. The same parts again leave the compare as it
    was; a changed one spoils it."""
    records = CASES["three_ranks_equal"]["records"]
    parts = {r["rank"]: ac.probe_part(r) for r in records}
    if shape == "a probe that failed":
        failed = json.loads(json.dumps(parts[2]))
        failed["probe"] = {"group": failed["probe"]["group"], "launch": failed["probe"]["launch"], "error": "boom"}
        given = {0: [parts[0]], 1: [parts[1]], 2: [failed]}
        changed = json.loads(json.dumps(failed))
        changed["probe"]["error"] = "another reason"
    else:
        given = {rank: [_no_launch(part, 1)] for rank, part in parts.items()}
        second = _no_launch(parts[2], 2)
        second["probe"]["blocks"]["blocks.0"]["sig"] = "31337"  # attempt 1's output at the step, replaced by attempt 2's
        given[2] = [_no_launch(parts[2], 1), second]
        changed = json.loads(json.dumps(second))
        changed["probe"]["blocks"]["blocks.0"]["sig"] = "4242"
    for change in (False, True):
        compare = ac.ProbeCompare()
        for rank, own in given.items():
            compare.take(rank, own)
        compare.finalize(lambda rank, launch, step: True)
        assert not compare.cells
        before = compare.result()
        compare.forget(2)
        compare.take(2, given[2][:-1] + [changed] if change else given[2])
        compare.settle()
        assert compare.spoiled is change, shape
        assert compare.result() == before


@pytest.mark.parametrize("group", [[[0], [1], [2]], [0, "1", 2], [{"rank": 0}, 1, 2], ["0", "1", "2"], [True, 1, 2]],
                         ids=["unhashable", "mixed", "mapping", "text", "bool"])
def test_a_group_whose_members_are_not_ranks_is_read_as_no_group(group: list) -> None:
    """Audit B-12 (Dec 6, 2026): a `replica_probe.group` with unhashable members raised TypeError (unhashable type) out
    of `compare_probes` and `ProbeCompare`, and one of mixed types beside the other ranks' group raised it from the
    sort of the steps. A group whose members are not all ranks (integers, not bools) is read as a group that is not a
    list already is, as none: the rank's step is counted not compared (`one_rank`), never passed over."""
    records = json.loads(json.dumps(CASES["three_ranks_equal"]["records"]))
    records[1]["replica_probe"]["group"] = group
    compare = ac.ProbeCompare()
    for record in records:
        compare.take(record["rank"], [ac.probe_part(record)])
    compare.finalize(lambda rank, launch, step: False)
    for found in (ac.compare_probes(records), compare.result()):
        assert found["steps"]["count"] == 2 and found["compared"]["count"] == 1
        assert found["not_compared"]["by_why"] == {"one_rank": 1}
        assert found["not_compared"]["latest"][0]["group"] == [] and found["not_compared"]["latest"][0]["observed"] == [1]


def test_a_result_cut_to_its_first_incident_keeps_the_count_of_incidents_and_of_differences_withheld() -> None:
    """Audit B-17 (Dec 6, 2026): `bounded` cut three incidents to the first with no `incidents_total`, and cut the list of
    four differences withheld (`not_raised`) to none, after which `not_raised_words` said nothing, as for a run that
    withheld none. The cut keeps the total, and the words give the count and steps and say the list was cut."""
    pad = "x" * 400
    incidents = [{"kind": ac.KIND, "step": step, "last_step": step, "steps": 1, "launch": "L", "group": [0, 1],
                  "blocks": ["b"], "blocks_total": 1, "numbers": {"pad": pad}} for step in (3, 5, 7)]
    held = [{"kind": ac.KIND, "step": step, "launch": "L", "group": [0, 1],
             "not_read": [{"rank": 1, "column": "extra_json", "step": step}], "pad": pad} for step in (10, 11, 12, 13)]
    found = {"v": 2, "steps": {"count": 7, "first": 3, "last": 13}, "compared": {"count": 7, "can_raise": 7},
             "incidents": incidents, "not_raised": held, "not_raised_steps": {"count": 4, "first": 10, "last": 13}}
    assert "4 differences in the activations were seen and not raised" in ac.not_raised_words(found)
    cut = ac.bounded(found, limit=600)
    assert cut["cut"]["lists"] == ["not_raised", "incidents"]
    assert [i["step"] for i in cut["incidents"]] == [3] and cut["incidents_total"] == 3
    assert ac.not_raised_words(cut) == ("4 differences in the activations were seen and not raised, from step 10 to 13;"
                                        " the list of them was cut to keep the result within its size")
    view = {"kind_checks": {ac.KIND: {"value": "checked", "enough_history": True, "needs": ac.NEEDS}}}
    unread = {"1": {"extra_json": {"records": 4, "first_step": 10, "last_step": 13, "kinds": ["replica_drift"]}}}
    ev._fold_activation(view, cut, [], [], replica={"columns_not_read": unread})
    assert view["activation_not_raised"] == ac.not_raised_words(cut) and view["kind_checks"][ac.KIND]["not_raised"] == []
    one = {**found, "incidents": incidents[:1], "not_raised": held[:1], "not_raised_steps": {"count": 1, "first": 10, "last": 10}}
    cut = ac.bounded(one, limit=300)
    assert "incidents_total" not in cut  # one incident listed of one, as `_Fold.result` writes it
    assert ac.not_raised_words(cut) == ("1 difference in the activations was seen and not raised, from step 10 to 10;"
                                        " the list of them was cut to keep the result within its size")
