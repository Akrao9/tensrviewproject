"""Whole-parameter norms from the slices each rank of a sharded model records (`evidence_whole`), on built records.

Every row here builds its records by hand, so it needs neither torch.distributed nor pyarrow nor the server binary, and
runs on every floor. The expected values are worked by hand: a whole parameter's norm is the root of the sum of its
slices' squares, so slices of 3 and 4 make 5.

Deliberate breaks, each made on the code of Dec 16, 2026 and taken out again, run on the five `test_whole_norms*.py`
files and `test_capture_stopped_every_reader.py` (macOS, CPU, PyTorch 2.15.0, Python 3.12); those of the label and
the judge are in `test_whole_norms_label.py` and `test_whole_norms_judge.py`:

- a plain sum in place of the root of the sum of squares (`_combine` and `_group_total`), 22 fail: here the
  root-of-squares test, the no-gradient test, the hybrid-mesh test, four rows of the missing-rank test (stopped, not
  yet, ended, grads not read), the different-starts, not-combined, weight-norms and both judge's-block tests; in
  `test_whole_norms_judge.py` the cross-rank object and both resume tests; in `test_whole_norms_ranks.py` the two-rank
  and the hybrid tests; the server test; and the four whole-norms rows of the capture-stopped matrix;
- combining with a rank missing (an absent rank taken as an empty slice, and any rank without a value counted 0), 20
  fail: here the empty-slice test, the no-gradient test, all five rows of the missing-rank test, the different-starts,
  records-before-the-label and unread-label tests and two judge's-block tests (the rank behind, the rank with no
  records); in `test_whole_norms_judge.py` the cross-rank object test; in `test_whole_norms_ranks.py` the missing-rank
  and partly-written-line tests; the server test; and the four whole-norms rows of the capture-stopped matrix.
"""

from __future__ import annotations

import math

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_whole

LAUNCH = "a" * 32
LATER = "b" * 32


def label(params, launch=LAUNCH, not_combined=None):
    out = {"v": 1, "launch": launch, "params": params}
    if not_combined:
        out["not_combined"] = not_combined
    return out


def two_ranks(steps=range(3), grads=None, weights=None, launch=LAUNCH, extra=None):
    """Rank 0 and rank 1 each hold a slice of `w` (8 and 4 of 12 elements) and the whole of `b` (not sharded)."""
    params = {0: {"w": {"local": 8, "whole": 12, "ranks": [0, 1]}}, 1: {"w": {"local": 4, "whole": 12, "ranks": [0, 1]}}}
    grads = grads or {0: {"w": 3.0, "b": 2.0}, 1: {"w": 4.0, "b": 2.0}}
    out = {}
    for rank in (0, 1):
        rows = []
        for i, step in enumerate(steps):
            norms = dict(grads[rank])
            record = {"schema_version": 1, "run_id": "r", "rank": rank, "attempt": 100 + rank, "step": step,
                      "grad_norms": norms, "grad_norm": math.sqrt(sum(v * v for v in norms.values()))}
            if weights and rank in weights.get(step, {}):
                record["weight_norms"] = dict(weights[step][rank])
            if i == 0:
                record["slices"] = label(params[rank], launch)
            record.update((extra or {}).get((rank, step), {}))
            rows.append(record)
        out[rank] = rows
    return out


def whole(found, step, group=(0, 1)):
    entry = next(e for e in found["steps"] if e["step"] == step)
    return entry, next((g for g in entry["groups"] if g["ranks"] == list(group)), None)


def test_two_slices_combine_by_the_root_of_the_sum_of_their_squares():
    found = ev.whole_series(two_ranks())
    entry, group = whole(found, 1)
    assert entry["launch"] == LAUNCH and entry["not_checked"] == []
    assert group["params"]["w"]["grad_norm"] == {"whole": 5.0, "by_rank": {"0": 3.0, "1": 4.0}, "slice": True}
    # The total: w's whole value and b, which is not sharded, taken once (from rank 0): sqrt(25 + 4).
    assert group["grad_norm"]["whole"] == pytest.approx(math.sqrt(29))
    assert set(group["grad_norm"]["by_rank"]) == {"0", "1"}


def test_an_empty_slice_counts_zero_and_one_with_elements_and_no_value_is_not_checked():
    # FSDP2 gives a parameter of one row over two ranks a slice of one row and an empty one; capture writes no
    # gradient norm for the empty slice (no element to read).
    records = two_ranks()
    records[0][0]["slices"]["params"]["t"] = {"local": 1, "whole": 1, "ranks": [0, 1]}
    records[1][0]["slices"]["params"]["t"] = {"local": 0, "whole": 1, "ranks": [0, 1]}
    for row in records[0]:
        row["grad_norms"]["t"] = 7.0
    _, group = whole(ev.whole_series(records), 0)
    assert group["params"]["t"]["grad_norm"] == {"whole": 7.0, "by_rank": {"0": 7.0, "1": 0.0}, "slice": True}
    records[0][0]["slices"]["params"]["t"]["local"] = 0
    records[1][0]["slices"]["params"]["t"]["local"] = 1
    entry, group = whole(ev.whole_series(records), 0)
    assert "t" not in group["params"] and "grad_norm" not in group
    unread = [e for e in entry["not_checked"] if e["why"] == "grads_not_read"]
    assert [(e["ranks"], e["parameters"]) for e in unread] == [([1], ["t"])]
    assert any(e["why"] == "total_not_combined" for e in entry["not_checked"])


def test_a_parameter_with_no_gradient_on_any_rank_is_left_out_as_a_run_on_one_rank_leaves_it_out():
    records = two_ranks()
    records[0][0]["slices"]["params"]["frozen"] = {"local": 2, "whole": 3, "ranks": [0, 1]}
    records[1][0]["slices"]["params"]["frozen"] = {"local": 1, "whole": 3, "ranks": [0, 1]}
    entry, group = whole(ev.whole_series(records), 0)
    assert entry["not_checked"] == [] and "frozen" not in group["params"]
    assert group["grad_norm"]["whole"] == pytest.approx(math.sqrt(29))


def hybrid():
    """Four ranks in two replica groups ({0, 1} and {2, 3}), `w` sharded within each: rank r holds 6 of 12 elements.
    Replica group 0's slices are 3 and 4 (whole 5), group 1's 6 and 8 (whole 10)."""
    values = {0: 3.0, 1: 4.0, 2: 6.0, 3: 8.0}
    out = {}
    for rank, value in values.items():
        group = [0, 1] if rank < 2 else [2, 3]
        out[rank] = [{"run_id": "r", "rank": rank, "attempt": 7 + rank, "step": 0, "grad_norms": {"w": value},
                      "grad_norm": value, "slices": label({"w": {"local": 6, "whole": 12, "ranks": group}})}]
    return out


def test_on_a_hybrid_mesh_each_replica_group_is_combined_along_its_shard_axis_and_never_summed_over_replicas():
    entry = ev.whole_series(hybrid())["steps"][0]
    assert entry["not_checked"] == []
    found = {tuple(g["ranks"]): g["params"]["w"]["grad_norm"]["whole"] for g in entry["groups"]}
    assert found == {(0, 1): 5.0, (2, 3): 10.0}
    assert {tuple(g["ranks"]): g["grad_norm"]["whole"] for g in entry["groups"]} == {(0, 1): 5.0, (2, 3): 10.0}


def test_slices_whose_counts_do_not_add_up_to_the_whole_are_never_combined():
    records = hybrid()
    for rank in (0, 1, 2, 3):
        records[rank][0]["slices"]["params"]["w"]["ranks"] = [0, 1, 2, 3]  # a label that names replicas as shards
    entry = ev.whole_series(records)["steps"][0]
    assert entry["groups"][0]["params"] == {} and "grad_norm" not in entry["groups"][0]
    assert [e["why"] for e in entry["not_checked"]] == ["elements_differ", "total_not_combined"]


@pytest.mark.parametrize("case", ["no file", "stopped", "not yet", "ended", "grads not read"])
def test_a_missing_rank_leaves_the_whole_value_not_checked_with_the_rank_named(case):
    records = two_ranks(steps=range(10))
    stops, ended = {}, ()
    if case == "no file":
        del records[1]
    elif case in ("stopped", "not yet", "ended"):
        records[1] = records[1][:7]  # rank 1 wrote steps 0 to 6
        stops = {1: 7} if case == "stopped" else {}
        ended = (1,) if case == "ended" else ()
    else:
        del records[1][8]["grad_norms"]["w"]
        records[1][8]["grads_not_read"] = {"w": "made unreadable by the test"}
    found = ev.whole_series(records, stops=stops, ended=ended)
    expected = {"no file": "no_records", "stopped": "capture_stopped", "not yet": "not_yet", "ended": "no_record",
                "grads not read": "grads_not_read"}[case]
    for entry in found["steps"]:
        group = entry["groups"][0]
        gap = [e for e in entry["not_checked"] if e["why"] == expected]
        if case == "no file" or (case != "grads not read" and entry["step"] >= 7) or (
                case == "grads not read" and entry["step"] == 8):
            assert gap and gap[0]["ranks"] == [1], entry
            assert "w" not in group["params"] and "grad_norm" not in group, entry
            assert expected in ("no_records", "grads_not_read") or "rank 1" in gap[0]["reason"]
        else:
            assert entry["not_checked"] == [] and group["params"]["w"]["grad_norm"]["whole"] == 5.0
    if case == "stopped":
        assert next(e for e in found["steps"] if e["step"] == 9)["not_checked"][0]["from_step"] == 7
    if case == "not yet":
        assert next(e for e in found["steps"] if e["step"] == 9)["not_checked"][0]["through_step"] == 6


def test_slices_of_different_starts_are_never_combined_and_each_start_is_combined_within_itself():
    """Rank 1 starts again alone (a new launch) at step 5, while rank 0 goes on in the first start; then the world
    grows to three ranks in a third start, whose slices are combined among its own ranks."""
    records = two_ranks(steps=range(8))
    again = two_ranks(steps=range(5, 8), launch=LATER)[1]
    for row in again:
        row["attempt"] = 900
    records[1] = records[1][:5] + again
    found = ev.whole_series(records, ended=(0, 1))
    first = [e for e in found["steps"] if e["launch"] == LAUNCH]
    assert [e["step"] for e in first if "w" in e["groups"][0]["params"]] == [0, 1, 2, 3, 4]
    assert all(e["not_checked"][0]["why"] == "no_record" for e in first if e["step"] >= 5)
    later = [e for e in found["steps"] if e["launch"] == LATER]
    assert later and all(e["not_checked"][0]["why"] == "other_launch" and e["not_checked"][0]["ranks"] == [0]
                         for e in later)
    three = {rank: [{"run_id": "r", "rank": rank, "attempt": 2000 + rank, "step": 20, "grad_norms": {"w": 2.0},
                     "grad_norm": 2.0, "slices": label({"w": {"local": 4, "whole": 12, "ranks": [0, 1, 2]}}, "c" * 32)}]
             for rank in (0, 1, 2)}
    merged = {rank: [*records.get(rank, []), *three[rank]] for rank in (0, 1, 2)}
    entry = [e for e in ev.whole_series(merged, ended=(0, 1, 2))["steps"] if e["launch"] == "c" * 32][0]
    assert entry["not_checked"] == [] and entry["groups"][0]["params"]["w"]["grad_norm"]["whole"] == pytest.approx(
        math.sqrt(12))


def test_records_of_two_run_ids_are_refused():
    records = two_ranks()
    for row in records[1]:
        row["run_id"] = "other"
    with pytest.raises(ValueError, match="more than one run"):
        ev.whole_series(records)


def test_records_written_before_the_label_are_read_as_today_and_not_combined_with_that_reason():
    records = two_ranks()
    for rows in records.values():
        rows[0].pop("slices")
    found = ev.whole_series(records)
    assert found["steps"] == [] and [e["why"] for e in found["not_checked"]] == ["not_labelled"]
    assert "written before TensorQuill labelled slices" in found["not_checked"][0]["reason"]
    mixed = two_ranks(steps=range(4))
    older = two_ranks(steps=range(2))[1]
    for row in older:
        row.pop("slices", None)
        row["attempt"] = 1
    mixed[1] = older + two_ranks(steps=range(2, 4))[1]
    found = ev.whole_series(mixed)
    assert [(e["why"], e["ranks"], e["first_step"], e["last_step"]) for e in found["not_checked"]] == [
        ("not_labelled", [1], 0, 1)]


def test_a_parameter_the_label_does_not_combine_is_named_with_its_reason_and_keeps_the_total_out():
    records = two_ranks()
    for rows in records.values():
        rows[0]["slices"]["not_combined"] = {"flat": "FSDP1 flattens the parameters into one; its pieces are not combined"}
    found = ev.whole_series(records)
    assert found["not_combined"] == {"flat": "FSDP1 flattens the parameters into one; its pieces are not combined"}
    entry, group = whole(found, 0)
    assert group["params"]["w"]["grad_norm"]["whole"] == 5.0 and "grad_norm" not in group
    assert [e["why"] for e in entry["not_checked"]] == ["total_not_combined"]


def test_a_total_without_its_parameters_norms_is_not_checked_never_combined_from_the_ranks_totals():
    records = two_ranks()
    for rows in records.values():
        for row in rows:
            del row["grad_norms"]
            row["grad_norm"] = 5.0
    entry, group = whole(ev.whole_series(records), 0)
    assert "grad_norm" not in group
    assert entry["not_checked"][0]["why"] == "total_not_combined"
    assert "without its parameters' norms" in entry["not_checked"][0]["reason"]


def test_weight_norms_combine_only_where_every_rank_of_the_group_ran_the_weight_check():
    weights = {0: {0: {"w": 6.0, "b": 1.0}, 1: {"w": 8.0, "b": 1.0}}, 2: {0: {"w": 6.0, "b": 1.0}}}
    found = ev.whole_series(two_ranks(weights=weights))
    _, group = whole(found, 0)
    assert group["params"]["w"]["weight_norm"] == {"whole": 10.0, "by_rank": {"0": 6.0, "1": 8.0}, "slice": True}
    entry, group = whole(found, 2)
    assert "weight_norm" not in group["params"]["w"]
    assert [(e["why"], e["ranks"]) for e in entry["not_checked"]] == [("weight_check_partial", [1])]


def held(records):
    out = {}
    for rank, rows in records.items():
        out[rank] = ev.RankSlices(rank)
        out[rank].feed(rows)
    return out


def test_the_judges_block_gives_the_newest_step_every_rank_of_a_group_wrote_and_names_a_rank_behind():
    records = two_ranks(steps=range(10))
    records[1] = records[1][:7]
    block = ev.newest_whole(held(records))
    assert block["v"] == 1 and block["launch"] == LAUNCH
    group = block["groups"][0]
    assert group["ranks"] == [0, 1] and group["step"] == 6
    assert group["params"]["w"]["grad_norm"]["whole"] == 5.0 and group["grad_norm"]["whole"] == pytest.approx(math.sqrt(29))
    assert [(e["why"], e["ranks"], e["step"], e["through_step"]) for e in block["not_checked"]] == [("not_yet", [1], 9, 6)]
    stopped = ev.newest_whole(held(records), stops={1: 7})
    assert [(e["why"], e["from_step"]) for e in stopped["not_checked"]] == [("capture_stopped", 7)]


def test_the_judges_block_has_no_whole_value_while_a_rank_the_label_names_has_no_records():
    records = two_ranks()
    del records[1]
    block = ev.newest_whole(held(records))
    assert block["groups"] == [{"ranks": [0, 1], "step": None, "params": {}}]
    assert [(e["why"], e["ranks"]) for e in block["not_checked"]] == [("no_records", [1])]


def test_the_judge_holds_a_bounded_window_of_each_rank_and_its_block_of_the_newest_start():
    records = two_ranks(steps=range(evidence_whole.STEPS_HELD + 50))
    slices = held(records)
    assert all(len(s.rows) == evidence_whole.STEPS_HELD for s in slices.values())
    later = two_ranks(steps=range(500, 503), launch=LATER)
    for rank, rows in later.items():
        for row in rows:
            row["attempt"] = 5000 + rank
        slices[rank].feed(rows)
    block = ev.newest_whole(slices)
    assert block["launch"] == LATER and block["groups"][0]["step"] == 502


def test_the_judges_block_lists_weight_norms_at_the_newest_weight_check_every_rank_ran():
    weights = {1: {0: {"w": 6.0, "b": 1.0}, 1: {"w": 8.0, "b": 1.0}}}
    block = ev.newest_whole(held(two_ranks(weights=weights)))
    assert block["groups"][0]["weights"] == {"step": 1, "params": {"w": {"whole": 10.0, "by_rank": {"0": 6.0, "1": 8.0},
                                                                           "slice": True}}}


def test_the_judges_block_says_nothing_for_records_with_no_label():
    records = two_ranks()
    for rows in records.values():
        rows[0].pop("slices")
    assert ev.newest_whole(held(records)) is None


def test_one_ranks_evidence_says_its_norms_are_slices_and_its_report_carries_it():
    from tensorquill import judge as jd

    records = two_ranks()[1]
    evidence = ev.build_evidence(records)
    block = evidence["slices"]
    assert block["parameters"] == 1 and block["ranks"] == [0, 1]
    assert "over this rank's slice" in block["words"] and "whole_norms" in block["words"]
    judge = ev.RankJudge()
    judge.feed(records)
    assert judge.evidence()["slices"] == block
    report = jd.report_from_evidence(evidence, attempt=101, last_step=2, steps=3)
    assert report["slices"] == block
    assert "Slices: " + block["words"] in ev.incident_summary(evidence)
    plain = two_ranks()[1]
    plain[0].pop("slices")
    assert "slices" not in ev.build_evidence(plain)


def test_a_label_the_stores_reader_could_not_read_is_said_as_that_and_not_as_records_written_before_it():
    """The label travels in extra_json; where the store's reader could not read that column on a record of an
    attempt that has no label, the attempt is not combined, and the reason is the column, not the age of the records."""
    from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

    records = two_ranks()
    records[1][0].pop("slices")
    records[1][0][COLUMNS_NOT_READ] = ColumnsNotRead(extra_json="the text is not JSON")
    found = ev.whole_series(records)
    (entry,) = found["not_checked"]
    assert (entry["why"], entry["ranks"]) == ("label_not_read", [1]) and "extra_json" in entry["reason"]
    held = {}
    for rank in (0, 1):
        held[rank] = evidence_whole.RankSlices(rank)
        held[rank].feed(records[rank])
    assert [e["why"] for e in evidence_whole.newest_whole(held)["not_checked"] if e["ranks"] == [1]][-1] == "label_not_read"
