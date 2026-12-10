"""`routing_entropy_collapse`: a router's token entropy (`init(token_entropy=True)`) judged from one rank's records.

Held here, each by a test that fails when the sentence is broken:

- the shared cases (`fixtures/token_entropy/cases.json`, written by hand from the rule by `make_cases.py`), through
  `build_evidence` and through a `RankJudge` fed a record at a time;
- the share is the mean over ln(n_experts), n_experts being the router's size in the run;
- a record is flagged at or below half the baseline, three in a row raise the incident at the first, flagged records
  stay out of the baseline, the baseline is the median of at most fifty records, and a new attempt starts it again;
- a record that carries token entropy for other routers and not this one breaks its run; one with none at all
  does not;
- what could not be judged is named under `not_checked` (`token_entropy`): a router the capture refused, a router of
  no known size, an entry that is not a finite mean; with some router read the kind stays `checked`, with none it
  is `unavailable`, and the run is `degraded` either way;
- a stored `extra_json` that could not be read takes the kind out on that record (`COLUMN_KINDS`);
- the incident's words, and the all-ranks view's check;
- the thresholds are first values: on healthy CPU toys the share never came near half its baseline, and a seeded
  collapse of a toy router's logits is raised at the step it was planted (`test_a_seeded_collapse_...`).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev

CASES = json.loads((Path(__file__).parent / "fixtures" / "token_entropy" / "cases.json").read_text(encoding="utf-8"))
KIND = "routing_entropy_collapse"


def _close(got, want, path="") -> list[str]:
    """Where two JSON values differ, numbers to 1e-12."""
    if isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return [] if math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-12) else [f"{path}: {got!r} != {want!r}"]
    if isinstance(want, dict) and isinstance(got, dict):
        out = [f"{path}: keys differ by {sorted(set(got) ^ set(want))}"] if set(got) != set(want) else []
        return out + [d for key in set(got) & set(want) for d in _close(got[key], want[key], f"{path}.{key}")]
    if isinstance(want, list) and isinstance(got, list):
        if len(got) != len(want):
            return [f"{path}: {len(got)} items != {len(want)}"]
        return [d for i, (a, b) in enumerate(zip(got, want)) for d in _close(a, b, f"{path}[{i}]")]
    return [] if got == want else [f"{path}: {got!r} != {want!r}"]


def _judged(evidence: dict) -> dict:
    """What a case's `expected` holds, from an evidence."""
    check = evidence["kind_checks"][KIND]
    entries = [n for n in evidence.get("not_checked", []) if n.get("check") == ev.ENTROPY_CHECK]
    return {
        "incidents": [i for i in evidence["incidents"] if i["kind"] == KIND],
        "check": {"value": check["value"], "records": check["records"], "enough_history": check["enough_history"]},
        "not_checked": entries[0] if entries else None,
    }


def _record(step: int, shares: dict[str, float | None], attempt: int = 1, sizes: dict[str, int] | None = None,
            **more) -> dict:
    sizes = sizes or {name: 8 for name in shares}
    out = {"schema_version": 1, "run_id": "re", "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
           "lr": [1e-3], "moe": {name: [100] * size for name, size in sizes.items()},
           "moe_top_k": {name: 2 for name in sizes}, **more}
    entropy = {name: {"mean": share * math.log(sizes.get(name, 8)), "tokens": 400}
               for name, share in shares.items() if share is not None}
    if entropy:
        out["token_entropy"] = entropy
    return out


def _run(shares: list[float | None], name: str = "r", attempts: list[int] | None = None, size: int = 8) -> list[dict]:
    return [_record(step, {name: share}, attempt=(attempts[step] if attempts else 1), sizes={name: size})
            for step, share in enumerate(shares)]


def _incidents(records: list[dict]) -> list[dict]:
    return [i for i in tensorquill.build_evidence(records)["incidents"] if i["kind"] == KIND]


# --- the shared cases ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_shared_case_gives_what_the_rule_says(name):
    case = CASES[name]
    assert _close(_judged(tensorquill.build_evidence(case["records"])), case["expected"], name) == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_shared_case_fed_a_record_at_a_time_gives_the_same(name):
    records = CASES[name]["records"]
    judge = ev.RankJudge()
    for end, record in enumerate(records, 1):
        if judge.feed([copy.deepcopy(record)]) == "start_over":  # a router grew (a whole-run fact): as a caller does
            judge = ev.RankJudge()
            assert judge.feed(copy.deepcopy(records[:end])) == "ok"
    assert _close(_judged(judge.evidence()), CASES[name]["expected"], name) == []


def test_the_shared_cases_are_the_ones_named_and_their_generator_wrote_them():
    import runpy

    made = runpy.run_path(str(Path(__file__).parent / "fixtures" / "token_entropy" / "make_cases.py"))["CASES"]
    assert json.loads(json.dumps(made)) == CASES
    assert sorted(CASES) == sorted([
        "entropy_steady_router_quiet", "entropy_collapse_sustained_three", "entropy_collapse_two_records_not_raised",
        "entropy_short_history_not_enough", "entropy_uniform_router_quiet", "entropy_one_expert_refused",
        "entropy_indices_router_logits_first_read", "entropy_indices_router_no_logits_refused",
        "entropy_routing_map_refused", "entropy_logits_function_found_none_refused", "entropy_probabilities_refused",
        "entropy_sigmoid_scores_refused", "entropy_field_absent_not_configured",
        "entropy_new_attempt_baseline", "entropy_flagged_kept_out_of_baseline", "entropy_negative_mean_not_judged",
        "entropy_mean_above_log_n_not_judged", "entropy_nan_and_infinite_means_not_judged",
        "entropy_one_expert_in_the_counts", "entropy_size_changes_mid_run", "entropy_router_never_called",
        "entropy_router_called_on_no_token", "entropy_a_step_read_from_no_token_does_not_break_the_run",
        "entropy_a_gap_of_ten_recorded_steps_keeps_the_run", "entropy_a_gap_of_eleven_recorded_steps_breaks_the_run",
        "entropy_other_routers_do_not_change_the_run", "entropy_held_forwards_only"])


# --- the rule, sentence by sentence --------------------------------------------------------------------


def test_the_share_is_the_mean_over_the_log_of_the_routers_size():
    # The same mean is 0.8 of ln(8) and 0.6 of ln(16): sixteen experts give a smaller share for the same entropy.
    mean = 0.8 * math.log(8)
    records = [_record(s, {}, sizes={"r": 16}) for s in range(13)]
    for step, record in enumerate(records):
        record["token_entropy"] = {"r": {"mean": mean if step < 10 else 0.25 * math.log(16), "tokens": 400}}
    found = _incidents(records)
    assert len(found) == 1 and found[0]["n_experts"] == 16
    assert math.isclose(found[0]["baseline"], mean / math.log(16), rel_tol=1e-12)
    assert math.isclose(found[0]["share"], 0.25, rel_tol=1e-12)


def test_half_the_baseline_is_flagged_and_just_above_it_is_not():
    assert [i["ratio"] for i in _incidents(_run([0.8] * 10 + [0.4] * 3))] == [0.5]
    assert _incidents(_run([0.8] * 10 + [0.4000001] * 3)) == []


def test_three_in_a_row_are_raised_at_the_first_and_confirmed_at_the_third():
    found = _incidents(_run([0.8] * 10 + [0.3] * 5))
    assert [(i["step"], i["confirmed_step"], i["consecutive"]) for i in found] == [(10, 12, 3)]
    # Two, a record back at the baseline, and two more: never three in a row.
    assert _incidents(_run([0.8] * 10 + [0.3, 0.3, 0.8, 0.3, 0.3])) == []


def test_the_baseline_is_the_median_of_at_most_the_last_fifty_records_not_flagged():
    # Fifty records at 0.4, then fifty at 0.9: the baseline is then the last fifty, all 0.9, and 0.44 is flagged.
    # A baseline of more than fifty (the hundred, median 0.65) would not flag it (0.44 > 0.325).
    found = _incidents(_run([0.4] * 50 + [0.9] * 50 + [0.44] * 3))
    assert [(i["step"], i["baseline"], i["baseline_records"]) for i in found] == [(100, 0.9, 50)]


def test_a_new_attempt_starts_every_routers_baseline_again():
    shares = [0.8] * 12 + [0.3] * 3
    assert len(_incidents(_run(shares))) == 1
    assert _incidents(_run(shares, attempts=[1] * 12 + [2] * 3)) == []
    # And the new attempt's own baseline is judged against: ten records at 0.8 in it, then three at 0.3.
    found = _incidents(_run(shares + [0.8] * 10 + [0.3] * 3, attempts=[1] * 12 + [2] * 16))
    assert [(i["step"], i["baseline_records"]) for i in found] == [(25, 13)]


def test_the_run_is_the_routers_own_judged_records_whatever_other_routers_did():
    """Three flagged records in a row among the router's own judged records: a step on which it is absent, beside
    another router judged or alone, does not break the run; more than ENTROPY_GAP recorded steps between two flagged
    records do, the same either way."""
    base = [_record(s, {"a": 0.8, "b": 0.8}) for s in range(10)]
    low = lambda step: _record(step, {"a": 0.3, "b": 0.8})  # noqa: E731
    for other in (True, False):
        def absent(step):
            return _record(step, {"b": 0.8} if other else {}, sizes={"a": 8, "b": 8})

        kept = base + [low(10), absent(11), low(12), low(13)]
        assert [(i["router"], i["step"], i["confirmed_step"]) for i in _incidents(kept)] == [("a", 10, 13)], other
        far = base + [low(10), low(11)] + [absent(12 + i) for i in range(ev.ENTROPY_GAP + 1)] + [low(23)]
        assert _incidents(far) == [], other
        near = base + [low(10), low(11)] + [absent(12 + i) for i in range(ev.ENTROPY_GAP)] + [low(22)]
        assert [i["confirmed_step"] for i in _incidents(near)] == [22], other

def test_one_incident_names_every_router_confirmed_on_the_same_record():
    names = [f"r{n:02}" for n in range(25)]
    records = [_record(s, {n: 0.8 for n in names}) for s in range(10)]
    records += [_record(10 + s, {n: 0.3 for n in names}) for s in range(3)]
    found = _incidents(records)
    assert len(found) == 1 and found[0]["router"] == "r00" and found[0]["routers_total"] == 25
    assert [r["router"] for r in found[0]["routers"]] == names[:ev.ENTROPY_ROUTERS]


def test_a_router_the_capture_refused_is_named_and_the_kind_stays_checked_while_another_is_read():
    records = _run([0.8] * 15)
    records[0]["token_entropy_refused"] = {"g": "why"}
    evidence = tensorquill.build_evidence(records)
    entry = [n for n in evidence["not_checked"] if n["check"] == "token_entropy"]
    assert entry == [{"check": "token_entropy", "kinds": [KIND], "routers": ["g"], "routers_read": 1,
                      "reason": "router g is not read: why", "step": 0}]
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert evidence["run_state"]["state"] == "degraded"
    # With no router read, the kind is unavailable with the entry's reason.
    alone = _run([None] * 15)
    alone[0]["token_entropy_refused"] = {"g": "why"}
    check = tensorquill.build_evidence(alone)["kind_checks"][KIND]
    assert (check["value"], check["check"], check["reason"]) == ("unavailable", "token_entropy", "router g is not read: why")


def test_a_router_of_no_known_size_and_an_entry_that_is_not_a_finite_mean_are_named():
    records = _run([0.8] * 15)
    records[3]["token_entropy"]["x"] = {"mean": 1.0, "tokens": 10}  # no moe entry for "x" anywhere
    records[5]["token_entropy"]["r"] = {"mean": float("nan"), "tokens": 400}
    records[6]["token_entropy"]["r"] = {"mean": 1.0, "tokens": 0}
    records[7]["token_entropy"]["r"] = {"mean": True, "tokens": 400}
    entry = [n for n in tensorquill.build_evidence(records)["not_checked"] if n["check"] == "token_entropy"][0]
    assert (entry["routers"], entry["routers_read"], entry["step"]) == (["r", "x"], 1, 3)
    assert entry["reason"] == (
        "router r: 3 records carried a token entropy that was not a mean entropy over its experts (a finite number "
        "from 0 to ln n_experts, over a whole number of tokens), so those steps were not judged (not judged, for any "
        "cause, on 3 recorded steps from its first: steps 5, 6 and 7); router x carried token entropy but no record "
        "gives its number of experts (no moe entry), so its share could not be worked out (not judged, for any cause, "
        "on 12 recorded steps from its first: steps 3, 4, 5, 6, 7, ... and 14)")


def test_the_steps_listed_after_a_cause_are_counted_beside_them_with_every_cause():
    """Three records whose entry is not a mean entropy and two where the router is absent: the cause says its own
    three records, and the steps listed after it are the five not judged for any cause, with that count beside them,
    as `steps_not_judged` counts them."""
    records = _run([0.8] * 30)
    for at in (20, 22, 24):
        records[at]["token_entropy"]["r"] = {"mean": float("nan"), "tokens": 400}
    for at in (21, 23):
        del records[at]["token_entropy"]["r"]
    entry = [n for n in tensorquill.build_evidence(records)["not_checked"] if n["check"] == "token_entropy"][0]
    assert entry["steps_not_judged"] == {"r": 5}
    assert entry["reason"] == (
        "router r: 3 records carried a token entropy that was not a mean entropy over its experts (a finite number "
        "from 0 to ln n_experts, over a whole number of tokens), so those steps were not judged (not judged, for any "
        "cause, on 5 recorded steps from its first: steps 20, 21, 22, 23 and 24)")


def test_a_token_count_that_is_not_a_whole_number_above_zero_is_not_judged():
    records = _run([0.8] * 15)
    records[3]["token_entropy"]["r"]["tokens"] = True
    records[4]["token_entropy"]["r"]["tokens"] = 400.0
    records[5]["token_entropy"]["r"]["tokens"] = -1
    entry = [n for n in tensorquill.build_evidence(records)["not_checked"] if n["check"] == "token_entropy"][0]
    assert (entry["routers"], entry["step"]) == (["r"], 3) and entry["reason"].startswith("router r: 3 records")


def test_a_baseline_of_zero_flags_nothing():
    # A router that routed every token to one expert from its first record (share 0) has nothing to fall from.
    assert _incidents(_run([0.0] * 20)) == []


def test_the_gap_counts_recorded_steps_not_step_numbers():
    records = _run([0.8] * 12 + [0.3] * 3)
    records[14]["step"] = 1013  # adjacent in the file to step 13: no recorded step between them
    assert [(i["step"], i["confirmed_step"]) for i in _incidents(records)] == [(12, 1013)]


def test_entries_not_judged_break_the_run_only_past_the_gap():
    records = _run([0.8] * 10 + [0.3] * 4)
    records[11]["token_entropy"]["r"]["mean"] = float("nan")
    assert [i["confirmed_step"] for i in _incidents(records)] == [13]
    records = _run([0.8] * 10 + [0.3] * 2 + [0.8] * (ev.ENTROPY_GAP + 1) + [0.3])
    for record in records[12:12 + ev.ENTROPY_GAP + 1]:
        record["token_entropy"]["r"]["mean"] = float("nan")
    assert _incidents(records) == []


def test_a_router_silent_on_some_steps_is_named_with_how_many():
    records = _run([0.8] * 20)
    for step in (3, 7, 8):
        records[step]["token_entropy"] = {"r": {"mean": None, "tokens": 0, "called": True}}
    del records[12]["token_entropy"]
    evidence = tensorquill.build_evidence(records)
    entry = [n for n in evidence["not_checked"] if n["check"] == "token_entropy"][0]
    assert entry["steps_not_judged"] == {"r": 4} and entry["routers_read"] == 1 and "step" not in entry
    assert entry["reason"] == ("router r was not judged on 4 of the 20 recorded steps from its first (absent there, or "
                               "read from no token), at steps 3, 7, 8 and 12")
    assert entry["steps_not_judged_at"] == {"r": {"first": [3, 7, 8, 12], "last": 12}}
    # Past five, the first five and the last: a user whose router was skipped at step 17 finds it.
    many = _run([0.8] * 30)
    for step in (2, 4, 6, 8, 10, 17, 25):
        many[step]["token_entropy"] = {}
    entry = [n for n in tensorquill.build_evidence(many)["not_checked"] if n["check"] == "token_entropy"][0]
    assert entry["steps_not_judged_at"] == {"r": {"first": [2, 4, 6, 8, 10], "last": 25}}
    assert entry["reason"].endswith("at steps 2, 4, 6, 8, 10, ... and 25")
    assert evidence["kind_checks"][KIND]["value"] == "checked" and evidence["run_state"]["state"] == "degraded"

def test_extra_json_not_read_on_a_record_takes_the_kind_out():
    from tensorquill.flight import COLUMNS_NOT_READ, ColumnsNotRead

    records = _run([0.8] * 10 + [0.3] * 3)
    records[4][COLUMNS_NOT_READ] = ColumnsNotRead({"extra_json": "the column could not be read"})
    del records[4]["token_entropy"]
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"
    assert evidence["kind_checks"][KIND]["check"] == ev.COLUMNS_NOT_READ_CHECK


def _refused_at(step: int, why: str, steps: int = 26) -> list[dict]:
    """A router read near uniform until `step`, where the capture refuses it with `why`, then absent."""
    records = _run([0.99] * step + [None] * (steps - step))
    records[step]["token_entropy_refused"] = {"r": why}
    return records


PROBABILITIES = ("its output reads as probabilities, not logits: at step 20 every token's row was non-negative and "
                 "summed to 1 within its dtype's rounding")


def test_a_router_refused_as_probabilities_has_none_of_its_entries_of_that_attempt_judged():
    """Refused as probabilities at step 20, a router's twenty earlier entries were never logits' entropy: none is
    judged, the kind reads unavailable with the refusal, and `checked` counts none of them. A judge fed the first
    twenty records counted them; fed the refusal after, it starts over and gives what `build_evidence` gives."""
    records = _refused_at(20, PROBABILITIES)
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"][KIND]
    assert (check["value"], check["records"], check["check"]) == ("unavailable", 0, "token_entropy")
    entry = [n for n in evidence["not_checked"] if n["check"] == "token_entropy"][0]
    assert entry["routers_read"] == 0 and entry["reason"].startswith(f"router r is not read: {PROBABILITIES}")
    assert tensorquill.build_evidence(records[:20])["kind_checks"][KIND]["value"] == "checked"
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in records[:20]]) == "ok"
    assert judge.feed([dict(r) for r in records[20:]]) == "start_over"
    again = ev.RankJudge()
    assert again.feed([dict(r) for r in records]) == "ok"
    assert again.evidence()["kind_checks"][KIND] == check
    # The next attempt is its own: a router refused in attempt 1 is judged in attempt 2.
    later = records + [_record(26 + s, {"r": 0.8}, attempt=2) for s in range(5)]
    assert tensorquill.build_evidence(later)["kind_checks"][KIND]["value"] == "checked"


def test_a_router_refused_for_another_reason_keeps_the_entries_it_had():
    records = _refused_at(20, "its expert loads are not counted (moe_refused says why), so its logits are not read either")
    check = tensorquill.build_evidence(records)["kind_checks"][KIND]
    assert (check["value"], check["records"]) == ("checked", 20)


def test_the_incident_reads_in_words():
    evidence = tensorquill.build_evidence(_run([0.8] * 10 + [0.3] * 3))
    assert ev._describe(evidence["incidents"][0]) == (
        "Routing entropy collapse at step 10 in r: its tokens' mean entropy share 0.30 (1.0 is uniform over its 8"
        " experts), 0.37× its earlier records (0.80) (no score: the earlier values had zero median absolute deviation),"
        " for 3 records in a row to step 12; judged against 10 earlier records of this attempt")


def test_the_all_ranks_view_reads_the_kind_as_each_rank_does():
    quiet, refused = _run([0.8] * 15), _run([None] * 15)
    refused[0]["token_entropy_refused"] = {"r": "why"}
    run = ev.combine_rank_evidence({0: tensorquill.build_evidence(quiet), 1: tensorquill.build_evidence(refused)})
    check = run["kind_checks"][KIND]
    assert check["value"] == "unavailable" and check["ranks"] == {"checked": [0], "unavailable": [1]}, check


def test_two_ranks_raising_it_on_the_same_routers_at_the_same_step_are_one_group_whatever_their_shares():
    one = _incidents(_run([0.8] * 10 + [0.3] * 3))[0]
    other = {**one, "share": 0.25, "ratio": 0.3125, "routers": [{**one["routers"][0], "share": 0.25}]}
    looks = {rank: {"report": {"incidents": [incident]}} for rank, incident in ((0, one), (1, other))}
    groups = ev._group_incidents(looks, [0, 1])
    assert [(g["kind"], g["ranks"], g["numbers_differ"]) for g in groups] == [(KIND, [0, 1], True)]
    later = {**other, "confirmed_step": 13}
    looks[1] = {"report": {"incidents": [later]}}
    assert [g["ranks"] for g in ev._group_incidents(looks, [0, 1])] == [[0], [1]]


def test_the_all_ranks_summary_and_the_compact_file_carry_the_incident():
    from tensorquill import compact

    evidence = tensorquill.build_evidence(_run([0.8] * 10 + [0.3] * 3))
    run = ev.combine_rank_evidence({0: evidence, 1: evidence})
    assert "Routing entropy collapse at step 10 in r" in ev._all_ranks_summary(run)
    small = compact.compact_evidence(evidence)
    assert [i["kind"] for i in small["incidents"]] == [KIND]
    assert small["kind_checks"][KIND]["value"] == "checked"


def test_the_thresholds_a_report_lists_are_the_rules_first_values():
    from tensorquill.judge import report_thresholds

    listed = report_thresholds({})
    assert {key: listed[key] for key in ("entropy_collapse_ratio", "entropy_min_history", "entropy_sustain",
                                         "entropy_window", "entropy_gap")} == {
        "entropy_collapse_ratio": 0.5, "entropy_min_history": 10, "entropy_sustain": 3, "entropy_window": 50,
        "entropy_gap": 10}
    assert ev.RECORDS_NEEDED[KIND] == ev.ENTROPY_MIN_HISTORY + ev.ENTROPY_SUSTAIN == 13


# --- a seeded collapse of a toy router on the CPU ---------------------------------------------------------

E, DIM, BATCH = 8, 32, 128


class ToyMoE(nn.Module):
    """A router whose gate, an `nn.Linear`, returns its logits; two of eight experts a token."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(DIM, DIM)
        self.gate = nn.Linear(DIM, E)
        nn.init.zeros_(self.gate.bias)
        self.experts = nn.ModuleList(nn.Linear(DIM, DIM) for _ in range(E))
        self.out = nn.Linear(DIM, 1)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        weights, chosen = self.gate(x).softmax(-1).topk(2, dim=-1)
        stacked = torch.stack([expert(h) for expert in self.experts], 1)
        picked = (stacked.gather(1, chosen[:, :, None].expand(-1, -1, DIM)) * weights[..., None]).sum(1)
        return self.out(picked)


def _toy_run(tmp_path, seed: int, steps: int, seed_at: int | None = None, scale: float = 1.0, lr: float = 0.01):
    """The toy trained with token_entropy=True; at `seed_at` its gate's weights are multiplied by `scale`, which
    sharpens every token's routing (the collapse planted). Returns the records and each step's share."""
    torch.manual_seed(seed)
    model = ToyMoE()
    path = tmp_path / f"toy-{seed}-{scale}.jsonl"
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(path), every=25, routers={"gate": tensorquill.Router(E, 2)},
                               token_entropy=True, heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    try:
        for step in range(steps):
            if step == seed_at:
                with torch.no_grad():
                    model.gate.weight.mul_(scale)
            x = torch.randn(BATCH, DIM)
            loss = (model(x) - x.sum(1, keepdim=True)).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    finally:
        session.close()
    records = tensorquill.load_records(path)
    return records, [r["token_entropy"]["gate"]["mean"] / math.log(E) for r in records]


def test_a_seeded_collapse_of_a_toy_routers_logits_is_raised_where_it_was_planted_and_a_healthy_run_is_quiet(tmp_path):
    """The rule's first values against a CPU toy (Apple M1 Pro, PyTorch 2.15, Dec 1, 2026). Healthy, five seeds of
    600 steps at learning rates 0.01 and 0.05, the router learning: the share fell from about 0.93 to 0.62 to 0.80,
    and its lowest ratio to the rule's baseline was 0.78 to 0.88, far above 0.5. Seeded at step 150 by multiplying
    the gate's weights, five seeds each: by 2, a ratio near 0.72, and by 3, near 0.53, neither raised; by 5, near
    0.33, raised at step 150 and confirmed at 152 every time. Held here on one seed of each."""
    records, shares = _toy_run(tmp_path, 0, 300)
    assert len(records) == 300 and min(shares) > 0.6
    assert _incidents(records) == []
    records, _ = _toy_run(tmp_path, 0, 200, seed_at=150, scale=5.0)
    assert [(i["step"], i["confirmed_step"], i["router"]) for i in _incidents(records)] == [(150, 152, "gate")]
    records, _ = _toy_run(tmp_path, 0, 200, seed_at=150, scale=2.0)
    assert _incidents(records) == []


@pytest.mark.parametrize("name", sorted(name for name, case in CASES.items() if "capture" in case))
def test_each_refused_router_of_the_shared_cases_is_listed_as_not_checked_by_the_mcp_server(tmp_path, name):
    """The MCP server's `list_incidents` names the refused router with the capture's reason under `not_checked`, and
    lists the kind as unavailable with it: never read, and never zeros."""
    from tensorquill import mcp_server

    case = CASES[name]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in case["records"]), encoding="utf-8")
    reply = mcp_server.call_tool(mcp_server.Source(path), 1, {"name": "list_incidents", "arguments": {}})
    answer = json.loads(reply["result"]["content"][0]["text"])
    assert [n for n in answer["not_checked"] if n["check"] == ev.ENTROPY_CHECK] == [case["expected"]["not_checked"]]
    assert answer["kinds"]["unavailable"][KIND] == case["expected"]["not_checked"]["reason"]
    assert answer["run_state"]["state"] == "degraded"
