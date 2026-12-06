"""Where a checkpoint loaded inside an attempt resumes, and what is compared there (lane H1, round 4, Dec 5, 2026), on
records built by hand.

A load inside an attempt is placed only by exactly one recorded save it repeats (its optimizer step counter, loss scale
and counters; not its scheduler, which is then compared with that save's) or by the checkpoint's `global_step`. Where
it is placed, of what the checkpoint holds: the scheduler's `last_epoch` against the same scheduler's at that save, the
data position (where the loader was moved back), the learning rate (with a scheduler) and the loss scale (with a scaler,
where the scale is back at the run's first after it had moved). Where it is not placed, each of those is `not_checked`
with the reason that no recorded save or `global_step` places the load. Always, wherever it is placed: the tensors, each
optimizer the checkpoint holds against the live one that loaded it, and a checkpoint kept in memory moved on since an
earlier load. And at an attempt's start, the three changes to the rule of 2fb75ebc: SGD without momentum is no empty
optimizer, a Lightning checkpoint lacks no RNG state, an Accelerate folder no data position. The real runs are the two
tables (`test_checkpoint_load_table_healthy.py`, `test_checkpoint_load_table_faults.py`).
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

import tensorquill
from tensorquill import evidence as ev

from _data_cases import hx
from test_checkpoint_load_inside_an_attempt import COMPONENTS, FIRST, SECOND, _incident, compared, load, rows
from test_lane_ad11_costs import _text

KIND = "resume_incomplete"
ADAM = {**COMPONENTS, "optimizer": {"entries": 2, "param_groups": 1, "step": 10.0, "keys": ["optimizer"]}}
SCHEDULED = {**ADAM, "scheduler": {"last_epoch": 10, "keys": ["scheduler"]}}


def _findings(evidence: dict[str, Any], step: int) -> list[tuple[str, str]]:
    hit = _incident(evidence)
    return [] if hit is None else [(f["component"], f["finding"]) for c in hit["changes"] if c["step"] == step
                                   for f in c["findings"]]


def _listed(evidence: dict[str, Any]) -> list[str]:
    return sorted(n["check"] for n in evidence.get("not_checked", []))


def halving(step: int) -> float:
    return 1e-3 * 0.5 ** (step // 5)


def _load_at_20(components, *, counters=None, snapshot=None, lr=halving, scale=None, save=None, saves=(9,),
                lightning=False):
    """Thirty steps, a load at step 20 of `components`; `save` the components of the save recorded after each step of
    `saves` (none when None); `lightning`: the load is of a Lightning checkpoint, whose `global_step` is trusted."""
    records = rows([(FIRST, range(30))], {(FIRST, 20): {**load(compared(), components),
                                                        **({"counters": counters} if counters else {}),
                                                        **({"other": ["pytorch-lightning_version"]} if lightning else {})}})
    for record in records:
        if lr is not None:
            record["lr"] = [lr(record["step"])]
        if scale is not None:
            record["grad_scale"] = scale(record["step"])
    if snapshot is not None:
        records[20]["checkpoint"]["optimizer"] = snapshot
    if save is not None:
        for after in saves:
            records[after]["checkpoint"] = {"save": {"components": copy.deepcopy(save), "after_step": after}}
    return records


ROLLED_BACK = lambda s: halving(s - 10 if s >= 20 else s)  # noqa: E731  the rate of step 10 again, after the load


def test_a_load_is_placed_by_the_one_save_it_repeats():
    evidence = ev.build_evidence(_load_at_20(SCHEDULED, save=SCHEDULED, lr=ROLLED_BACK))
    assert evidence["incidents"] == [] and _listed(evidence) == []
    assert _incident(evidence) is None


def test_two_saves_it_repeats_place_nothing():
    """Two saves with the same facts (the optimizer's counter written alike): which one was loaded is not known, so
    nothing is placed and nothing is compared at either."""
    evidence = ev.build_evidence(_load_at_20(SCHEDULED, save=SCHEDULED, saves=(9, 14), lr=ROLLED_BACK))
    assert evidence["incidents"] == [] and _listed(evidence) == ["resume_lr", "resume_state"]


def test_a_global_step_of_lightning_or_a_trainer_folder_places_the_load_and_a_callers_own_does_not():
    """Round 5: `global_step` is the step a load resumes at in a Lightning checkpoint and a Trainer folder's
    `trainer_state.json`; in a dict of the caller's own its sense is not known, as `step`'s is not."""
    scheduled = {**COMPONENTS, "scheduler": {"last_epoch": 10}}
    placed = ev.build_evidence(_load_at_20(scheduled, counters={"global_step": 10}, lr=halving, lightning=True))
    assert [i["kind"] for i in placed["incidents"]] == ["resume_lr_change"]  # the schedule went on past step 10
    assert _listed(placed) == ["resume_state"]  # the scheduler is compared with a save's only, and no save places it
    folder = {"model": COMPONENTS["model"], "scheduler": {"files": ["scheduler.pt"]},
              "data": {"files": ["trainer_state.json"]}}
    trainer = ev.build_evidence(_load_at_20(folder, counters={"global_step": 10}, lr=halving))
    assert [i["kind"] for i in trainer["incidents"]] == ["resume_lr_change"]
    for counters in ({"global_step": 10}, {"step": 9}):
        own = ev.build_evidence(_load_at_20(scheduled, counters=counters))
        assert own["incidents"] == [] and _listed(own) == ["resume_lr", "resume_state"], counters


def test_a_scheduler_of_another_time_than_the_save_it_is_loaded_with_is_named():
    """The save repeated by the optimizer's counter had `last_epoch` 10; the load's scheduler is at 4."""
    stale = {**ADAM, "scheduler": {"last_epoch": 4, "keys": ["scheduler"]}}
    evidence = ev.build_evidence(_load_at_20(stale, save=SCHEDULED, lr=ROLLED_BACK))
    [finding] = [f for f in _incident(evidence)["changes"][0]["findings"]]
    assert finding == {"component": "scheduler", "finding": "position", "last_epoch": 4, "saved_last_epoch": 10.0,
                       "resumes_at": 10}
    assert ("scheduler last_epoch 4 where the save it repeats had 10: the scheduler is of another time than the"
            " weights") in ev.incident_line(_incident(evidence))


def test_an_unplaced_load_lists_what_needs_a_place_with_the_reason():
    evidence = ev.build_evidence(_load_at_20(SCHEDULED))
    assert evidence["incidents"] == [] and _listed(evidence) == ["resume_lr", "resume_state"]
    for entry in evidence["not_checked"]:
        assert entry["step"] == 20 and entry["reason"].endswith(
            'no recorded save or global_step places this load; record saves with session.checkpoint(event="save")')
    assert evidence["run_state"]["state"] == "degraded"


def test_a_checkpoint_without_a_scheduler_scaler_or_data_position_needs_no_place():
    """An EMA swap's checkpoint holds the model alone: nothing of it needs a place, nothing is expected, and an
    unplaced load of it lists nothing."""
    evidence = ev.build_evidence(_load_at_20({"model": COMPONENTS["model"]}))
    assert evidence["incidents"] == [] and _listed(evidence) == []


def _drawn(records, batch):
    for record in records:
        record["data"] = {"batches": 1, "batch_hash": hx(batch(record["step"]))}
    return records


@pytest.mark.parametrize("batch,reading", [
    (lambda s: s, "clean"),  # the loader goes on with new batches: not moved back
    (lambda s: s - 10 if s >= 20 else s, "clean"),  # moved back to the place
    (lambda s: s - 15 if s >= 20 else s, "repeated"),  # moved back too far
])
def test_the_data_is_compared_at_the_place(batch, reading):
    evidence = ev.build_evidence(_drawn(_load_at_20(SCHEDULED, save=SCHEDULED, lr=ROLLED_BACK), batch))
    hits = [i["changes"][0]["finding"] for i in evidence["incidents"] if i["kind"] == "resume_data_mismatch"]
    assert hits == ([] if reading == "clean" else [reading]) and _listed(evidence) == []


def test_a_loader_moved_back_with_no_place_is_listed():
    evidence = ev.build_evidence(_drawn(_load_at_20({**ADAM}, lr=None), lambda s: s - 10 if s >= 20 else s))
    assert evidence["incidents"] == [] and _listed(evidence) == ["resume_data"]


def test_the_loss_scale_is_compared_at_the_place_where_it_is_back_at_the_first():
    moved = lambda s: 65536.0 if s in (0, 20) else 1024.0  # noqa: E731
    scaler = {**ADAM, "scaler": {"scale": 65536.0, "keys": ["scaler"]}}
    placed = ev.build_evidence(_load_at_20(scaler, save=scaler, scale=moved, lr=None))
    assert _findings(placed, 20) == [("scaler", "initial_scale")]
    unplaced = ev.build_evidence(_load_at_20(scaler, scale=moved, lr=None))
    assert unplaced["incidents"] == [] and _listed(unplaced) == ["resume_state"]
    never_moved = ev.build_evidence(_load_at_20(scaler, scale=lambda s: 65536.0, lr=None))
    assert never_moved["incidents"] == [] and _listed(never_moved) == []
    no_scaler = ev.build_evidence(_load_at_20(ADAM, scale=moved, lr=None))  # no scaler in the checkpoint: no question
    assert no_scaler["incidents"] == [] and _listed(no_scaler) == []


@pytest.mark.parametrize("checkpoint_step,step_after,finding", [
    (10.0, 11.0, None), (10.0, 10.0, None), (10.0, 21.0, "not_loaded"), (10.0, 1.0, "step_reset"),
    (0.0, 1.0, "step_reset"),  # a counter written as 0, at run step 20: back at 1 where the run is past its first steps
])
def test_the_optimizer_it_holds_against_the_live_one(checkpoint_step, step_after, finding):
    adam = {**ADAM, "optimizer": {**ADAM["optimizer"], "step": checkpoint_step}}
    evidence = ev.build_evidence(_load_at_20(adam, lr=None, snapshot={"entries_before": 2, "entries_after": 2,
                                                                         "step_after": step_after}))
    assert _findings(evidence, 20) == ([("optimizer", finding)] if finding else [])


def test_an_optimizer_with_state_and_no_step_counter_is_listed():
    sgdm = {**COMPONENTS, "optimizer": {"entries": 2, "param_groups": 1, "keys": ["optimizer"]}}
    evidence = ev.build_evidence(_load_at_20(sgdm, lr=None, snapshot={"entries_before": 2, "entries_after": 2,
                                                                         "step_after": None}))
    assert evidence["incidents"] == [] and _listed(evidence) == ["resume_state"]
    assert "whether the optimizer was loaded (it keeps state and no step counter)" in evidence["not_checked"][0]["reason"]


def _two(steps, live):
    optimizers = [{"entries": 2, "param_groups": 1, "step": s, "params": 2, "sizes": [16, 4], "key": k}
                  for s, k in zip(steps, ("g", "d"))]
    components = {**COMPONENTS, "optimizer": {**optimizers[0], "keys": ["g", "d"]}}
    records = _load_at_20(components, lr=None)
    records[20]["checkpoint"]["load"]["optimizers"] = optimizers
    records[20]["checkpoint"]["optimizers"] = [{"entries_before": b, "entries_after": 2, "step_after": a,
                                                "params": 2, "sizes": [16, 4]} for b, a in live]
    return ev.build_evidence(records)


def test_two_optimizers_of_one_shape_are_compared_by_their_sorted_step_counters():
    assert _findings(_two((10.0, 10.0), [(2, 11.0), (2, 11.0)]), 20) == []
    assert _findings(_two((10.0, 10.0), [(2, 11.0), (2, 21.0)]), 20) == [("optimizer", "not_loaded")]
    # One started empty: it is judged on its own, and the sorted counters say one of the two was not loaded.
    assert _findings(_two((10.0, 10.0), [(0, 1.0), (2, 11.0)]), 20) == [("optimizer", "empty"), ("optimizer", "not_loaded")]


def test_the_words_of_a_placed_load_and_of_two_optimizers_compared_by_their_counters():
    stale = {**ADAM, "scheduler": {"last_epoch": 4, "keys": ["scheduler"]}}
    line = ev.incident_line(_incident(ev.build_evidence(_load_at_20(stale, save=SCHEDULED, lr=ROLLED_BACK))))
    assert line.startswith("Checkpoint loaded at step 20 did not bring everything back (from its manifest and the step"
                           " after it; it resumes at step 10, from the save of this run it repeats)"), line
    line = ev.incident_line(_incident(_two((10.0, 10.0), [(2, 11.0), (2, 21.0)])))
    assert ("optimizer step counters at 11, 21 after the step where the checkpoint's are 10, 10: one optimizer's state"
            " was not loaded") in line, line


def test_a_kept_checkpoint_is_told_by_its_identity_and_its_being_live():
    def loads(second_id, live, saved=False, global_step=False):
        later = {**load(compared(), {**ADAM, "optimizer": {**ADAM["optimizer"], "step": 20.0}}), "state_id": second_id}
        if global_step:  # a Lightning checkpoint's global_step places the second load: checked all the same
            later["counters"] = {"global_step": 10}
            later["other"] = ["pytorch-lightning_version"]
        if live:
            later["shares_live"] = {"optimizer": 6}
        records = rows([(FIRST, range(30))], {(FIRST, 15): {**load(compared(), ADAM), "state_id": "a1"},
                                              (FIRST, 25): later})
        if saved:  # the first load repeats a save recorded after step 9: the check is made all the same (round 4)
            records[9]["checkpoint"] = {"save": {"components": copy.deepcopy(ADAM), "after_step": 9}}
        return ev.build_evidence(records)

    assert _findings(loads("a1", True), 25) == [("optimizer", "changed_since_loaded")]
    assert _findings(loads("a1", True, saved=True), 25) == [("optimizer", "changed_since_loaded")]
    assert _findings(loads("a1", True, global_step=True), 25) == [("optimizer", "changed_since_loaded")]
    assert _findings(loads("b2", True), 25) == [] and _findings(loads("a1", False), 25) == []


def test_a_load_after_the_last_step_is_judged_on_its_tensors_alone():
    records = rows([(FIRST, range(10))], {(FIRST, 9): {**load(compared("b"), {"model": COMPONENTS["model"]}),
                                                       "after_step": 9}})
    evidence = ev.build_evidence(records)
    assert _findings(evidence, 9) == [("model", "missing_tensors")] and _listed(evidence) == []


def test_an_unplaced_load_with_no_step_counter_beside_recorded_saves_says_why():
    """An optimizer with no step counter and no counter of the checkpoint's own: a recorded save cannot be shown to be
    the one loaded, and the reason says so, not that saves should be recorded (they were)."""
    sgdm = {**COMPONENTS, "optimizer": {"entries": 2, "param_groups": 1, "keys": ["optimizer"]},
            "scheduler": {"last_epoch": 10, "keys": ["scheduler"]}}
    evidence = ev.build_evidence(_load_at_20(sgdm, save=sgdm, snapshot={"entries_before": 2, "entries_after": 2,
                                                                        "step_after": None}))
    assert evidence["incidents"] == [] and _listed(evidence) == ["resume_lr", "resume_state", "resume_state"]
    for entry in evidence["not_checked"]:
        assert entry["reason"].endswith(
            "the checkpoint's manifest gives no optimizer step counter and no global_step, so no recorded save is"
            " shown to be the one loaded") or entry["reason"].endswith("(it keeps state and no step counter)"), entry
    twice = ev.build_evidence(_load_at_20(SCHEDULED, save=SCHEDULED, saves=(9, 14), lr=ROLLED_BACK))
    assert {e["reason"].split("not compared: ")[1] for e in twice["not_checked"]} == {
        "2 recorded saves give the facts it repeats, so which one was loaded is not known"}


def test_a_placed_load_whose_scheduler_cannot_be_compared_says_why_and_not_that_nothing_placed_it():
    """A ChainedScheduler keeps no last_epoch of its own (its manifest holds its last rate only), and a load placed by
    its global_step has no save to hold one: the load is placed, and the scheduler's entry says what is missing."""
    chained = {**ADAM, "scheduler": {"last_lr": [1e-3], "keys": ["scheduler"]}}
    evidence = ev.build_evidence(_load_at_20(chained, save=chained, lr=ROLLED_BACK))
    [entry] = evidence["not_checked"]
    assert entry["check"] == "resume_state" and entry["reason"].endswith(
        "not compared: no scheduler last_epoch in the checkpoint or in the save it repeats (a scheduler that keeps"
        " none, as ChainedScheduler)"), entry
    by_counter = ev.build_evidence(_load_at_20({**COMPONENTS, "scheduler": {"last_epoch": 10}},
                                               counters={"global_step": 10}, lr=ROLLED_BACK, lightning=True))
    [entry] = by_counter["not_checked"]
    assert entry["reason"].endswith("not compared: the load is placed by its global_step, and only a recorded save"
                                    " holds a scheduler last_epoch to compare with"), entry


# --- branches the fourth review found held by no test (lane H1, round 5) ----------------------------------------------


def test_two_optimizers_with_no_sizes_are_paired_by_their_parameter_count():
    """A manifest with no state sizes (an optimizer with no state yet, or one written before round 3) pairs its
    optimizers with the live ones by parameter count, and names the one not loaded by its key."""
    optimizers = [{"entries": 2, "param_groups": 1, "step": 10.0, "params": 2, "key": "g"},
                  {"entries": 2, "param_groups": 1, "step": 10.0, "params": 3, "key": "d"}]
    records = _load_at_20({**COMPONENTS, "optimizer": {**optimizers[0], "keys": ["g", "d"]}}, lr=None)
    records[20]["checkpoint"]["load"]["optimizers"] = optimizers
    records[20]["checkpoint"]["optimizers"] = [{"entries_before": 2, "entries_after": 2, "step_after": 21.0, "params": 3},
                                               {"entries_before": 2, "entries_after": 2, "step_after": 11.0, "params": 2}]
    [hit] = ev.build_evidence(records)["incidents"]
    assert hit["changes"][0]["findings"] == [{"component": "optimizer", "finding": "not_loaded", "step_after": 21.0,
                                              "checkpoint_step": 10.0, "key": "d"}]


def _kept(first, second, *, saved=None):
    """Loads at 15 and 25 of manifests `first` and `second` (each a load's extra keys), a save after step 9 of
    `saved` when given."""
    records = rows([(FIRST, range(30))], {(FIRST, 15): {**load(compared(), first.pop("components", ADAM)), **first},
                                          (FIRST, 25): {**load(compared(), second.pop("components", ADAM)), **second}})
    if saved is not None:
        records[9]["checkpoint"] = {"save": {"components": copy.deepcopy(saved.pop("components")), "after_step": 9,
                                             **saved}}
    return records


def test_a_kept_dict_whose_step_counter_did_not_grow_is_not_changed_since_loaded():
    """The same dict loaded twice whose optimizer step counter is the same at both loads was not moved on by training."""
    live = {"optimizer": 6}
    same = _kept({"state_id": "a1"}, {"state_id": "a1", "shares_live": live})
    assert _findings(ev.build_evidence(same), 25) == []
    grown = _kept({"state_id": "a1"}, {"state_id": "a1", "shares_live": live,
                                       "components": {**ADAM, "optimizer": {**ADAM["optimizer"], "step": 20.0}}})
    assert _findings(ev.build_evidence(grown), 25) == [("optimizer", "changed_since_loaded")]


def test_a_copy_saved_and_loaded_later_is_not_changed_since_saved():
    """A save of a dict that was a copy (its state not the training's own when saved) and the first load of that dict
    later: nothing moved it between, whatever the load's liveness says; the load is compared from then on."""
    sgdm = {**COMPONENTS, "optimizer": {"entries": 2, "param_groups": 1, "keys": ["optimizer"]}}
    records = rows([(FIRST, range(30))], {(FIRST, 25): {**load(compared(), sgdm), "state_id": "a1",
                                                        "shares_live": {"optimizer": 2}}})
    records[9]["checkpoint"] = {"save": {"components": copy.deepcopy(sgdm), "after_step": 9, "state_id": "a1"}}
    assert _findings(ev.build_evidence(records), 25) == []
    records[9]["checkpoint"]["save"]["shares_live"] = {"optimizer": 2}  # a save taken live: moved on since
    assert _findings(ev.build_evidence(records), 25) == [("optimizer", "changed_since_saved")]


def test_a_loader_that_repeats_its_order_each_epoch_is_no_rewind_to_list():
    """A loader of ten batches an epoch, in one order, draws at step 20 the batch of steps 0 and 10, which followed the
    batch it drew before (step 19's, as step 9's): it went on, and nothing about the data needs a place."""
    records = _drawn(_load_at_20({**ADAM}, lr=None), lambda s: s % 10)
    assert _listed(ev.build_evidence(records)) == []
    moved = _drawn(_load_at_20({**ADAM}, lr=None), lambda s: s - 10 if s >= 20 else s)  # moved back, no place
    assert _listed(ev.build_evidence(moved)) == ["resume_data"]


def test_a_kept_dict_of_two_optimizers_is_judged_by_identity_alone():
    """With two optimizers the manifest's step counter is the first one's, which may not have moved where the other
    did: no counter is compared, and the dict loaded again live is named."""
    two = {**COMPONENTS, "optimizer": {"entries": 2, "param_groups": 1, "step": 10.0, "keys": ["g", "d"]}}
    records = _kept({"state_id": "a1", "components": two},
                    {"state_id": "a1", "shares_live": {"optimizer": 4}, "components": copy.deepcopy(two)})
    assert _findings(ev.build_evidence(records), 25) == [("optimizer", "changed_since_loaded")]


def test_a_placed_load_whose_step_has_no_recorded_rate_lists_the_rate():
    """A Lightning checkpoint's global_step of 40, loaded at step 20 of a run whose rates are recorded to step 19: the
    rate at the place is extrapolated, not recorded, so it is listed, not compared."""
    evidence = ev.build_evidence(_load_at_20(SCHEDULED, counters={"global_step": 40}, lightning=True, lr=halving))
    assert [i["kind"] for i in evidence["incidents"]] == []
    [entry] = [e for e in evidence["not_checked"] if e["check"] == "resume_lr"]
    assert "the history recorded no learning rate at the step the load resumes at" in entry["reason"]


# --- loads that are no rollback inside an attempt ---------------------------------------------------------------------


def test_a_load_at_an_attempt_that_restarts_the_numbering_is_judged_on_its_tensors():
    records = rows([(FIRST, range(30)), (SECOND, range(0, 10))], {(SECOND, 0): load(compared("b"), {})})
    evidence = ev.build_evidence(records)
    assert _findings(evidence, 0) == [("model", "missing_tensors")]
    assert [e["step"] for e in evidence["checkpoint_tensors"]["entries"]] == [0]


def test_a_first_row_load_of_pretrained_weights_at_step_0_names_only_the_tensors_it_lacks():
    records = rows([(FIRST, range(10))], {(FIRST, 0): load(compared("b"), {"model": COMPONENTS["model"]})})
    assert _findings(ev.build_evidence(records), 0) == [("model", "missing_tensors")]
    records = rows([(FIRST, range(10))], {(FIRST, 0): load(compared(), {"model": COMPONENTS["model"]})})
    evidence = ev.build_evidence(records)
    assert evidence["incidents"] == [] and _listed(evidence) == []


def test_a_first_row_load_past_step_0_whose_optimizer_started_empty_is_an_incident():
    records = rows([(FIRST, range(10, 20))], {(FIRST, 10): load(compared(), ADAM)})
    records[0]["checkpoint"]["optimizer"] = {"entries_before": 0, "entries_after": 2, "step_after": 1.0}
    assert _findings(ev.build_evidence(records), 10) == [("optimizer", "empty")]


def test_a_finding_with_a_number_missing_is_still_said():
    """A report read back can carry null where a number was (a value JSON cannot hold): the words never raise."""
    for finding in ({"component": "optimizer", "finding": "not_loaded", "step_after": None, "checkpoint_step": None},
                    {"component": "optimizer", "finding": "not_loaded", "steps_after": [None], "checkpoint_steps": None},
                    {"component": "scheduler", "finding": "position", "last_epoch": 3, "saved_last_epoch": None},
                    {"component": "optimizer", "finding": "changed_since_loaded", "first_loaded_at": 15,
                     "step_then": None, "step_now": None}):
        incident = {"kind": KIND, "step": 20, "resumes": 1,
                    "changes": [{"step": 20, "rank": 0, "attempt": 1, "source": "load", "inside": True,
                                 "position": {"step": None, "from": None}, "findings": [finding]}]}
        assert ev.incident_line(incident).startswith("Checkpoint loaded at step 20")


# --- at an attempt's start: the rule of 2fb75ebc, with its three changes ----------------------------------------------


def test_sgd_without_momentum_keeps_no_state_at_an_attempts_start_either():
    sgd = {**COMPONENTS, "optimizer": {"entries": 0, "param_groups": 1, "keys": ["optimizer"]}}
    records = rows([(FIRST, range(10)), (SECOND, range(10, 20))], {(SECOND, 10): load(compared(), sgd)})
    records[10]["checkpoint"]["optimizer"] = {"entries_before": 0, "entries_after": 0, "step_after": None}
    assert _findings(ev.build_evidence(records), 10) == []
    del records[10]["checkpoint"]["optimizer"]  # no snapshot: an empty optimizer is still said
    assert _findings(ev.build_evidence(records), 10) == [("optimizer", "empty_in_checkpoint")]


def test_a_lightning_checkpoint_lacks_no_rng_state_at_an_attempts_start():
    no_rng = {k: v for k, v in COMPONENTS.items() if k != "rng"}
    records = rows([(FIRST, range(10)), (SECOND, range(10, 20))],
                   {(SECOND, 10): {**load(compared(), no_rng), "other": ["pytorch-lightning_version"]}})
    assert _findings(ev.build_evidence(records), 10) == []
    records[10]["checkpoint"]["load"]["other"] = []
    assert _findings(ev.build_evidence(records), 10) == [("rng", "missing")]


def test_an_accelerate_folder_lacks_no_data_position_at_an_attempts_start():
    folder = {"model": {"files": ["model.safetensors"]}, "optimizer": {"files": ["optimizer.bin"]},
              "rng": {"files": ["random_states_0.pkl"]}}
    records = rows([(FIRST, range(10)), (SECOND, range(10, 20))],
                   {(SECOND, 10): load({"state": "unavailable", "why": "folder"}, folder)})
    assert _findings(ev.build_evidence(records), 10) == []


def test_the_rank_judge_fed_in_pieces_keeps_what_the_place_rests_on():
    records = _drawn(_load_at_20(SCHEDULED, save=SCHEDULED, lr=ROLLED_BACK), lambda s: s - 15 if s >= 20 else s)
    whole = _text(ev.build_evidence([dict(r) for r in records]))
    for cut in range(1, len(records)):
        judge = ev.RankJudge()
        judge.feed([dict(r) for r in records[:cut]])
        judge.feed([dict(r) for r in records[cut:]])
        assert _text(judge.evidence()) == whole, cut
    assert "resume_data_mismatch" in whole


def test_a_placed_load_and_its_findings_go_through_the_servers_intake_as_build_evidence(tmp_path):
    """The judge's report of a run with a placed load (`inside`, `position`), a stale scheduler against its save, an
    optimizer never loaded and a rewind too far, and of a run whose load is not placed, through the real server's intake
    and read back, is `build_evidence` on the file."""
    from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
    from test_judge_worker import _last, _rank_differences, _write

    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the server binary and pyarrow")
    stale = {**ADAM, "scheduler": {"last_epoch": 4, "keys": ["scheduler"]}}
    placed = _drawn(_load_at_20(stale, save=SCHEDULED, lr=ROLLED_BACK, snapshot={
        "entries_before": 2, "entries_after": 2, "step_after": 31.0}), lambda s: s - 15 if s >= 20 else s)
    folder = tmp_path / "records"
    folder.mkdir()
    runs = {"placed": placed, "unplaced": _load_at_20(SCHEDULED)}
    files = {run: _write(folder, run, 0, [{**r, "run_id": run} for r in rows_]) for run, rows_ in runs.items()}
    served = Served(tmp_path, folder, tmp_path / "store")
    try:
        for run, path in files.items():
            served.wait_for(lambda: judged(served.store, run, {0: _last(tensorquill.load_records(path, all_attempts=True))}),
                            f"{run} judged")
            assert _rank_differences(served, run, 0, path) == []
        report = json.loads((served.store / "runs" / "placed" / "rank=0" / "incidents.json").read_text())
        [hit] = [i for i in report["incidents"] if i["kind"] == KIND]
        assert hit["changes"][0]["inside"] is True and hit["changes"][0]["position"] == {"step": 10, "from": "save"}
        assert {(f["component"], f["finding"]) for f in hit["changes"][0]["findings"]} >= {
            ("optimizer", "not_loaded"), ("scheduler", "position")}
        other = json.loads((served.store / "runs" / "unplaced" / "rank=0" / "incidents.json").read_text())
        assert {"resume_state", "resume_lr"} <= {n["check"] for n in other["not_checked"]}
    finally:
        assert served.stop() == 0, served.said()
