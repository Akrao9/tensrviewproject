"""Resume configuration mismatch (`resume_config_mismatch`): the training settings a checkpoint was saved with,
compared with the ones in force after it is loaded.

Held here, for the opt-in `resume_config=` of `Session.checkpoint` and `Session.checkpoint_files`: the snapshot's
allowlist and normalization (aliases, per-group values, missing kept apart from zero, batch units and the derived
global batch, the configured learning rate kept apart from the scheduled one), the sidecar written beside a checkpoint
and read back at a load (rank fallback, corrupt, too large, another version, missing, never a pickle), the comparison
(unchanged, changed optimizer, scheduler policy, precision, accumulation with the effective batch unchanged, an elastic
world size, a changed global batch, declared changes, a saved effective setting over a stale requested one), the rule
through `build_evidence` and `RankJudge` (the prefix rule, unavailable never read as checked, legacy records,
weights-only loads, repeated attempts, an older checkpoint among several saves, `also_reported` beside
`resume_lr_change`), redaction of planted secrets in every stored artifact, and the default capture unchanged (no
`resume_config` key, no sidecar) when the option is not given. Added Dec 12, 2026 (0.1.0, row 137 of the detector list).
"""

from __future__ import annotations

import copy
import json
import os
import pickle
import random
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill import resume_config as rc
from tensorquill import resume_config_checks as rcc
from tensorquill.sink import JsonlSink, MemorySink

from test_rank_judge import _hold_the_prefix_rule

KIND = "resume_config_mismatch"
SECRET = "hf_SECRETtoken0123456789"


def _snapshot(**settings: Any) -> dict[str, Any]:
    return rc.training_config(**settings)


BASE = dict(optimizer="adamw", learning_rate=1e-4, weight_decay=0.01, scheduler="cosine", warmup_steps=10,
            total_steps=100, grad_accum=4, micro_batch_size=8, data_parallel_size=2, precision="bf16-mixed",
            max_grad_norm=1.0, seq_length=2048, packing=False)


def test_aliases_normalize_to_one_value():
    a = _snapshot(optimizer="adamw_torch_fused", precision="bf16-mixed", scheduler="cosine")
    b = _snapshot(optimizer="AdamW", precision="bf16_mixed", scheduler="cosine")
    assert a["fields"] == b["fields"] == {"optimizer": "adamw", "precision": "bf16_mixed", "scheduler": "cosine"}


def test_a_live_optimizer_gives_the_configured_rate_not_the_scheduled_one():
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW([{"params": [model.weight], "lr": 1e-3}, {"params": [model.bias], "lr": 1e-3,
                                   "weight_decay": 0.0}], weight_decay=0.1, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=10)
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] != pytest.approx(1e-3)
    snap = rc.training_config(optimizer=optimizer, scheduler=scheduler)
    fields = snap["fields"]
    assert fields["optimizer"] == "adamw" and fields["learning_rate"] == 1e-3
    assert fields["weight_decay"] == [0.1, 0.0] and fields["betas"] == [0.9, 0.95]
    assert fields["scheduler"] == "linear_lr" and fields["total_steps"] == 10
    assert snap["sources"]["learning_rate"] == "optimizer.initial_lr"


def test_missing_is_kept_apart_from_zero_and_false():
    with_zero = _snapshot(weight_decay=0.0, packing=False)
    without = _snapshot()
    assert with_zero["fields"] == {"weight_decay": 0.0, "packing": False} and without["fields"] == {}
    result = rc.compare(with_zero["fields"], without["fields"])
    assert result["differences"] == [] and result["only_saved"] == ["weight_decay", "packing"]


def test_the_global_batch_is_derived_in_samples_from_each_sides_own_topology():
    snap = _snapshot(micro_batch_size=8, grad_accum=4, data_parallel_size=2)
    assert snap["fields"]["global_batch_size"] == 64 and snap["sources"]["global_batch_size"] == "derived"
    assert "global_batch_size" not in _snapshot(micro_batch_size=8, grad_accum=4)["fields"]


def test_values_that_are_not_of_a_fields_type_are_refused_never_stringified():
    class Leaky:
        def __repr__(self) -> str:
            return SECRET

        __str__ = __repr__

    snap = _snapshot(optimizer=SECRET, micro_batch_size=Leaky(), learning_rate=float("nan"), packing="yes",
                     hub_token=SECRET, output_dir="/home/someone/run", report_to=["wandb"],
                     grad_accum=True)
    assert snap["fields"] == {}
    assert sorted(snap["refused"]) == ["grad_accum", "learning_rate", "micro_batch_size", "optimizer", "packing"]
    assert snap["dropped"] == 3
    assert SECRET not in json.dumps(snap) and "someone" not in json.dumps(snap)


def test_a_given_mapping_with_nested_secrets_keeps_only_the_allowlist():
    given = {"optimizer": {"name": "adamw", "api_key": SECRET}, "grad_accum": 2, "env": {"HF_TOKEN": SECRET}}
    snap = rc.as_snapshot(given)
    assert snap["fields"] == {"grad_accum": 2} and snap["refused"] == ["optimizer"] and snap["dropped"] == 1
    assert SECRET not in json.dumps(snap)


def _diff_fields(result: dict[str, Any]) -> list[str]:
    return [d["field"] for d in result["differences"]]


def test_an_unchanged_round_trip_differs_in_nothing():
    a = _snapshot(**BASE)
    b = rc.as_snapshot(json.loads(json.dumps(a)))
    result = rc.compare(a["fields"], b["fields"])
    assert result["differences"] == [] and result["fields_compared"] == len(a["fields"])
    assert result["effective_batch"] == "unchanged"


@pytest.mark.parametrize("change, fields", [
    ({"optimizer": "sgd"}, ["optimizer"]),
    ({"scheduler": "linear", "warmup_steps": 0}, ["scheduler", "warmup_steps"]),
    ({"precision": "fp16-mixed"}, ["precision"]),
    ({"learning_rate": 3e-4}, ["learning_rate"]),
])
def test_a_changed_setting_is_one_difference_with_both_values(change, fields):
    result = rc.compare(_snapshot(**BASE)["fields"], _snapshot(**{**BASE, **change})["fields"])
    assert _diff_fields(result) == fields
    first = result["differences"][0]
    assert first["saved"] == BASE[fields[0]] if fields[0] not in ("precision", "optimizer") else True
    assert result["effective_batch"] == "unchanged"


def test_accumulation_changed_with_the_effective_batch_unchanged():
    result = rc.compare(_snapshot(**BASE)["fields"], _snapshot(**{**BASE, "grad_accum": 8, "micro_batch_size": 4})["fields"])
    assert _diff_fields(result) == ["grad_accum", "micro_batch_size"] and result["effective_batch"] == "unchanged"


def test_an_elastic_world_size_change_that_keeps_the_global_batch():
    result = rc.compare(_snapshot(**BASE)["fields"], _snapshot(**{**BASE, "data_parallel_size": 4, "grad_accum": 2})["fields"])
    assert _diff_fields(result) == ["grad_accum", "data_parallel_size"] and result["effective_batch"] == "unchanged"


def test_a_changed_global_batch_is_named():
    result = rc.compare(_snapshot(**BASE)["fields"], _snapshot(**{**BASE, "data_parallel_size": 4})["fields"])
    assert _diff_fields(result) == ["data_parallel_size", "global_batch_size"]
    assert result["effective_batch"] == "changed"
    entry = next(d for d in result["differences"] if d["field"] == "global_batch_size")
    assert (entry["saved"], entry["current"]) == (64, 128) and "samples" in entry["unit"]


def test_declared_changes_are_kept_visible_and_out_of_the_differences():
    result = rc.compare(_snapshot(**BASE)["fields"], _snapshot(**{**BASE, "learning_rate": 5e-5})["fields"],
                        allowed=["learning_rate", "no_such_field"])
    assert result["differences"] == [] and result["allowed"] == [
        {"field": "learning_rate", "group": "optimizer", "saved": 1e-4, "current": 5e-5,
         "unit": rc.FIELDS["learning_rate"][1]}]


def test_a_saved_effective_setting_wins_over_a_stale_requested_one():
    """Megatron-LM's check_checkpoint_args prefers the saved effective configuration over a stale legacy argument;
    `torch.optim.Optimizer.load_state_dict` restores every group's hyperparameters, so a script that asks for a new
    rate trains on the saved one. The snapshot taken after the load reads the live optimizer: no difference with the
    checkpoint, and the request that did not take effect is listed under `overridden`. A genuine change (the
    accumulation, which nothing restores) stays a difference."""
    model = nn.Linear(3, 2)
    saved_opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    saved = rc.training_config(optimizer=saved_opt, grad_accum=4)
    resumed = torch.optim.AdamW(model.parameters(), lr=2e-4)
    resumed.load_state_dict(copy.deepcopy(saved_opt.state_dict()))
    current = rc.training_config(optimizer=resumed, grad_accum=8, requested={"learning_rate": 2e-4})
    assert current["overridden"] == [{"field": "learning_rate", "requested": 2e-4, "effective": 1e-4}]
    assert _diff_fields(rc.compare(saved["fields"], current["fields"])) == ["grad_accum"]


def test_the_sidecar_round_trips_beside_a_file_and_inside_a_folder(tmp_path):
    snap = _snapshot(**BASE)
    for target in (tmp_path / "ckpt.pt", tmp_path / "checkpoint-5"):
        if target.suffix != ".pt":
            target.mkdir()
        entry = rc.write_sidecar(target, snap, rank=0, world_size=2, attempt="a1", after_step=4)
        assert entry["sidecar"] == "written" and entry["fields"] == len(snap["fields"])
        body, why = rc.read_sidecar(target, rank=0)
        assert why is None and body["fields"] == snap["fields"] and body["after_step"] == 4 and body["id"] == entry["id"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint-5", "ckpt.pt.tensorquill-config.rank0.json"]


def test_a_rank_with_no_sidecar_of_its_own_reads_the_lowest_rank(tmp_path):
    for rank in (3, 1):
        rc.write_sidecar(tmp_path, _snapshot(grad_accum=rank), rank=rank, world_size=4, attempt="a", after_step=9)
    body, why = rc.read_sidecar(tmp_path, rank=7)
    assert why is None and body["rank"] == 1 and body["fields"] == {"grad_accum": 1}


@pytest.mark.parametrize("content, why", [
    (b"{not json", "corrupt"),
    (json.dumps({"tensorquill_config": 99, "id": "0" * 16, "fields": {}}).encode(), "version"),
    (json.dumps({"tensorquill_config": 1, "id": "0" * 16, "fields": {"grad_accum": "eight"}}).encode(), "corrupt"),
    (json.dumps([1, 2]).encode(), "corrupt"),
    (b"{" + b" " * (rc.SIDECAR_MOST_BYTES + 1) + b"}", "too_large"),
    (pickle.dumps({"fields": {"grad_accum": 2}}), "corrupt"),
])
def test_a_sidecar_that_cannot_be_trusted_is_unavailable(tmp_path, content, why):
    (tmp_path / "tensorquill-config.rank0.json").write_bytes(content)
    assert rc.read_sidecar(tmp_path, rank=0) == (None, why)


def test_no_sidecar_reads_unavailable(tmp_path):
    assert rc.read_sidecar(tmp_path, rank=0) == (None, "no_sidecar")
    assert rc.read_sidecar(tmp_path / "missing.pt", rank=0) == (None, "no_sidecar")


def _row(step: int, attempt: int, **more: Any) -> dict[str, Any]:
    return {"schema_version": 1, "run_id": "cfg", "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
            "grad_norm": 1.0 + 0.01 * (step % 3), **more}


FULL = {"model": {"tensors": 2, "keys": ["model"]}, "optimizer": {"entries": 2, "param_groups": 1, "keys": ["optimizer"]},
        "scheduler": {"last_epoch": 10, "keys": ["scheduler"]}}


def _load(saved: dict[str, Any], current: dict[str, Any], *, components=FULL, allowed=(), after_step=9,
          attempt="1") -> dict[str, Any]:
    return {"load": {"components": components, "resume_config": {
        "v": 1, "state": "read", "checkpoint": {"id": "ab" * 8, "after_step": after_step, "attempt": attempt, "rank": 0,
                                                 "world_size": 1},
        "saved": saved["fields"], "saved_sources": saved["sources"], "current": current["fields"],
        "current_sources": current["sources"], "allowed": list(allowed)}}}


def _save(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {"save": {"components": FULL, "after_step": 9, "resume_config": {
        "v": 1, "id": "ab" * 8, "digest": rc.digest(snapshot["fields"]), "fields": len(snapshot["fields"]),
        "sidecar": "written"}}}


def run_records(change: dict[str, Any] | None = None, *, components=FULL, allowed=(), unavailable: str | None = None,
                second_change: dict[str, Any] | None = None, first_upto: int = 10) -> list[dict[str, Any]]:
    """Ten steps of attempt 1 with a save after step 9 (`first_upto` steps in all), then attempt 2 resumed at step 10
    with a load of it whose configuration is BASE changed by `change`, to step 19; with `second_change`, a third
    attempt resumed at 15."""
    saved = _snapshot(**BASE)
    records = [_row(s, 1) for s in range(first_upto)]
    records[9]["checkpoint"] = _save(saved)
    resumed = [_row(s, 2) for s in range(10, 20)]
    if unavailable is not None:
        resumed[0]["checkpoint"] = {"load": {"components": components, "resume_config": {
            "v": 1, "state": "unavailable", "why": unavailable, "current": saved["fields"],
            "current_sources": saved["sources"]}}}
    else:
        resumed[0]["checkpoint"] = _load(saved, _snapshot(**{**BASE, **(change or {})}), components=components,
                                         allowed=allowed)
    records += resumed
    if second_change is not None:
        records = records[:15]
        third = [_row(s, 3) for s in range(15, 20)]
        third[0]["checkpoint"] = _load(saved, _snapshot(**{**BASE, **second_change}), after_step=14)
        records += third
    return records


def _incident(evidence: dict[str, Any]) -> dict[str, Any] | None:
    return next((i for i in evidence["incidents"] if i["kind"] == KIND), None)


def test_a_changed_accumulation_at_a_resume_is_an_observation_at_the_first_resumed_step():
    evidence = tensorquill.build_evidence(run_records({"grad_accum": 8}))
    incident = _incident(evidence)
    assert incident is not None and incident["class"] == "observation" and incident["step"] == 10
    change = incident["changes"][0]
    assert (change["step"], change["rank"], change["attempt"]) == (10, 0, 2)
    assert change["checkpoint"]["after_step"] == 9 and change["checkpoint"]["id"] == "ab" * 8
    assert [d["field"] for d in change["differences"]] == ["grad_accum", "global_batch_size"]
    assert change["differences"][0]["saved"] == 4 and change["differences"][0]["current"] == 8
    assert change["effective_batch"] == "changed"
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert evidence["resume_config"]["loads"][0]["state"] == "differs"


def test_an_unchanged_resume_reads_checked_clean():
    evidence = tensorquill.build_evidence(run_records())
    assert _incident(evidence) is None
    assert evidence["kind_checks"][KIND]["value"] == "checked" and evidence["kind_checks"][KIND]["records"] == 1
    block = evidence["resume_config"]
    assert block["loads_compared"] == 1 and block["loads"][0]["state"] == "matched" and block["saves"] == 1


def test_declared_changes_raise_nothing_and_stay_visible():
    evidence = tensorquill.build_evidence(run_records({"learning_rate": 5e-5}, allowed=["learning_rate"]))
    assert _incident(evidence) is None
    load = evidence["resume_config"]["loads"][0]
    assert load["state"] == "allowed" and [a["field"] for a in load["allowed"]] == ["learning_rate"]


def test_a_weights_only_load_is_not_a_resume_and_raises_nothing():
    evidence = tensorquill.build_evidence(run_records({"optimizer": "sgd"}, components={"model": {"keys": ["model"]}}))
    assert _incident(evidence) is None
    load = evidence["resume_config"]["loads"][0]
    assert load["state"] == "weights_only" and [d["field"] for d in load["differences"]] == ["optimizer"]


@pytest.mark.parametrize("why", ["no_sidecar", "corrupt", "too_large", "version", "no_path", "error"])
def test_an_unavailable_comparison_is_never_read_as_checked(why):
    evidence = tensorquill.build_evidence(run_records(unavailable=why))
    assert _incident(evidence) is None
    check = evidence["kind_checks"][KIND]
    assert check["value"] == "unavailable" and check["check"] == "resume_config" and str(10) in check["reason"]
    assert evidence["resume_config"]["loads_unavailable"] == 1


def test_a_resume_with_no_load_recorded_after_saves_that_had_a_snapshot_is_unavailable():
    records = run_records()
    del records[10]["checkpoint"]
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"


def test_a_save_with_a_snapshot_carried_under_more_saves_counts_as_one_of_the_runs_saves():
    """A save that completed late rides on a later record's `more_saves`: its snapshot is one of the run's saves, so a
    resume with no load recorded after it reads unavailable, as after a save on its own record."""
    records = run_records()
    del records[10]["checkpoint"]
    late = {**records[9]["checkpoint"]["save"], "after_step": 8}
    records[9]["checkpoint"] = {"save": {"components": FULL, "after_step": 9}, "more_saves": [late]}
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"


def test_legacy_records_read_not_configured_and_raise_nothing():
    records = run_records({"grad_accum": 8})
    for record in records:
        for event in (record.get("checkpoint") or {}).values():
            event.pop("resume_config", None)
    evidence = tensorquill.build_evidence(records)
    assert _incident(evidence) is None and "resume_config" not in evidence
    assert evidence["kind_checks"][KIND]["value"] == "not_configured"


def test_a_malformed_recorded_snapshot_is_unavailable_not_a_crash():
    records = run_records()
    records[10]["checkpoint"]["load"]["resume_config"]["saved"] = {"grad_accum": "x" * 10_000}
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable" and _incident(evidence) is None


def test_repeated_attempts_each_judged():
    evidence = tensorquill.build_evidence(run_records({"grad_accum": 8}, second_change={"precision": "fp16-mixed"}))
    incident = _incident(evidence)
    assert incident["resumes"] == 2 and [c["step"] for c in incident["changes"]] == [10, 15]
    assert [d["field"] for d in incident["changes"][1]["differences"]] == ["precision"]


def test_the_rule_holds_the_prefix_rule():
    for records in (run_records({"grad_accum": 8}), run_records(unavailable="corrupt"),
                    run_records({"grad_accum": 8}, second_change={"optimizer": "sgd"})):
        assert _hold_the_prefix_rule(KIND, records) > 0


def test_a_learning_rate_change_also_reported_by_resume_lr_change_is_marked():
    records = run_records({"learning_rate": 5e-4}, first_upto=14)
    for record in records:
        record["lr"] = [1e-4 if record["attempt"] == 1 else 5e-4]
    evidence = tensorquill.build_evidence(records)
    kinds = {i["kind"] for i in evidence["incidents"]}
    assert {"resume_lr_change", KIND} <= kinds
    assert "resume_lr_change" in _incident(evidence)["changes"][0]["also_reported"]


def test_the_report_carries_the_incident_and_the_block(tmp_path):
    from test_judge_report import _read_back

    back, evidence, report = _read_back(tmp_path, run_records({"grad_accum": 8}))
    assert _incident(evidence) is not None and report["resume_config"] == evidence["resume_config"]
    assert back["resume_config"] == evidence["resume_config"]
    found = _incident(back)
    assert {k: v for k, v in found.items() if k not in ("sentence", "proven")} == _incident(evidence)


def test_the_snapshots_cross_the_flight_row_and_back_unchanged():
    """The save's and the load's `resume_config` travel inside `checkpoint_json`, the column the checkpoint field
    already has (protocol 8 unchanged): a record turned into an Arrow row and back is the record, and the evidence of
    the records read back is the evidence of the records."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        pytest.skip("the Arrow library is not installed")
    from tensorquill import flight

    records = run_records({"grad_accum": 8})
    back = [flight.row_to_record(flight.record_to_row(r)) for r in records]
    assert back[9]["checkpoint"] == records[9]["checkpoint"] and back[10]["checkpoint"] == records[10]["checkpoint"]
    assert _incident(tensorquill.build_evidence(back)) == _incident(tensorquill.build_evidence(records))


def test_the_mcp_view_names_the_changed_fields():
    """The MCP server's one shape of what an incident names gives, for this kind, the fields that differ at the first
    resume."""
    from tensorquill.mcp_render import _where

    incident = _incident(tensorquill.build_evidence(run_records({"grad_accum": 8})))
    assert _where(incident)["fields"] == ["grad_accum", "global_batch_size"]


def test_a_scheduler_created_again_instead_of_restored_is_resume_lr_change_not_a_configuration_difference():
    """A scheduler made anew at a resume instead of restored keeps its policy, warm-up, total steps and configured rate,
    so the configuration is the same; what changed is the scheduled rate of the step, which `resume_lr_change` judges.
    Live objects on both sides: a warm-up and linear decay schedule stepped ten times and saved, then a fresh one over
    the restored optimizer, which starts the warm-up again. The first attempt ran on past the save, so the rate of the
    resumed steps has one to be compared with."""
    torch.manual_seed(0)
    settings = dict(grad_accum=4, micro_batch_size=8, data_parallel_size=1)
    model = nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    def schedule(step):
        return min(1.0, (step + 1) / 5) * max(0.0, 1 - step / 40)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    rates = []
    for step in range(14):
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        rates.append(optimizer.param_groups[0]["lr"])
        scheduler.step()
        if step == 9:
            saved = rc.training_config(optimizer, scheduler, model, **settings)
            state = copy.deepcopy(optimizer.state_dict())
    model2 = nn.Linear(4, 4)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    optimizer2.load_state_dict(state)
    scheduler2 = torch.optim.lr_scheduler.LambdaLR(optimizer2, schedule)
    current = rc.training_config(optimizer2, scheduler2, model2, **settings)
    assert rc.compare(saved["fields"], current["fields"])["differences"] == []
    resumed_rates = []
    for _ in range(10):
        resumed_rates.append(optimizer2.param_groups[0]["lr"])
        scheduler2.step()
    records = [_row(s, 1, lr=[rates[s]]) for s in range(14)]
    records[9]["checkpoint"] = _save(saved)
    resumed = [_row(10 + i, 2, lr=[resumed_rates[i]]) for i in range(10)]
    resumed[0]["checkpoint"] = _load(saved, current)
    evidence = tensorquill.build_evidence(records + resumed)
    kinds = [i["kind"] for i in evidence["incidents"]]
    assert "resume_lr_change" in kinds and KIND not in kinds, kinds
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert evidence["resume_config"]["loads"][0]["state"] == "matched"


def test_the_summary_names_the_fields():
    summary = ev.incident_summary(tensorquill.build_evidence(run_records({"grad_accum": 8})))
    assert "grad_accum 4 -> 8" in summary and "checkpoint saved after step 9" in summary


def _train(session: Any, model: nn.Module, optimizer: Any, steps: range) -> None:
    for _ in steps:
        loss = model(torch.randn(4, 3)).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def test_a_rollback_in_one_process_compares_with_the_checkpoint_loaded_not_the_newest_save(tmp_path):
    """Two saves (steps 4 and 9) with different accumulation; the older is loaded at step 10. The comparison is with
    the older one's configuration, read from its own sidecar, never with the newest save."""
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="roll", sink=sink, heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    paths = {}
    for accum, upto in ((2, range(5)), (4, range(5, 10))):
        _train(session, model, optimizer, upto)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
        paths[accum] = tmp_path / f"step{upto[-1]}.pt"
        torch.save(state, paths[accum])
        session.checkpoint(state, event="save", path=paths[accum],
                           resume_config=tensorquill.training_config(optimizer=optimizer, grad_accum=accum))
    state = torch.load(paths[2], weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    session.checkpoint(state, event="load", path=paths[2],
                       resume_config=tensorquill.training_config(optimizer=optimizer, grad_accum=4))
    _train(session, model, optimizer, range(3))
    session.close()
    load = next(r for r in sink.records if "load" in (r.get("checkpoint") or {}))["checkpoint"]["load"]
    assert load["resume_config"]["saved"]["grad_accum"] == 2 and load["resume_config"]["checkpoint"]["after_step"] == 4
    incident = _incident(tensorquill.build_evidence(sink.records))
    assert incident is not None and incident["changes"][0]["differences"][0]["field"] == "grad_accum"


def test_without_the_option_nothing_is_written_and_no_key_is_added(tmp_path):
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="plain", sink=sink, heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    _train(session, model, optimizer, range(3))
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    session.checkpoint(state, event="save")
    session.checkpoint_files(tmp_path, event="save")
    session.checkpoint(state, event="load")
    _train(session, model, optimizer, range(2))
    session.close()
    assert list(tmp_path.iterdir()) == []
    assert "resume_config" not in json.dumps(sink.records)
    assert tensorquill.build_evidence(sink.records)["kind_checks"][KIND]["value"] == "not_configured"


def test_a_failing_sidecar_write_or_read_never_raises_into_training(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="fails", sink=sink, heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    _train(session, model, optimizer, range(2))

    def broken(*_: Any, **__: Any) -> None:
        raise OSError(28, SECRET)

    monkeypatch.setattr(rc.os, "replace", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session.checkpoint({"model": model.state_dict()}, event="save", path=tmp_path / "c.pt",
                           resume_config={"grad_accum": 2})
        session.checkpoint({"model": model.state_dict()}, event="load", path=tmp_path / "c.pt",
                           resume_config={"grad_accum": 2})
        session.checkpoint({"model": model.state_dict()}, event="load", path=tmp_path / "c.pt",
                           resume_config=object())
    _train(session, model, optimizer, range(2))
    session.close()
    text = json.dumps(sink.records)
    assert SECRET not in text and '"sidecar": "failed"' in text and '"why": "no_sidecar"' in text


def test_planted_secrets_reach_no_stored_artifact(tmp_path, monkeypatch, capsys):
    """A secret in a nested setting, an object's repr, an unknown key, the environment and a path: none of it reaches
    the records file, the run manifest, the sidecar, the evidence, the report or the text the command line prints."""
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("TENSORQUILL_DIR", str(tmp_path / "out"))
    secret_dir = tmp_path / f"ckpt-{SECRET}"
    secret_dir.mkdir()
    (secret_dir / "optimizer.pt").write_bytes(b"")

    class Leaky:
        def __repr__(self) -> str:
            return SECRET

    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    session = tensorquill.init(model, run_id="redact", heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    _train(session, model, optimizer, range(3))
    given = {"grad_accum": 2, "token": SECRET, "optimizer": {"name": SECRET}, "seq_length": Leaky(),
             "logging_dir": str(secret_dir)}
    session.checkpoint_files(secret_dir, event="save", resume_config=given)
    session.checkpoint_files(secret_dir, event="load", resume_config={**given, "grad_accum": 4})
    _train(session, model, optimizer, range(2))
    session.close()
    from tensorquill import judge as jd

    stored = [p.read_text() for p in (tmp_path / "out").rglob("*") if p.is_file()]
    stored += [p.read_text() for p in secret_dir.iterdir()]
    records = ev.load_records(next((tmp_path / "out").glob("redact.rank0.jsonl")))
    evidence = tensorquill.build_evidence(records)
    stored += [json.dumps(evidence), json.dumps(jd.report_from_evidence(evidence, attempt=records[-1]["attempt"], last_step=records[-1]["step"],
                                                           steps=len(records))), ev.incident_summary(evidence)]
    stored.append(capsys.readouterr().out + capsys.readouterr().err)
    assert stored and all(SECRET not in text for text in stored)
    assert _incident(evidence) is not None
