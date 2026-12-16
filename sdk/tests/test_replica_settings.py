"""The ranks' numerical settings in a replica comparison: which settings differed between the ranks compared.

Whether healthy data-parallel replicas come out bit-identical depends on the numerical settings (deterministic
algorithms, cudnn.benchmark, TF32, the cuBLAS workspace), and ranks above 0 write theirs only to a local file the store
never sees. So each replica observation carries its rank's settings (`settings`, read by the capture on the training
thread at the observation's step), and the comparison names them on a step entry whose fingerprints drift, whose
signatures differ or whose settings differ, with `bitwise_expected`; a replica_drift incident from the observations
carries its step's as `numerical_settings`. Evidence only: no verdict reads them.

Here: the shared cases (`fixtures/replica/settings_cases.json`, written by hand from the rule) through
`compare_replicas`, the judge's kept comparison (equal to it at every look, a final step's share made again
included), the readers' words, the capture's record (with no device sync added to a step), two Gloo ranks with
different deterministic settings, and the judge's cross-rank object with settings answered 204 by the server's intake
and kept in the run's status.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import tensorquill
from tensorquill import evidence as ev
from tensorquill import judge as jd
from tensorquill import manifest

import test_judge_intake as intake
from _records import differences

FILE = Path(__file__).resolve().parent / "fixtures" / "replica" / "settings_cases.json"
DOCUMENT = json.loads(FILE.read_text(encoding="utf-8"))
TOLERANCE = DOCUMENT["tolerance"]
CASES = {name: case for name, case in DOCUMENT["cases"].items() if "records" in case}
DET = "torch.are_deterministic_algorithms_enabled()"


def test_the_cases_are_the_ones_named():
    assert sorted(DOCUMENT["cases"]) == sorted([
        "settings_same_on_drift", "settings_differ_on_drift", "settings_differ_without_drift_listed",
        "settings_one_rank_not_recorded", "settings_not_read_compared_as_value", "settings_change_mid_run",
        "settings_bitwise_expected_true", "settings_bitwise_false_when_warn_only",
        "settings_bitwise_false_when_benchmark_on", "settings_bitwise_false_when_torch_versions_differ",
        "settings_bitwise_false_when_device_names_differ", "settings_bitwise_false_when_tf32_differs",
        "settings_bitwise_false_when_matmul_precision_differs", "settings_env_variable_differs",
        "settings_kept_once_per_comparison", "settings_change_at_an_unlisted_step_dated_at_the_next_listed",
        "settings_object_accepted_by_intake",
    ])


def what_it_says(result: dict) -> dict:
    """Each step entry's place in the settings table (None for an entry that points at none), the table, and the
    incident's `numerical_settings` and `bitwise_expected` (where it has them)."""
    steps = [entry.get("settings") for entry in result["steps"]]
    incident = ev._replica_incident(ev._replica_object(result, TOLERANCE))
    return {"steps": steps, "table": result.get("settings", []), "incident": None if incident is None else {
        key: incident[key] for key in ("numerical_settings", "bitwise_expected") if key in incident}}


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_case_gives_what_the_rule_says(name):
    result = ev.compare_replicas([dict(r) for r in CASES[name]["records"]], tolerance=TOLERANCE)
    assert what_it_says(result) == CASES[name]["expected"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_judge_kept_comparison_is_compare_replicas_at_every_look(name):
    """The judge keeps each launch and step's share and makes a final step's share again from its kept facts; the
    settings are part of those facts. Fed rank by rank, a look after each row; then every rank ends, which makes
    every step final, and a late gathered spread makes each final share again from what was kept."""
    records = [dict(r) for r in CASES[name]["records"]]
    kept = jd.RunReplica(TOLERANCE)
    given: list[dict] = []
    for record in records:
        kept.take(record["rank"], [jd._replica_part(record)])
        given.append(record)
        assert differences(ev.compare_replicas(given, tolerance=TOLERANCE), kept.current(), name) == []
    kept.look_at({}, ended=[0, 1, 2])
    kept.current()
    for step in sorted({r["step"] for r in records}):
        spread = {"schema_version": 1, "run_id": records[0]["run_id"], "rank": 0, "attempt": records[0]["attempt"],
                  "step": step, "replica_spread": {"b": [0.0, 0.0]},
                  "replica_spread_scope": {"launch": records[0]["replica"]["launch"], "group": [0, 1, 2]}}
        kept.take(0, [jd._replica_part(spread)])
        given.append(spread)
        assert differences(ev.compare_replicas(given, tolerance=TOLERANCE), kept.current(), name) == []


def test_the_incident_and_the_summary_say_which_settings_differed():
    result = ev.compare_replicas([dict(r) for r in CASES["settings_differ_on_drift"]["records"]], tolerance=TOLERANCE)
    incident = ev._replica_incident(ev._replica_object(result, TOLERANCE))
    said = ev._describe(incident)
    # The fact only: what the settings promise, never that they explain the drift.
    assert said.endswith("; the ranks' numerical settings differed: torch.are_deterministic_algorithms_enabled();"
                         " these settings do not promise bitwise-equal results across ranks"), said
    same = ev.compare_replicas([dict(r) for r in CASES["settings_bitwise_expected_true"]["records"]], tolerance=TOLERANCE)
    said = ev._describe(ev._replica_incident(ev._replica_object(same, TOLERANCE)))
    assert said.endswith("; the ranks' numerical settings were the same (deterministic algorithms on and not"
                         " warn-only, cudnn.benchmark off, and no setting different between the ranks: these settings"
                         " promise bitwise-equal results across ranks)"), said
    old = ev.compare_replicas([dict(r) for r in CASES["settings_one_rank_not_recorded"]["records"]], tolerance=TOLERANCE)
    said = ev._describe(ev._replica_incident(ev._replica_object(old, TOLERANCE)))
    assert said.endswith("the numerical settings of rank 1 were not recorded (an older capture), so whether they"
                         " differed is not known"), said
    for word in ("cause", "because", "explain"):
        assert word not in said
    # Without drift the replica line of a summary names the step whose settings differ.
    quiet = ev.compare_replicas([dict(r) for r in CASES["settings_env_variable_differs"]["records"]], tolerance=TOLERANCE)
    check = ev.replica_kind_check({"value": "not_configured"}, ev._replica_object(quiet, TOLERANCE), all_ranks=True)
    line = ev.replica_line({"replica": ev._replica_object(quiet, TOLERANCE), "kind_checks": {"replica_drift": check}})
    assert ("the ranks' numerical settings differ at 1 step entry, the latest step 99 on"
            " os.environ.get('CUBLAS_WORKSPACE_CONFIG') (evidence only)") in line, line


def test_more_than_twenty_settings_that_differ_are_counted():
    base = CASES["settings_same_on_drift"]["records"]
    records = [json.loads(json.dumps(r)) for r in base]
    records[2]["replica"]["settings"].update({f"extra.{i:02}": {"value": i} for i in range(25)})
    result = ev.compare_replicas(records, tolerance=TOLERANCE)
    settings = result["settings"][result["steps"][0]["settings"]]
    assert len(settings["differ"]) == 20 and settings["differ_omitted"] == 5
    assert list(settings["differ"])[:2] == ["extra.00", "extra.01"]
    assert settings["differ"]["extra.00"] == {"0": None, "1": None, "2": {"value": 0}}


def test_the_judges_object_is_made_again_once_for_the_settings():
    """`made_with` names the settings' comparison, so an object made before it (without the key) is not taken as
    this judge's: `_object_covers_reports` reads the mark, and the object is made again at the first look."""
    made_with = jd.Judge.made_with.__get__(type("J", (), {"tolerance": 1e-6})())()
    assert made_with["numerical_settings"] == 2
    assert {k: v for k, v in made_with.items() if k != "numerical_settings"} == {
        "drift_tolerance": 1e-6, "duplicate_window": jd.DUPLICATE_WINDOW, "columns_not_read": 8, "activation_compare": 1,
        "whole_norms": 1}


# --- the capture -----------------------------------------------------------------------------


def test_observation_settings_reads_the_manifests_settings_and_three_more():
    found = manifest.observation_settings({"value": "cpu arm64"})
    assert set(manifest._read_numerical_settings()["settings"]) < set(found)
    assert found[manifest.TORCH_VERSION_SETTING] == {"value": str(torch.__version__)}
    assert found[manifest.THREADS_SETTING] == {"value": torch.get_num_threads()}
    assert found[manifest.DEVICE_NAME_SETTING] == {"value": "cpu arm64"}
    assert manifest.observation_settings(None)[manifest.DEVICE_NAME_SETTING] == {"not_read": "the device was not named"}
    before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert manifest.observation_settings()[DET] == {"value": True}
    finally:
        torch.use_deterministic_algorithms(before)


def test_observation_settings_leaves_the_warning_filters_alone(monkeypatch):
    """`catch_warnings` would swap the process's filters while another thread may warn: not used here (the manifest's
    read at `init` uses it, and keeps a read's warning beside its value)."""
    used: list[int] = []
    real = manifest.warnings.catch_warnings

    def counted(*args, **kwargs):
        used.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(manifest.warnings, "catch_warnings", counted)
    assert manifest.observation_settings()[DET] == {"value": torch.are_deterministic_algorithms_enabled()}
    assert used == []
    manifest.numerical_settings_block()
    assert used, "the manifest's read keeps a warning beside its value"


@pytest.fixture
def world1(tmp_path):
    dist = torch.distributed
    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group")
    from datetime import timedelta

    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store1"), 1), rank=0, world_size=1,
                            timeout=timedelta(seconds=15))
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def test_each_observation_carries_the_settings_of_its_own_step(world1):
    """Read at the step's end on the training thread, so a setting changed between two observations is seen at its
    own step, though both are written at the same flush."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="settings-step", sink=sink, replica_group=world1, every=8, replica_every=2,
                                   heartbeat_seconds=None, stack_seconds=None)
    before = torch.are_deterministic_algorithms_enabled()
    try:
        for step in range(6):
            if step == 2:
                torch.use_deterministic_algorithms(not before)
            opt.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            opt.step()
    finally:
        session.close()
        torch.use_deterministic_algorithms(before)
    seen = {r["step"]: r["replica"]["settings"] for r in sink.records if "replica" in r}
    assert sorted(seen) == [1, 3, 5]
    assert [seen[s][DET] for s in (1, 3, 5)] == [{"value": before}, {"value": not before}, {"value": not before}]
    assert seen[1][manifest.DEVICE_NAME_SETTING]["value"].startswith("cpu")
    assert seen[1][manifest.TORCH_VERSION_SETTING] == {"value": str(torch.__version__)}


class _Syncs(TorchDispatchMode):
    """Counts the ops that copy a device value to the host (`.item()`, `bool()`, `float()` of a tensor), the
    device sync a step must not gain. On the CPU no copy from a device can happen, so these are what a sync would be."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


class _Mixed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
        self.lin = nn.Linear(8, 1)

    def forward(self, x):
        return self.lin((x * self.norm).float()).pow(2).mean()


def test_the_16bit_names_and_the_settings_add_no_device_sync_to_a_step(world1):
    """The weight check reads each parameter's dtype on the host, and the observation reads the settings with
    attribute and environment reads: the steps of a mixed model with a weight check and an observation on every
    step copy no more device values to the host than the same loop without TensorQuill (the ring holds every step,
    so nothing is flushed inside the loop)."""
    def loop(model, mode):
        torch.manual_seed(1)
        data = [torch.randn(4, 8) for _ in range(6)]
        opt = torch.optim.SGD(model.parameters(), lr=1e-6)
        with mode:
            for x in data:
                opt.zero_grad()
                model(x).backward()
                opt.step()

    control = _Syncs()
    loop(_Mixed(), control)
    watched, model, sink = _Syncs(), _Mixed(), tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="sync", sink=sink, capture="full", weights=1, every=16,
                                   replica_group=world1, replica_every=1, heartbeat_seconds=None, stack_seconds=None)
    loop(model, watched)
    assert sink.records == []  # nothing flushed inside the loop
    session.close()
    assert watched.count == control.count, (watched.count, control.count)
    assert sink.records[-1]["weights_unchanged_16bit"] == ["norm"] and "settings" in sink.records[-1]["replica"]


_WORKER = """
import datetime, json, sys, time, warnings
from pathlib import Path
import torch, torch.distributed as dist
from torch import nn

rank, store_path, out_dir = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
dist.init_process_group("gloo", store=dist.FileStore(store_path, 2), rank=rank, world_size=2,
                        timeout=datetime.timedelta(seconds=15))
import tensorquill

if rank == 1:
    torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
model = nn.Linear(4, 2)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
sink = tensorquill.MemorySink()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    session = tensorquill.init(model, run_id="settings-gloo", sink=sink, every=4, replica_group=dist.group.WORLD,
                               replica_every=2, heartbeat_seconds=None, stack_seconds=None)
for i in range(4):
    opt.zero_grad()
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
    if i == 0 and getattr(session, "_launch_read", None) is not None:
        session._launch_read.done.wait(10)  # every observation carries the launch
    if rank == 1 and i == 2:
        with torch.no_grad():
            model.weight.add_(0.5)  # this rank's replica drifts from step 2 on
session.close()
(out_dir / f"rank{rank}.json").write_text(json.dumps(sink.records))
dist.destroy_process_group()
"""
SCRUBBED = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID",
            "SLURM_STEP_ID", "MLFLOW_RUN_ID", "TENSORQUILL_ENDPOINT", "TENSORQUILL_PROJECT", "TENSORQUILL_RUN_NAME")


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_two_gloo_ranks_with_different_deterministic_settings_name_them_on_the_drift(tmp_path):
    """Rank 1 alone has deterministic algorithms on, and its weight is moved at step 2. The drift raised at step 3
    names the setting, with each rank's value."""
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(_WORKER))
    env = {k: v for k, v in os.environ.items() if k not in SCRUBBED}
    env["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    source = str(Path(tensorquill.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])
    procs = [subprocess.Popen([sys.executable, str(script), str(rank), str(tmp_path / "store"), str(tmp_path)],
                              cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for rank in range(2)]
    logs = []
    try:
        logs = [proc.communicate(timeout=120)[0] for proc in procs]
    except subprocess.TimeoutExpired:
        for proc in procs:
            proc.kill()
        pytest.fail("a rank did not finish within 120 s")
    records = []
    for rank in range(2):
        path = tmp_path / f"rank{rank}.json"
        assert path.exists(), f"rank {rank} wrote nothing:\n{logs[rank][-3000:]}"
        records += json.loads(path.read_text())
    result = ev.compare_replicas(records)
    by_step = {entry["step"]: entry for entry in result["steps"]}
    table = result["settings"]
    assert by_step[1]["fingerprints"] == "agree" and by_step[1]["settings"] == by_step[3]["settings"] == 0
    assert len(table) == 1 and table[0]["step"] == 1 and table[0]["bitwise_expected"] is False
    assert table[0]["differ"][DET] == {"0": {"value": False}, "1": {"value": True}}
    assert by_step[3]["fingerprints"] == "drift"
    incident = ev._replica_incident(ev._replica_object(result, ev.DRIFT_TOLERANCE))
    assert incident["step"] == 3
    assert incident["numerical_settings"] == {"same": False, "differ": {DET: {"0": {"value": False}, "1": {"value": True}}}}
    assert "the ranks' numerical settings differed: torch.are_deterministic_algorithms_enabled()" in ev._describe(incident)


# --- the server's intake ---------------------------------------------------------------------


@intake.NEEDS_BINARY
def test_the_object_with_settings_is_taken_and_kept_by_the_intake(tmp_path):
    """The judge's cross-rank object with its settings table inside `replica`: answered 204, and the run's status
    holds the step entries and the table as sent. (The intake's shared cases hold the 204 for cargo too:
    `cross_rank_with_settings_in_replica` in `fixtures/one_engine/cases.json`.)"""
    obj = DOCUMENT["cases"]["settings_object_accepted_by_intake"]["object"]
    case = {"name": "settings", "server": {"token": "ok"},
            "steps": [intake_put(0), intake_put(1),
                      {"do": "put_cross_rank", "object": obj, "expect": {"status": 204}},
                      {"do": "watchdog", "expect": {"replica": True}}]}
    harness = intake.Harness(tmp_path, case)
    try:
        harness.start(case["server"]["token"])
        for step in case["steps"]:
            harness.do(step)
        status = json.loads((harness.store / "runs" / harness.run / "watchdog.json").read_text(encoding="utf-8"))
        assert status["replica"]["steps"] == obj["replica"]["steps"]
        assert status["replica"]["settings"] == obj["replica"]["settings"]
        assert status["replica"]["settings"][0]["differ"][DET]["2"] == {"value": True}
    finally:
        harness.stop()


def test_the_intakes_shared_case_sends_the_same_object():
    """`cross_rank_with_settings_in_replica` of the intake's shared cases, which cargo runs too, PUTs this object."""
    (case,) = [case for case in intake.DOCUMENT["cases"] if case["name"] == "cross_rank_with_settings_in_replica"]
    (step,) = [step for step in case["steps"] if step["do"] == "put_cross_rank"]
    assert step["object"] == DOCUMENT["cases"]["settings_object_accepted_by_intake"]["object"]
    assert step["expect"] == {"status": 204}


def intake_put(rank: int) -> dict:
    return next(step for case in intake.DOCUMENT["cases"] if case["name"] == "cross_rank_written_into_the_status"
                for step in case["steps"] if step["do"] == "put_report" and step.get("rank", 0) == rank)
