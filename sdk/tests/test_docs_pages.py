"""Behaviour that the user pages (`sdk/README.md`, `sdk/AGENT_INSTRUCTIONS.md`) describe, run against the code, and the
values the pages state that are computed here from the code (the run ID's source words, the pinned Rerun version).
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import compact as compact_mod
from tensorquill import evidence
from tensorquill import evidence as ev
from tensorquill import mcp_server
from tensorquill import tracker
from tensorquill.identity import BOUNDS, MalformedRecordError, check

from _reader_helpers import flat, section


# --------------------------------------------------------------------------------------------------
# Lane AK-3 of wave AK: the run ID's source, and Rerun's usage analytics.
#
# 1. Dual-MCP correlation. The source words the agent instructions list are exactly the words the code
#    can write (read from `tracker.py` itself, so a later change to either side fails here), and a
#    capture `tensorquill.init` writes on the CPU has the run ID where it is read from.
# 2. Rerun's usage analytics: the README's telemetry statement names the Rerun version the extra pins.
# --------------------------------------------------------------------------------------------------


SDK = Path(__file__).resolve().parents[1]
AGENT = (SDK / "AGENT_INSTRUCTIONS.md").read_text(encoding="utf-8")
README = (SDK / "README.md").read_text(encoding="utf-8")
PYPROJECT = (SDK / "pyproject.toml").read_text(encoding="utf-8")

DUAL_MCP = "With a W&B or MLflow MCP server beside TensorQuill"


# --- 1. The source words the code can write -----------------------------------------------------


def written_source_words() -> set[str]:
    """Every source word `tracker.py` can return beside a run ID, read from its text: the second item
    of each two-item `return` in `_resolve_here` (the whole order: explicit, a tracker, the launcher,
    generated) and in `tracker_run_id` (the trackers). `RunInfo.source` and the manifest's
    `run_id_source` are this word (`capture.py` passes `run.source` to `build_manifest`)."""
    tree = ast.parse(Path(tracker.__file__).read_text(encoding="utf-8"))
    words: set[str] = set()
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        if function.name not in ("_resolve_here", "tracker_run_id"):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple) and len(node.value.elts) == 2:
                second = node.value.elts[1]
                if isinstance(second, ast.Constant) and isinstance(second.value, str):
                    words.add(second.value)
    return words


@pytest.fixture
def no_tracker(monkeypatch):
    """No tracker run, no launcher ID: the order falls through to a generated ID."""
    for name in ("MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "SLURM_STEP_ID"):
        monkeypatch.delenv(name, raising=False)
    for module in ("mlflow", "wandb"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    return monkeypatch


def fake_wandb(run_id: str) -> types.ModuleType:
    module = types.ModuleType("wandb")
    module.run = types.SimpleNamespace(id=run_id, project="tracker-project", name="tracker-name", group=None)
    return module


def fake_mlflow(run_id: str) -> types.ModuleType:
    module = types.ModuleType("mlflow")
    active = types.SimpleNamespace(info=types.SimpleNamespace(run_id=run_id, run_name="tracker-name"))
    module.active_run = lambda: active
    return module


def resolved_word(case: str, monkeypatch) -> str:
    if case == "explicit":
        return tracker._resolve_here(0, "given-by-the-job")[1]
    if case == "env":
        monkeypatch.setenv("MLFLOW_RUN_ID", "0123456789abcdef0123456789abcdef")
    elif case == "mlflow":
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow("fedcba9876543210fedcba9876543210"))
    elif case == "wandb":
        monkeypatch.setitem(sys.modules, "wandb", fake_wandb("abc123xy"))
    elif case == "launcher":
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "job-7")
    return tracker._resolve_here(0)[1]


CASES = ("explicit", "env", "mlflow", "wandb", "launcher", "generated")


def test_each_branch_of_the_order_writes_one_of_the_words_read_from_the_code(no_tracker):
    """Code only (passes before the documentation): the words read from `tracker.py` are the words
    its branches really return, one for each branch."""
    seen = {}
    for case in CASES:  # each branch run alone, with nothing else in the environment
        with pytest.MonkeyPatch.context() as alone:
            for name in ("MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "SLURM_STEP_ID"):
                alone.delenv(name, raising=False)
            for module in ("mlflow", "wandb"):
                alone.delitem(sys.modules, module, raising=False)
            seen[case] = resolved_word(case, alone)
    assert seen == {case: case for case in CASES}
    assert set(seen.values()) == written_source_words()
    assert len(set(seen.values())) == len(CASES)


def listed_source_words() -> list[str]:
    """The words the dual-MCP section lists, one bullet each: `- \\`word\\`: ...`."""
    return re.findall(r"^- `([a-z_]+)`", section(AGENT, DUAL_MCP), flags=re.M)


def test_the_instructions_list_exactly_the_source_words_the_code_can_write():
    listed = listed_source_words()
    assert len(listed) == len(set(listed)), listed
    assert set(listed) == written_source_words()


# --- 1. The keys a capture really has ------------------------------------------------------------


@pytest.fixture(scope="module")
def capture(tmp_path_factory) -> dict[str, Any]:
    """A tiny CPU run as `tensorquill.init` writes it under a W&B run, with one planted loss spike, and
    what the evidence files and the MCP tools say of it."""
    out = tmp_path_factory.mktemp("ak3")
    patch = pytest.MonkeyPatch()
    try:
        for name in ("MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "TENSORQUILL_NAME"):
            patch.delenv(name, raising=False)
        patch.delitem(sys.modules, "mlflow", raising=False)
        patch.setitem(sys.modules, "wandb", fake_wandb("abc123xy"))
        patch.chdir(out)
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        session = tensorquill.init(model, every=1, project="demo")
        for step in range(80):
            loss = ((model(torch.randn(16, 8)) - torch.randn(16, 1)) ** 2).mean()
            if step == 60:
                loss = loss * 500
            optimizer.zero_grad()
            loss.backward()
            session.log({"loss": loss.detach()})
            optimizer.step()
        session.close()
    finally:
        patch.undo()
    folder = out / "tensorquill-out"
    records = folder / "abc123xy.rank0.jsonl"
    evidence = ev.build_evidence(records)
    path = ev.write_evidence(evidence, folder / "abc123xy.rank0.evidence.json")
    compact = compact_mod.compact_evidence(evidence)

    def call(name: str, **arguments: Any) -> dict[str, Any]:
        reply = mcp_server.call_tool(mcp_server.Source(path), 1, {"name": name, "arguments": arguments})
        assert reply["result"]["isError"] is False, reply
        return json.loads(reply["result"]["content"][0]["text"])

    listed = call("list_incidents")
    first = listed["incidents"][0]["id"]
    return {
        "manifest": json.loads((folder / "abc123xy.run.json").read_text(encoding="utf-8")),
        "evidence": evidence, "compact": compact,
        "list_incidents": listed, "get_incident": call("get_incident", id=first),
        "list_runs": call("list_runs"),
    }


def test_the_capture_has_the_run_id_where_the_instructions_say(capture):
    """Code only (passes before the documentation): where the run ID and its source really are."""
    assert capture["manifest"]["run_id"] == "abc123xy" and capture["manifest"]["run_id_source"] == "wandb"
    for document in (capture["evidence"], capture["compact"]):
        assert document["run_id"] == "abc123xy" and document["run"]["run_id"] == "abc123xy"
    assert capture["list_incidents"]["source"]["run_id"] == "abc123xy"
    assert capture["get_incident"]["source"]["run_id"] == "abc123xy"
    assert capture["list_runs"]["runs"][0]["run_id"] == "abc123xy"
    assert "loss" in capture["get_incident"]["incident"]["scalars"]
    # The gap the page states: the source word is in the run manifest only, in no evidence file and in
    # no tool's answer. If a later change adds it there, this fails and the page must say so.
    for document in (capture["evidence"], capture["compact"], capture["list_incidents"], capture["get_incident"],
                     capture["list_runs"]):
        assert "run_id_source" not in json.dumps(document, default=str)
    # The `source` of a tool's answer is where the evidence was read, and a run's `source` in
    # `list_runs` is where the run is kept: neither is where the run ID came from.
    assert capture["list_incidents"]["source"]["kind"] == "evidence"
    assert capture["list_runs"]["runs"][0]["source"] == "local"
    assert '"TENSORQUILL_RUN_ID": payload["run_id"]' in (SDK / "src" / "tensorquill" / "trigger.py").read_text()


# --- 2. Rerun's usage analytics ------------------------------------------------------------------


def pinned_rerun() -> str:
    found = re.search(r'"rerun-sdk==([0-9.]+)"', PYPROJECT)
    assert found, "the rerun extra no longer pins rerun-sdk"
    return found.group(1)


def test_the_telemetry_statement_names_the_rerun_version_the_extra_pins():
    text = flat(section(README, "No telemetry"))
    # Read in Rerun's source at the version the extra pins: a new pin needs a new reading.
    assert f"Rerun {pinned_rerun()}" in text


# --------------------------------------------------------------------------------------------------
# Wave AS, the merge's seams, as the code has them:
#
# - Lane AS-6 bounded a scalar-only record's `seq` at Int64 in `identity.check`.
# - Lane AS-1 made Python's `ranks_unknown` list the lowest 1,000 ranks and count the others.
# - Lane AS-3 changed what `examples/gpu_system_check.py` holds the data wait to.
# --------------------------------------------------------------------------------------------------


# --- Lane AS-6's seam: a `seq` past Int64 ------------------------------------------------------------


def test_identity_check_bounds_seq_at_int64():
    scalar = {"schema_version": 2, "record": "scalars", "rank": 0, "attempt": 1, "step": 3, "scalars": {"a": 1.0}}
    check({**scalar, "seq": BOUNDS["seq"][0]})
    with pytest.raises(MalformedRecordError) as refused:
        check({**scalar, "seq": BOUNDS["seq"][0] + 1})
    reason = "a scalar-only record needs a seq, an integer of 0 or more that Int64 holds"
    assert reason in str(refused.value)


# --- Lane AS-1's seam: Python's `ranks_unknown` -------------------------------------------------------


def test_python_lists_the_lowest_thousand_ranks():
    assert evidence.LISTED_RANKS == 1_000


# --- Lane AS-3's seam: the system check's data wait ---------------------------------------------------


def test_the_system_check_holds_the_data_wait_to_15_ms_on_98_percent_of_steps():
    script = (SDK / "examples" / "gpu_system_check.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--wait-slack-ms", type=float, default=15.0' in script and "WITHIN_SLACK = 0.98" in script


# --------------------------------------------------------------------------------------------------
# Wave AO's seam (lane AO-S): what no lane of wave AO could test alone, on the joined tree.
# --------------------------------------------------------------------------------------------------


def _step(attempt: int, step: int, run_id: str = "r", **more) -> dict:
    return {"schema_version": 1, "run_id": run_id, "rank": 0, "attempt": attempt, "step": step, **more}


def _point(attempt: int, step: int, seq: int, run_id: str = "r", **scalars) -> dict:
    return {"schema_version": 2, "record": "scalars", "run_id": run_id, "rank": 0, "attempt": attempt,
            "step": step, "seq": seq, "scalars": scalars}


def _compared_run(run_id: str, late: bool, whole: bool) -> list[dict]:
    """A run long enough to compare. Attempt 20 logs `val` at step 31 and trains steps 35 to 99;
    attempt 10 trained steps 0 to 29 (`whole=False`, kept below 35) or 40 to 45 (`whole=True`,
    rolled back whole), and with `late` its own late `val` at 31 follows, far off. The newer
    attempt's point stands, so a run with the late point trains as one without it."""
    trained = range(40, 46) if whole else range(30)
    rows = [_step(10, s, run_id, scalars={"loss": 1.0, "val": 2.0}) for s in trained]
    rows.append(_point(20, 31, 0, run_id, val=2.0))
    rows += [_step(20, s, run_id, scalars={"loss": 1.0, "val": 2.0}) for s in range(35, 100)]
    if late:
        rows.append(_point(10, 31, 0, run_id, val=999.0))
    return rows


def test_log_refuses_those_values_and_one_warning_names_the_first_left_out(tmp_path):
    """`log` refuses a value it cannot read, naming the key, and a value whose copy off the device fails is left out
    with one warning naming the first; two such values, in two records."""
    torch = pytest.importorskip("torch")
    import tensorquill
    from tensorquill.sink import JsonlSink

    class _Unreadable(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is torch.stack:
                raise RuntimeError("stand-in: the copy off the device failed")
            return super().__torch_function__(func, types, args, kwargs or {})

    path = tmp_path / "r.rank0.jsonl"
    session = tensorquill.init(torch.nn.Linear(2, 2), run_id="r", sink=JsonlSink(path), heartbeat_seconds=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PyTorch's own warning that nested tensors are a prototype
        nested = torch.nested.nested_tensor([torch.ones(1), torch.ones(2)])
    for value, said in ((torch.tensor(1.0, device="meta"), "x: the tensor is on meta, which holds no values"),
                        (nested, "x: the tensor is a nested tensor"),
                        (torch.ones(1).to_sparse(), "x: the tensor is a sparse_coo tensor, not a dense one")):
        for step in (None, 3):
            with pytest.raises(ValueError, match=said):
                session.log({"x": value}, step=step)
    session.log({"a/kept": 0.5, "a/bad": 1.0}, step=1)
    session._scalar_records[-1]["scalars"]["a/bad"] = torch.tensor(2.0).as_subclass(_Unreadable)
    session.log({"b/bad": 1.0}, step=2)
    session._scalar_records[-1]["scalars"]["b/bad"] = torch.tensor(2.0).as_subclass(_Unreadable)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        session.close()
    left_out = [str(w.message) for w in told if "left out the value" in str(w.message)]
    assert len(left_out) == 1 and "'a/bad'" in left_out[0]
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["step"], r["scalars"]) for r in lines if r.get("record") == "scalars"] == [(1, {"a/kept": 0.5})]
    assert path.with_name("r.rank0.end.json").exists()


def test_a_run_id_is_refused_or_fitted_by_its_bytes_and_characters():
    from tensorquill import manifest

    assert manifest.RUN_ID_MAX_BYTES == 171
    assert manifest.run_id_problem("a" * 172) and manifest.run_id_problem("a" * 171) is None
    assert manifest.run_id_problem("x" + chr(0xDCFF)) and manifest.conform_run_id("x" + chr(0xDCFF)) == "x-"
    for refused, fitted in (("a/b", "a-b"), ("a\\b", "a-b"), ("C:x", "C-x"), ("a\nb", "a-b"), ("a\x00b", "a-b"),
                            (".", "-"), ("..", "-")):
        assert manifest.run_id_problem(refused) and manifest.conform_run_id(refused) == fitted
    for taken in ("a..b", "exp 1", "résumé_7"):
        assert manifest.run_id_problem(taken) is None


def test_init_refuses_those_steps_as_the_page_says(tmp_path):
    torch = pytest.importorskip("torch")
    import tensorquill
    from tensorquill.sink import JsonlSink

    for given, raised in (({"start_step": -1}, ValueError), ({"start_step": True}, TypeError),
                          ({"start_step": 1.0}, TypeError), ({"every": 0}, ValueError), ({"every": True}, TypeError),
                          ({"every": 2.0}, TypeError)):
        path = tmp_path / "s.rank0.jsonl"
        with pytest.raises(raised):
            tensorquill.init(torch.nn.Linear(2, 2), run_id="s", sink=JsonlSink(path), heartbeat_seconds=None, **given)
        assert path.read_text() == ""


@pytest.mark.parametrize("recorded", ["nan", "inf", None, True, 10**400])
def test_a_diversity_that_is_not_a_finite_number_is_taken_from_the_counts(recorded):
    """The diversity of step 10 is worked out from the counts: finite, and not the 0.9 the other steps recorded
    (the replaced test held the Rust detectors, since retired, to the same value)."""
    rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "step": step, "moe": {"router": [37, 1, 1, 1]},
             "moe_top_k": {"router": 1}, "moe_stats": {"router": {"diversity": recorded if step == 10 else 0.9}}}
            for step in range(30)]
    found = [s["diversity"] for s in evidence.build_evidence(rows)["samples"] if s["step"] == 10]
    assert len(found) == 1 and found[0] != 0.9 and math.isfinite(found[0])


def test_rows_load_records_resolved_lose_the_place_of_an_attempt_rolled_back_whole():
    """The limit the page states, run: the shape rolled back whole, as `load_records` resolves it."""
    from tensorquill.divergence import first_divergence

    a, b = (evidence.load_records(_compared_run(run_id, late, True), scalars=True) for run_id, late in (("a", True), ("b", False)))
    assert first_divergence(a, b)["first_exact_difference"] == {"step": 31, "series": 1}


def test_the_hugging_face_callback_keeps_the_pause_for_the_trainers_own_datasets_only():
    """The callback reads the datasets from the `Trainer` it holds (`huggingface._more_datasets_follow`),
    so a dictionary given to `evaluate()` alone is not among them: the page says so."""
    pytest.importorskip("transformers")
    from tensorquill.huggingface import _more_datasets_follow

    trainer = SimpleNamespace(eval_dataset={"a": [0], "b": [1]})
    assert _more_datasets_follow(trainer, {"eval_a_runtime": 0.1}) is True
    assert _more_datasets_follow(trainer, {"eval_b_runtime": 0.1}) is False
    assert _more_datasets_follow(SimpleNamespace(eval_dataset=[0]), {"eval_a_runtime": 0.1}) is False


def test_the_mcp_server_bounds_an_answer_at_50000_bytes():
    from tensorquill import mcp_server

    assert mcp_server.MAX_ANSWER_BYTES == 50_000
