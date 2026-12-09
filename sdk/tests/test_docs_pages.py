"""Statements of the user pages (`sdk/README.md`, `sdk/RUN_ON_YOUR_JOB.md`, `sdk/AGENT_INSTRUCTIONS.md`,
`GPU_RUN_SHEET.md`) and of docstrings, each read as text and held beside the code, number or refusal it
describes.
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
# Lane AK-3 of wave AK: two documentation changes, each checked against the code.
#
# 1. Dual-MCP correlation (the plan's Phase 1 item 2; the architecture page, section 6). The agent
#    instructions tell a coding agent that also has the team's W&B or MLflow MCP server how to go from a
#    TensorQuill incident to the tracker's run: by the run ID, and only where the run ID came from that
#    tracker. The page names the keys a capture really has (read here from a capture `tensorquill.init`
#    writes on the CPU), and the source words it lists are exactly the words the code can write (read
#    from `tracker.py` itself, so a later change to either side fails here).
# 2. Rerun's usage analytics (the plan's Phase 7 item 4 and its risk table). The README says, beside the
#    no-telemetry statement and in the section that installs the `rerun` extra, that Rerun's own viewer
#    and command line send anonymous usage analytics unless `rerun analytics disable` is run, for the
#    Rerun version the extra pins.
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


def test_the_instructions_name_the_real_keys_and_files():
    text = section(AGENT, DUAL_MCP)
    for key in ("`run_id_source`", "`<run_id>.run.json`", "`runs/<run_id>/run.json`", "`run.run_id`",
                "`source.run_id`", "`TENSORQUILL_RUN_ID`", "`scalars`", "`list_incidents`", "`get_incident`"):
        assert key in text, key
    # The architecture page's `run.run_id_source` is not what the code writes: the page must not say it.
    assert "run.run_id_source" not in AGENT
    # The scalar mirror is lane AK-1's, documented there.
    assert "mirror_scalars" not in AGENT


def test_the_instructions_give_the_order_and_say_when_the_ids_do_not_match():
    text = flat(section(AGENT, DUAL_MCP))
    order = [text.index(phrase) for phrase in (
        "Find the incident in TensorQuill first", "Read the scalars recorded on the incident's step",
        "Only then, and only if you need more")]
    assert order == sorted(order)
    for phrase in ("exact run ID", "shares no credentials", "makes no call to a tracker",
                   "will not match", "say so", "do not guess", "Only read from the tracker",
                   "not the tracker's step"):
        assert phrase in text, phrase
    # The page's rule on outside services is narrowed for this one case, not contradicted.
    must_not = flat(section(AGENT, "What you must not do"))
    assert "Do not send the run's data, names or numbers to any outside service" in must_not
    assert "the run ID alone" in must_not


# --- 2. Rerun's usage analytics ------------------------------------------------------------------


def pinned_rerun() -> str:
    found = re.search(r'"rerun-sdk==([0-9.]+)"', PYPROJECT)
    assert found, "the rerun extra no longer pins rerun-sdk"
    return found.group(1)


@pytest.mark.parametrize("title", ["No telemetry", "Develop"])
def test_the_readme_gives_the_rerun_opt_out_beside_the_statement_and_the_extra(title):
    text = flat(section(README, title))
    assert "`rerun analytics disable`" in text
    if title == "Develop":  # the section that installs the extra
        assert "sdk/packaging/requirements.py dev rerun" in text


def test_the_telemetry_statement_says_what_was_verified_for_the_pinned_rerun():
    text = flat(section(README, "No telemetry"))
    # Read in Rerun's source at the version the extra pins: a new pin needs a new reading.
    assert f"Rerun {pinned_rerun()}" in text
    for phrase in ("TensorQuill itself sends nothing", "`FORCE_RERUN_ANALYTICS`", "`rerun analytics config`",
                   "writing an `.rrd` file", "web viewer"):
        assert phrase in text, phrase
    assert "have their own settings" not in text  # the sentence this one replaces


# --------------------------------------------------------------------------------------------------
# Lane AK-4 (wave AK): the loader delay, documented.
#
# The delay of one `next()` (bug list, section 14) was measured to be the interpreter's one owed full
# garbage collection, brought forward by the capture's per-flush allocations and run on the
# `tensorquill-writer` thread (the lane's findings, Nov 24, 2026). The coordinator chose, for the
# owner, to leave the collector alone and say so: TensorQuill changes no collector setting, and a
# user who needs the pause gone calls `gc.collect()` after `tensorquill.init(...)`. This pins that the
# README's "GPU memory, NVML and data wait" section, where a reader looking at one slow `data_wait`
# or `step_time` reads, says it, with the scope that was measured.
# --------------------------------------------------------------------------------------------------


def test_the_data_wait_section_says_what_the_one_slow_step_is_and_how_to_remove_it():
    text = flat(section(README, "GPU memory, NVML and data wait"))
    start = text.index("**One slow step from the garbage collector.**")
    passage = text[start:text.index("- **", start + 10)]
    # What runs it, and where.
    assert "full garbage collection" in passage and "`tensorquill-writer`" in passage
    assert "interpreter lock" in passage
    # The scope that was measured, with its limits.
    assert "once per run" in passage and "20,000 steps" in passage
    assert "45 to 110 ms" in passage and "Python 3.12" in passage
    assert "A100" in passage and "owes" in passage
    # The remedy is the user's, and TensorQuill sets nothing itself.
    assert "`gc.collect()` after `tensorquill.init(...)`" in passage
    assert "`gc.freeze()`" in passage and "never collected" in passage
    assert "TensorQuill does not change the collector's settings" in passage


# --------------------------------------------------------------------------------------------------
# Wave AK, the merge's seams: three statements the lanes left for the merge, each outside the
# lane that made it untrue or incomplete (bug list, section 20).
#
# - Lane AK-2 made a checkpoint folder's load read the `.safetensors` headers; the Accelerate
#   adapter's docstring and the agent instructions still described a folder as file names only.
# - Lane AK-3 put Rerun's analytics opt-out in the README; `RUN_ON_YOUR_JOB.md` introduces the
#   `rerun` extra and suggests the web viewer, which the opt-out does not reach, and said neither.
#
# Documents and a docstring only: no behaviour is tested here. The docstring is read from the
# adapter's source, not by importing it: the module imports `accelerate`, which the plain CI jobs do
# not install, and a page test should run there too.
# --------------------------------------------------------------------------------------------------


GUIDE = (SDK / "RUN_ON_YOUR_JOB.md").read_text()
INSTRUCTIONS = (SDK / "AGENT_INSTRUCTIONS.md").read_text()


def line_with(text: str, start: str) -> str:
    """The one line of a page that starts with `start`."""
    found = [line for line in text.splitlines() if line.startswith(start)]
    assert len(found) == 1, (start, len(found))
    return found[0]


def docstring_of(source: Path, function: str) -> str:
    """A top-level function's docstring, read from the file without importing it."""
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == function:
            return ast.get_docstring(node) or ""
    raise AssertionError(f"{function} is not a top-level function of {source.name}")


def test_the_accelerate_adapter_says_a_folder_load_reads_the_safetensors_headers():
    said = flat(docstring_of(SDK / "src" / "tensorquill" / "accelerator.py", "watch_accelerator"))
    assert "recorded from its file names (`session.checkpoint_files`)" in said
    # At a load the model's weights are compared too, from headers alone (lane AK-2).
    assert "at a load the model's tensors are also compared, from the folder's `.safetensors` headers alone" in said
    assert "no tensor is read" in said


def test_the_agent_instructions_say_what_entry_is_for_a_checkpoint_folder():
    bullet = line_with(INSTRUCTIONS, "- **`checkpoint_tensors`**")
    # A folder is no longer always unavailable: its `.safetensors` file or index is the entry.
    assert "for a checkpoint folder, `entry` is the `.safetensors` file or index that was read" in bullet
    assert "a checkpoint folder whose weights are not in readable `.safetensors` files" in bullet
    assert "(a checkpoint folder, an ambiguous source" not in bullet


def test_the_agent_instructions_say_the_judge_compares_duplicate_batches():
    """Since Nov 30, 2026 the judge (judge.py) compares the ranks' batch hashes and reports `ranks_compared`; the server
    only stores what it reports (audit_gemini.md F-28, AUDIT.md 5b)."""
    bullet = line_with(INSTRUCTIONS, "- The invariant `duplicate_batches`")
    assert "`duplicate_batches` is compared by the judge" in bullet
    assert "compared by the server" not in bullet and "the server did not compare" not in bullet


def test_the_guide_gives_reruns_opt_out_where_it_introduces_the_extra():
    extra = line_with(GUIDE, "- `rerun`:")
    assert "`rerun analytics disable`" in extra
    assert "TensorQuill sends none" in extra
    assert "README.md#no-telemetry" in extra


def test_the_guide_says_the_opt_out_does_not_reach_the_web_viewer():
    viewer = line_with(GUIDE, "The second command opens the recording in the Rerun viewer.")
    assert "`rerun --web-viewer <file>.rrd`" in viewer
    assert "`rerun analytics disable` does not reach the web viewer" in viewer
    assert "open the file in the native viewer" in viewer


# --------------------------------------------------------------------------------------------------
# Wave AS, the merge's seams: what the lanes left for the merge, each outside the lane that made
# it untrue or incomplete.
#
# - Lane AS-6 bounded a scalar-only record's `seq` at Int64 in `identity.check`.
#   `WAVE_AF_CONTRACT.md` section 12 still said `seq` is not bounded there, and the README's identity
#   table, its streaming section and `WAVE_AL_CONTRACT.md` section 4.2 named no upper bound.
# - Lane AS-1 made Python's `ranks_unknown` list the lowest 1,000 ranks and count the others. The
#   README still said the Python run state names every rank, up to 100,000.
# - Lane AS-3 changed what `examples/gpu_system_check.py` holds the data wait and the NVML power
#   to. The row of `GPU_RUN_SHEET.md` still said the data wait equals the injected sleep.
#
# The pages are read as text, and each page statement stands beside the code's own number or refusal.
# --------------------------------------------------------------------------------------------------


ROOT = SDK.parent


# --- Lane AS-6's seam: the pages on a `seq` past Int64 ------------------------------------------------


def test_the_pages_say_identity_check_bounds_seq_at_int64_as_it_does():
    scalar = {"schema_version": 2, "record": "scalars", "rank": 0, "attempt": 1, "step": 3, "scalars": {"a": 1.0}}
    check({**scalar, "seq": BOUNDS["seq"][0]})
    with pytest.raises(MalformedRecordError) as refused:
        check({**scalar, "seq": BOUNDS["seq"][0] + 1})
    reason = "a scalar-only record needs a seq, an integer of 0 or more that Int64 holds"
    assert reason in str(refused.value)
    for words in ('`"record": "scalars"` and a `seq` that is an integer of 0 or more that Int64 holds |',
                  "or without a `seq` that is an integer of 0 or more that Int64 holds, is not valid",
                  "So is one whose `seq` is past Int64, the column's type; a reader of the local file refuses the "
                  "whole file on such a line, as on a negative step (`identity.check`, Nov 27, 2026)."):
        assert words in README, words


# --- Lane AS-1's seam: the README on Python's `ranks_unknown` ------------------------------------------


def test_the_readme_says_python_lists_the_lowest_ranks_and_counts_the_others():
    assert evidence.LISTED_RANKS == 1_000
    assert "its run state names every rank the status counts as never connected" not in README
    assert ("and its run state's `ranks_unknown` has the server's shape (Nov 27, 2026): the lowest 1,000 of its ranks "
            "listed, the others counted in `ranks_omitted`, and the whole count in its `detail`, over every rank the "
            "status counts as never connected, up to 100,000.") in README


# --- Lane AS-3's seam: the run sheet's row for the system check --------------------------------------


def test_the_run_sheet_says_what_the_system_check_holds_the_data_wait_and_power_to():
    row = [line for line in (ROOT / "GPU_RUN_SHEET.md").read_text(encoding="utf-8").splitlines()
           if line.startswith("| system-check |")]
    assert len(row) == 1
    assert "data wait equals a known injected sleep" not in row[0]
    assert ("TensorQuill's data wait is at most 15 ms over a known injected sleep plus the loader's own delay, "
            "measured with capture off in the same run, on 98% of steps, and equals the script's own timer") in row[0]
    assert "power as medians over a steady window" in row[0]
    script = (SDK / "examples" / "gpu_system_check.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--wait-slack-ms", type=float, default=15.0' in script and "WITHIN_SLACK = 0.98" in script


# --------------------------------------------------------------------------------------------------
# Wave AO's seam (lane AO-S): what no lane of wave AO could test alone, on the joined tree.
#
# 4. The pages: each sentence the seam wrote or removed, read as the page has it, beside the code it
#    describes (`sdk/README.md`, `sdk/RUN_ON_YOUR_JOB.md`, the bake-off's README and `WAVE_AL_CONTRACT.md`).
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


def _flat(text: str) -> str:
    return " ".join(text.split())


def _page(relative: str) -> str:
    path = ROOT / relative
    if not path.exists():
        pytest.skip(f"no {relative} in this checkout")
    return path.read_text(encoding="utf-8")


def _section(text: str, start: str, end: str) -> str:
    return _flat(text[text.index(start):text.index(end)])


def _readme(start: str, end: str) -> str:
    return _section(_page("sdk/README.md"), start, end)


WHAT_IS_BUILT = ("## What is built\n", "\n## Support: what is captured")
STREAMING = ("## Streaming to an ingest server\n", "\n## Detector benchmark on 64 ranks")
DETECTORS = ("## Detectors in the server\n", "\n## Compact evidence and the trigger")
DATA_WAIT = ("## GPU memory, NVML and data wait\n", "\n## Projects, run names and comparing runs")
COMPARING = ("## Projects, run names and comparing runs\n", "\n## Scalars mirrored from W&B and MLflow")
MIRROR = ("## Scalars mirrored from W&B and MLflow\n", "\n## Scalar-only records")
MCP = ("## For a coding agent: a read-only MCP server\n", "\n## A score, four measurements")
PLACED = ("## Records that cannot be placed, every rank's keys", "\n## Things to know")


def test_the_scalars_bullet_says_what_log_refuses_and_what_is_left_out():
    text = _flat(next(line for line in _page("sdk/README.md").splitlines() if line.startswith("- **`scalars`**")))
    for words in ("**A value it cannot read (Nov 26, 2026).** `log` refuses a tensor on `meta` (it holds no values), a "
                  "nested tensor and one that is not dense, such as a sparse one, with `ValueError` naming the key, "
                  "before anything is recorded, with or without `step=`.",
                  "A scalar-only record's tensor whose copy off the device fails when the record is written is left out "
                  "of the record, with one warning per session naming the first; the record's other values are kept, a "
                  "record left with no value is not written, and capture goes on: `flush()` and `close()` do not raise "
                  "from it, and `close()` writes the end marker."):
        assert words in text, words


def test_log_refuses_those_values_and_one_warning_names_the_first_left_out(tmp_path):
    """The two sentences above, run: the refusals' words, and two values whose copy fails, in two records."""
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


def test_the_run_id_row_says_what_is_refused_and_what_is_fitted():
    from tensorquill import manifest

    text = _readme(*WHAT_IS_BUILT)
    assert ("A `run_id=` that could name a file outside the output folder, one that holds `/`, `\\`, `:` or a control "
            "character or is `.` or `..`, is refused at `init` with `ValueError` before anything is opened (Nov 26, "
            "2026); one from the environment, a tracker or a launcher is made to fit instead, each such character, or "
            "the whole `.` or `..`, becoming `-`, with a warning. The Lightning callback passes its logger's run ID as "
            "`run_id=`, so there such an ID would be refused; MLflow's and W&B's run IDs hold none of these "
            "characters.") in text
    assert ("A run ID may hold at most 171 bytes in UTF-8 (`tensorquill.manifest.RUN_ID_MAX_BYTES`), so that every file "
            "named for it fits in 255, and no character UTF-8 cannot encode, as an environment variable holding bytes "
            "that are not UTF-8 gives (Dec 4, 2026): a `run_id=` that breaks either is refused at `init` the same way, "
            "and one from the environment, a tracker or a launcher is made to fit, each such character becoming `-` and "
            "a longer one cut to its first characters and `-` and 8 hex digits of its hash, with a warning.") in text
    assert manifest.RUN_ID_MAX_BYTES == 171
    assert manifest.run_id_problem("a" * 172) and manifest.run_id_problem("a" * 171) is None
    assert manifest.run_id_problem("x" + chr(0xDCFF)) and manifest.conform_run_id("x" + chr(0xDCFF)) == "x-"
    for refused, fitted in (("a/b", "a-b"), ("a\\b", "a-b"), ("C:x", "C-x"), ("a\nb", "a-b"), ("a\x00b", "a-b"),
                            (".", "-"), ("..", "-")):
        assert manifest.run_id_problem(refused) and manifest.conform_run_id(refused) == fitted
    for taken in ("a..b", "exp 1", "résumé_7"):
        assert manifest.run_id_problem(taken) is None


def test_the_streaming_section_says_what_the_sender_leaves_out_and_returns():
    text = _readme(*STREAMING)
    for words in ("So is a row of a version 2 record whose `seq` is null in a batch of protocol 5 (a version 2 record "
                  "that is not a whole scalar-only record, which this SDK's sender does not send), counted under `seq` "
                  "(Nov 26, 2026).",
                  "`tensorquill.flight.send_file(path, endpoint, run_id, rank)` sends the rest later, and returns whether "
                  "the server confirmed the whole file and holds every line of the run in it: False while a line of the "
                  "run was left out, False while the server's verdicts name a record of it conflict, gap, late, "
                  "unproven or dropped or do not account for every record it acknowledged (since Dec 5, 2026; [What "
                  "the server proves about an upload](#what-the-server-proves-about-an-upload)), and False when the "
                  "server refused a batch of it for good",
                  "A scalar-only line whose `seq` is not an integer of 0 or more is skipped and counted like a line whose "
                  "key cannot be stored, never sent as a step, and so is a line of schema version 2 with no "
                  '`"record": "scalars"` (Nov 26, 2026).',
                  "In `scalars`, an integer a float64 holds only rounded (past 2**53) is in the column as the nearest "
                  "float, which the store's readers read, and travels exact in `extra_json` too; a Boolean, which the "
                  "column leaves out, travels in `extra_json`. Both come back from the store as the file has them, a "
                  "Boolean after the column's entries (Nov 26, 2026)."):
        assert words in text, words


def test_the_placed_section_says_what_the_sender_leaves_out_and_what_init_refuses():
    text = _readme(*PLACED)
    for words in ("- `init` refuses a `start_step` that is not an integer of 0 or more and an `every` that is not an "
                  "integer of 1 or more, before anything is written: `TypeError` for a bool, a float or another type, "
                  "`ValueError` for one too small (Nov 26, 2026). `session.step(step=...)` takes the step as "
                  "`session.log(..., step=...)` does, a NumPy integer included, and refuses the rest at the call, before "
                  "anything of the step is recorded, as `TypeError` or `ValueError`;",
                  "Each of the four takes at most 2**63 - 1, the most Int64 holds, and raises `ValueError` past it",
                  "nor one whose key the stream cannot hold, nor a line of `schema_version` 2 that is not a whole "
                  'scalar-only record (no `"record": "scalars"`).',
                  "`close()` and `send_file` then return False, and `close()` says so in one line on stderr: "
                  "`sender.left_out_lines` counts such lines of the run in the part of the file the server confirmed, "
                  "and the `.offset` file keeps the count, so sending the file again says False too. A line that is not "
                  "JSON, or is another run's, is counted in `skipped_lines` alone and changes neither (Nov 26, 2026)."):
        assert words in text, words
    assert "writes a `step=` or `start_step=` below 0 as given" not in text
    assert "The capture writes a `session.step(step=...)` below 0 as given" not in text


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


def test_no_difference_of_the_engines_on_moe_records_is_left_on_the_page():
    """Both bullets of "Two more, in hand-made records only" no longer hold: the `moe_top_k` one since
    wave AO (BUG-13, lane AO-5), the diversity one since wave AL (`fd31084`, section 1.5 of the
    contract). The run below shows the second."""
    text = _readme(*DETECTORS)
    for gone in ("Two more, in hand-made records only", "One more, in hand-made records only",
                 "Python applies the last `moe_top_k` a run recorded to every step",
                 "A recorded `moe_stats` diversity that is not a finite number is used as it is by Python"):
        assert gone not in text, gone


@pytest.mark.parametrize("recorded", ["nan", "inf", None, True, 10**400])
def test_a_diversity_that_is_not_a_finite_number_is_taken_from_the_counts(recorded):
    """The diversity of step 10 is worked out from the counts: finite, and not the 0.9 the other steps recorded
    (the replaced test held the Rust detectors, since retired, to the same value)."""
    rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "step": step, "moe": {"router": [37, 1, 1, 1]},
             "moe_top_k": {"router": 1}, "moe_stats": {"router": {"diversity": recorded if step == 10 else 0.9}}}
            for step in range(30)]
    found = [s["diversity"] for s in evidence.build_evidence(rows)["samples"] if s["step"] == 10]
    assert len(found) == 1 and found[0] != 0.9 and math.isfinite(found[0])


def test_the_data_wait_bullet_says_a_nested_fetch_is_counted_once():
    assert ("A fetch made inside another fetch on the same thread (a dataset or collate function that pulls from a "
            "second `DataLoader` or a `time_data` iterator) is part of the outer wait and is counted once (Nov 26, "
            "2026).") in _readme(*DATA_WAIT)


def test_the_first_divergence_bullet_says_how_attempts_are_resolved_and_which_point_stands():
    text = _readme(*COMPARING)
    assert ("Attempts are resolved where their training step ranges overlap or touch, or where resolving them leaves "
            "out only scalar-only records (Nov 26, 2026), so that rows `compare` has already resolved are read as they "
            "are; raw rows whose first attempt trained wholly above a later one, with no step in common, are left as "
            "given. Of two attempts' scalar-only points at one step the later attempt's stands, by the order the "
            "attempts first appear in the rows given: where a resumed job rolled back every training step of an earlier "
            "attempt, give the rows raw, since rows `load_records` resolved no longer show that attempt first.") in text
    assert "Attempts are resolved only where their step ranges overlap or touch" not in text


def test_rows_load_records_resolved_lose_the_place_of_an_attempt_rolled_back_whole():
    """The limit the page states, run: the shape rolled back whole, as `load_records` resolves it."""
    from tensorquill.divergence import first_divergence

    a, b = (evidence.load_records(_compared_run(run_id, late, True), scalars=True) for run_id, late in (("a", True), ("b", False)))
    assert first_divergence(a, b)["first_exact_difference"] == {"step": 31, "series": 1}


def test_the_mirror_section_states_no_limit_on_a_small_integer():
    text = _readme(*MIRROR)
    assert "One limit: if the mirror stored a key first and you then `session.log` the very same small integer" not in text
    assert "(Python shares the objects for -5 to 256)" not in text


def test_the_hugging_face_callback_keeps_the_pause_for_the_trainers_own_datasets_only():
    """The callback reads the datasets from the `Trainer` it holds (`huggingface._more_datasets_follow`),
    so a dictionary given to `evaluate()` alone is not among them: the page says so."""
    pytest.importorskip("transformers")
    from tensorquill.huggingface import _more_datasets_follow

    trainer = SimpleNamespace(eval_dataset={"a": [0], "b": [1]})
    assert _more_datasets_follow(trainer, {"eval_a_runtime": 0.1}) is True
    assert _more_datasets_follow(trainer, {"eval_b_runtime": 0.1}) is False
    assert _more_datasets_follow(SimpleNamespace(eval_dataset=[0]), {"eval_a_runtime": 0.1}) is False


def test_the_lightning_and_hugging_face_rows_say_the_loss_and_the_baseline_phase():
    text = _readme(*WHAT_IS_BUILT)
    for words in ("the back-propagated loss per optimizer step (under a `GradScaler`, as with `16-mixed`, the loss before "
                  "the scaler multiplied it; since Nov 26, 2026), and the `16-mixed` scaler",
                  "During `eval_on_start`'s evaluation the callback sets the phase `\"baseline\"`, a pause as `\"eval\"` "
                  "is, so its loader time is not step 0's `data_wait`; with several evaluation datasets given to the "
                  "`Trainer` (`eval_dataset={...}`) the phase stays `\"eval\"` until the last one ends, so no dataset's "
                  "loader time is training's; a dictionary passed to `trainer.evaluate()` itself is not covered (Nov 26, "
                  "2026)."):
        assert words in text, words


def test_the_mcp_section_says_what_bounds_an_answer_and_a_value_too_large_for_a_float():
    from tensorquill import mcp_server

    text = _readme(*MCP)
    assert ("No answer is longer than 50,000 bytes, errors included, on every revision. Two reply lines can be longer, "
            "both made so by the client's own request: one that carries a request id of thousands of bytes, and the "
            "error for an unknown method with a name that long. A batch is answered with one error (-32600): the "
            "revisions served have no batches. A long "
            "series is thinned to 200 points with the stride reported, and the minimum, maximum and median are still "
            "taken over every recorded step; a value too large for a float is shown as recorded and left out of them, "
            "counted as `too_large_for_a_float` with `first_too_large_step` (Nov 26, 2026).") in text
    assert "No reply is longer than 50 KB." not in text
    assert mcp_server.MAX_ANSWER_BYTES == 50_000


def test_the_guide_says_init_refuses_a_negative_start_step():
    text = _flat(_page("sdk/RUN_ON_YOUR_JOB.md"))
    assert ("`session.step(step=...)`, `session.log(..., step=...)` and `init`'s `start_step` refuse a step below 0 "
            "or past 2**63 - 1 at the call, before anything is written.") in text
    assert "The capture writes a `session.step(step=...)` below 0 as given" not in text
    assert "writes a `step=` or `start_step=` below 0 as given" not in text


def test_the_bake_offs_page_counts_the_verifiers_four_tables():
    text = _flat(_page("experiments/moe-bakeoff/README.md"))
    assert ("The verifier recomputes the loads, changes and row order of the four layer 31 expert load tables from the "
            "counts (the status label is the evidence's flag; the first table, at step 1,750, has no earlier step to "
            "compare with, Nov 26)") in text
    assert "the three layer 31 expert load tables" not in text


# --------------------------------------------------------------------------------------------------
# Audit D1-D5 (Dec 2026): routers="auto" wrappers/callbacks, two-step installs, one engine,
# incident key route, and close() serve command.
# --------------------------------------------------------------------------------------------------


def test_audit_d1_d5_docs_match_current_behaviour():
    sdk_readme = _page("sdk/README.md")
    sdk_readme_flat = _flat(sdk_readme)
    run_guide = _flat(_page("sdk/RUN_ON_YOUR_JOB.md"))
    server_readme = _flat(_page("server/README.md"))
    routes_js = _page("server/ui/js/logic/routes.js")

    # D1: FSDP1/FSDP2 unwrapping, Lightning child walk, and narrowed FSDP test note.
    assert "a subclass or a wrapper is not matched" not in sdk_readme_flat
    assert "FSDP1 (`FullyShardedDataParallel`) and FSDP2 (`fully_shard`) wrappers are unwrapped" in sdk_readme_flat
    assert "Not tested: FSDP," not in run_guide
    assert "Not tested: `Trainer` with FSDP," in run_guide
    assert "walks `named_children()`" in run_guide

    # D2: no unresolvable one-step `pip install -e` in fenced shell blocks of sdk/README.md,
    # and Develop does not attribute a one-step install to CI.
    fenced_blocks = re.findall(r"```sh\n(.*?)```", sdk_readme, flags=re.S)
    for block in fenced_blocks:
        for line in block.splitlines():
            if "pip install" in line and " -e " in line:
                assert "--no-deps" in line, f"one-step editable install in sdk/README.md: {line}"
    assert "pip install -e './sdk[dev,lightning,huggingface,rerun,flight]'" not in sdk_readme_flat

    # D3: no stale "Both detector engines" in sdk/README.md.
    assert "Both detector engines" not in sdk_readme_flat

    # D4: incident route uses percent-encoded identity key, not 1-based <n>.
    assert "#/runs/<id>/incidents/<n>" not in server_readme
    assert "#/runs/<id>/incidents/<key>" in server_readme
    assert "#/runs/<id>/incidents/<n>" not in routes_js
    assert "(1-based)" not in routes_js
    assert "#/runs/<id>/incidents/<key>" in routes_js

    # D5: close() prints the serve command as well as the file path.
    assert "and `close()` names the file again;" not in sdk_readme_flat
    assert "python -m tensorquill serve --records <folder> --ui" in sdk_readme_flat

