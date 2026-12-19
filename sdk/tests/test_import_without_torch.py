"""The package imports and its readers run without PyTorch (the packaging fix made before 0.1.0).

`import tensorquill` used to import `capture`, `data` and `distributed` and through them torch, about 1.45 s of
the package's 1.73 s import on Dec 10, 2026. The names that need torch now come from a module-level `__getattr__`
(PEP 562), so the readers (`build_evidence`, the command line, the MCP server) run where torch is not installed, and
asking for a name that needs it without torch raises one ImportError naming `pip install 'tensorquill[torch]'`.

Each test runs a fresh interpreter, because the package's own import is what is under test. A blocked torch is
`sys.modules["torch"] = None`, set before anything else, which makes every `import torch` raise.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
BLOCK = 'import sys\nsys.modules["torch"] = None\n'
TORCH_NAMES = {"Router", "Session", "init", "batch_hash", "checkpoint_manifest", "parameter_fingerprints",
               "replica_spread", "spread_from_fingerprints", "scan"}
FORMERLY_BOUND = ["beatfile", "capture", "capture_files", "capture_options", "capture_routers", "capture_stats",
                  "capture_step", "capture_transfer", "data", "datawait", "distributed", "environment", "probe",
                  "router_registry", "system"]
READERS = ("evidence", "judge", "mcp_server", "runs", "compare")
OPTIONAL = ("torch", "pyarrow", "numpy", "rerun", "lightning", "pytorch_lightning", "transformers", "accelerate",
            "pynvml", "mcp", "pytest", "olmo_core")


def _run(tmp_path: Path, code: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, input=stdin, capture_output=True,
                          text=True, timeout=300)


def _records(tmp_path: Path) -> Path:
    """Forty steps of a small run, with a gradient spike at step 30 for the detectors to find."""
    path = tmp_path / "light.rank0.jsonl"
    lines = []
    for step in range(40):
        grad = 1000.0 if step == 30 else 1.0 + 0.01 * (step % 5)
        lines.append(json.dumps({
            "schema_version": 1, "run_id": "light", "rank": 0, "attempt": 1, "step": step, "ts": 1700000000.0 + step,
            "layers": {f"blocks.{i}": {"mean": 0.1, "std": 1.0, "abs_max": 3.0, "zero_frac": 0.0} for i in range(2)},
            "grad_norm": grad, "grad_norms": {"blocks.0.weight": grad * 0.6, "blocks.1.weight": grad * 0.8},
            "lr": [0.001], "scalars": {"loss": 2.0 - 0.01 * step}}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_the_readers_and_the_command_line_run_with_torch_blocked(tmp_path):
    records = _records(tmp_path)
    code = BLOCK + f"""
import json
import tensorquill
from tensorquill import evidence
evidence_doc = tensorquill.build_evidence({str(records)!r})
sys.argv = ["tensorquill", {str(records)!r}]
evidence.main()
print(json.dumps({{"run_id": evidence_doc.get("run_id"), "kinds": sorted({{i.get("kind") for i in evidence_doc.get("incidents", [])}}),
                  "torch": sys.modules.get("torch", "absent")}}))
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0, done.stdout + done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found["run_id"] == "light" and found["torch"] is None, found
    assert "grad_spike" in found["kinds"], found
    written = tmp_path / "light.rank0.evidence.json"
    assert json.loads(written.read_text(encoding="utf-8"))["run_id"] == "light"


def test_the_mcp_server_answers_with_torch_blocked(tmp_path):
    if importlib.util.find_spec("mcp") is None:
        pytest.skip("the mcp package is not installed")
    records = _records(tmp_path)
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "light", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_incidents", "arguments": {}}},
    ]
    code = BLOCK + f"""
from tensorquill import mcp_server
mcp_server.main([{str(records)!r}])
assert sys.modules["torch"] is None
"""
    done = _run(tmp_path, code, stdin="".join(json.dumps(m) + "\n" for m in messages))
    assert done.returncode == 0, done.stdout + done.stderr
    replies = {reply.get("id"): reply for reply in map(json.loads, done.stdout.splitlines())}
    tools = [tool["name"] for tool in replies[2]["result"]["tools"]]
    assert "get_series" in tools and "list_incidents" in tools, tools
    assert replies[3]["result"]["isError"] is False, replies[3]
    assert "grad_spike" in replies[3]["result"]["content"][0]["text"]


def test_a_plain_import_leaves_torch_unimported(tmp_path):
    done = _run(tmp_path, "import sys, tensorquill\nprint(sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.')))")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", done.stdout


def test_a_plain_import_leaves_olmo_core_unimported_and_only_its_integration_imports_it(tmp_path):
    done = _run(tmp_path, "import sys, tensorquill\nprint(sorted(m for m in sys.modules if m.split('.')[0] == 'olmo_core'))")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", done.stdout
    package = SRC / "tensorquill"
    importers = sorted(path.relative_to(package).as_posix() for path in package.rglob("*.py")
                       if re.search(r"^\s*(from|import)\s+olmo_core\b", path.read_text(encoding="utf-8"), re.M))
    assert importers == ["integrations/olmo_core.py"], importers


@pytest.mark.parametrize("package", ["tensorquill", "tensorquill.integrations", "tensorquill.readers"])
def test_the_package_and_its_integrations_and_readers_folders_import_no_optional_package(tmp_path, package):
    """`import tensorquill.integrations` and `import tensorquill.readers` import none of their modules: with torch
    blocked, none of the optional packages is loaded."""
    done = _run(tmp_path, BLOCK + f"""
import json
import {package}
print(json.dumps(sorted({{m.split(".")[0] for m in sys.modules if sys.modules[m] is not None}})))
""")
    assert done.returncode == 0, done.stdout + done.stderr
    loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert "tensorquill" in loaded and not set(loaded) & set(OPTIONAL), loaded


MOVED = {
    "tensorquill.lightning": "tensorquill.integrations.lightning",
    "tensorquill.huggingface": "tensorquill.integrations.huggingface",
    "tensorquill.accelerator": "tensorquill.integrations.accelerator",
    "tensorquill.olmo_core": "tensorquill.integrations.olmo_core",
}


def test_the_old_paths_of_the_moved_modules_and_readers_are_gone_and_the_new_ones_found(tmp_path):
    """The four integrations sit under `tensorquill.integrations` and OLMo-core's readers in
    `tensorquill.readers.olmo_core`; no old path is kept, so importing one raises Python's own error naming it. Read
    in the tree beside this file, with torch blocked, so no framework and no torch is imported."""
    done = _run(tmp_path, BLOCK + f"""
import importlib, importlib.util, json
moved = {MOVED!r}
said = {{}}
for old in moved:
    try:
        importlib.import_module(old)
    except ModuleNotFoundError as error:
        said[old] = error.name
found = {{name: importlib.util.find_spec(name) is not None for name in [*moved, *moved.values(), "tensorquill.readers",
                                                                   "tensorquill.readers.olmo_core"]}}
print(json.dumps([said, found]))
""")
    assert done.returncode == 0, done.stdout + done.stderr
    said, found = json.loads(done.stdout.strip().splitlines()[-1])
    assert said == {old: old for old in MOVED}, said
    assert found == {**{old: False for old in MOVED}, **{new: True for new in MOVED.values()},
                     "tensorquill.readers": True, "tensorquill.readers.olmo_core": True}, found
    updates = ast.parse((SRC / "tensorquill" / "capture_updates.py").read_text(encoding="utf-8"))
    assert {"SGDReader", "UpdateReader"} <= {n.name for n in updates.body if isinstance(n, ast.ClassDef)}
    assert _ways_to_the_moved_readers(updates) == []
    readers = ast.parse((SRC / "tensorquill" / "readers" / "olmo_core.py").read_text(encoding="utf-8"))
    there = {n.name for n in readers.body if isinstance(n, ast.ClassDef)}
    assert {"OlmoCoreAttentionReader", "SkipStepAdamWReader"} <= there, there


def _ways_to_the_moved_readers(tree: ast.Module) -> list[str]:
    """What in capture_updates.py could still hand out the two names that left it: any mention of either name (a
    name, an attribute, an import, an alias, a string), an import of the readers package, or a module-level
    __getattr__, which could hand out any name. Read from the source, so it runs with torch blocked."""
    moved = {"SkipStepAdamWReader", "SKIP_STEP_REASONS"}
    found = []
    for node in ast.walk(tree):
        named = {getattr(node, "id", None), getattr(node, "attr", None)}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            named.add(node.value)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            named.update(n for alias in node.names for n in (alias.name, alias.asname))
            if isinstance(node, ast.Import):
                paths = [alias.name for alias in node.names]
            else:
                base = "tensorquill" + (f".{node.module}" if node.module else "") if node.level else node.module or ""
                paths = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            if any(path == "tensorquill.readers" or path.startswith("tensorquill.readers.") for path in paths):
                found.append(f"line {node.lineno}: imports the readers package")
        if named & moved:
            found.append(f"line {node.lineno}: names {', '.join(sorted(named & moved))}")
    found += [f"line {n.lineno}: a module-level __getattr__" for n in tree.body
              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__getattr__"]
    return found


FIRST = ["readers.olmo_core", "capture_updates", "probe", "integrations.lightning", "integrations.huggingface",
         "integrations.accelerator", "integrations.olmo_core"]
FRAMEWORK = {"integrations.lightning": "lightning", "integrations.huggingface": "transformers",
             "integrations.accelerator": "accelerate", "integrations.olmo_core": "olmo_core"}


@pytest.mark.parametrize("first", FIRST)
def test_no_order_of_importing_the_moved_modules_is_circular(tmp_path, first):
    """Whichever module a fresh interpreter imports first, the readers' module, the update readers, the probe or an
    integration, the others import after it. An integration's row needs its framework."""
    pytest.importorskip("torch")
    if first in FRAMEWORK:
        pytest.importorskip(FRAMEWORK[first])
    rest = [name for name in FIRST if name != first and name not in FRAMEWORK]
    code = "\n".join(f"import tensorquill.{name}" for name in [first, *rest])
    done = _run(tmp_path, code + "\nfrom tensorquill.readers.olmo_core import OlmoCoreAttentionReader, SkipStepAdamWReader\n"
                                  "print('ok')")
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stdout + done.stderr


def test_a_name_that_needs_torch_without_it_raises_one_import_error_naming_the_extra(tmp_path):
    code = BLOCK + """
import json
import tensorquill
said = {}
for name in tensorquill.__all__:
    try:
        getattr(tensorquill, name)
    except ImportError as error:
        said[name] = [type(error).__name__, str(error), error.name, error.__cause__ is None, error.__suppress_context__]
try:
    from tensorquill import init
except ImportError as error:
    said["from-import"] = [type(error).__name__, str(error), error.name, error.__cause__ is None, error.__suppress_context__]
print(json.dumps(said))
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0, done.stdout + done.stderr
    said = json.loads(done.stdout.strip().splitlines()[-1])
    assert set(said) == TORCH_NAMES | {"from-import"}, sorted(said)
    for name, (kind, text, module, no_cause, suppressed) in said.items():
        assert kind == "ImportError" and module == "torch" and no_cause and suppressed, (name, said[name])
        assert "\n" not in text and "pip install 'tensorquill[torch]'" in text, text
    assert said["from-import"][1] == said["init"][1]
    assert "tensorquill.init needs PyTorch" in said["init"][1], said["init"][1]


def test_every_public_name_and_the_old_submodules_resolve_with_torch(tmp_path):
    pytest.importorskip("torch")
    code = f"""
import sys
import tensorquill
assert "torch" not in sys.modules
assert set(tensorquill.__all__) <= set(dir(tensorquill)), set(tensorquill.__all__) - set(dir(tensorquill))
missing = [name for name in tensorquill.__all__ if getattr(tensorquill, name, None) is None]
assert not missing, missing
import tensorquill.capture
from tensorquill import init, Session
assert init is tensorquill.capture.init and Session is tensorquill.capture.Session
assert tensorquill.batch_hash is tensorquill.data.batch_hash
assert tensorquill.replica_spread is tensorquill.distributed.replica_spread
import torch
session = tensorquill.init(torch.nn.Linear(2, 2), run_id="light", sink=tensorquill.MemorySink(), heartbeat_seconds=None,
                           stack_seconds=None)
try:
    assert isinstance(session, tensorquill.Session), type(session)
finally:
    session.close()
print("ok")
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stdout + done.stderr


@pytest.mark.parametrize("name", FORMERLY_BOUND)
def test_a_submodule_the_eager_import_bound_is_still_an_attribute_after_a_bare_import(tmp_path, name):
    """Examples call `tensorquill.capture._select_layers` after a bare `import tensorquill`: every submodule that
    import used to bind is still found as an attribute, imported on first use."""
    pytest.importorskip("torch")
    done = _run(tmp_path, f"import tensorquill, types\nassert isinstance(tensorquill.{name}, types.ModuleType)\n"
                          f"assert tensorquill.{name}.__name__ == 'tensorquill.{name}'\nprint('ok')")
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stdout + done.stderr


def test_with_torch_already_imported_the_capture_modules_load_at_the_import_and_not_at_init(tmp_path):
    """A training script imports torch first: the capture modules and torch's compiler are then loaded by
    `import tensorquill`, as before the names became lazy, so nothing of torch's is imported inside `init`. torch's
    compiler settings read the working folder when imported, and with the folder deleted before `init` that import
    raised out of `init` in three CI jobs on Dec 10, 2026 (`test_output_folder_fallback.py` holds the run itself)."""
    code = """
import sys
import torch
assert "torch._dynamo" not in sys.modules
import tensorquill
loaded = set(sys.modules)
assert {"tensorquill.capture", "tensorquill.data", "tensorquill.distributed", "tensorquill.preflight"} <= loaded
assert "torch._dynamo" in loaded
assert all(name in vars(tensorquill) for name in %r)
tensorquill.init(torch.nn.Linear(2, 1), run_id="bound", endpoint=None).close()
assert not [name for name in set(sys.modules) - loaded if name.startswith("torch._dynamo")]
print("ok")
""" % (sorted(TORCH_NAMES),)
    done = _run(tmp_path, code)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stderr[-2000:]


def test_a_torch_that_fails_under_the_capture_modules_fails_at_first_use_not_at_the_import(tmp_path):
    """A torch in `sys.modules` that the capture modules cannot load from (here an empty module of that name): the
    binding at the import is given up without raising, the readers work, and the first use raises the failure."""
    code = """
import sys, types
sys.modules["torch"] = types.ModuleType("torch")
import tensorquill
assert "init" not in vars(tensorquill) and callable(tensorquill.build_evidence)
try:
    tensorquill.init
except Exception as error:
    print("raised", type(error).__name__)
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0 and done.stdout.startswith("raised "), done.stderr[-2000:]


def test_an_unknown_name_is_still_an_attribute_error(tmp_path):
    done = _run(tmp_path, "import tensorquill\nprint(hasattr(tensorquill, 'no_such_name'), 'lightning' in dir(tensorquill))")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "False False", done.stdout


def test_the_imports_a_type_checker_reads_name_exactly_the_lazy_names():
    """The names of `_LAZY` are bound at run time by `__getattr__`, which a type checker or an editor cannot follow:
    they read the imports under `TYPE_CHECKING` in `__init__.py`. A name added to one and not the other would be
    missing for one of the two readers (added at the join of the packaging lane, Dec 10, 2026)."""
    import ast

    import tensorquill

    tree = ast.parse(Path(tensorquill.__file__).read_text())
    blocks = [node for node in tree.body if isinstance(node, ast.If) and getattr(node.test, "id", "") == "_TYPE_CHECKING"]
    assert len(blocks) == 1
    seen = {alias.name: "." + node.module for node in blocks[0].body for alias in node.names}
    assert seen == tensorquill._LAZY


def test_the_readers_load_no_package_of_an_extra(tmp_path):
    """Importing the readers loads neither torch nor pyarrow nor another package of an extra: each is loaded inside
    the function that needs it."""
    done = _run(tmp_path, f"""
import json, sys
before = set(sys.modules)
for name in {READERS!r}:
    __import__("tensorquill." + name)
loaded = sorted({{m.split(".")[0] for m in set(sys.modules) - before}})
print(json.dumps(loaded))
""")
    assert done.returncode == 0, done.stdout + done.stderr
    loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert "tensorquill" in loaded, loaded
    assert not set(loaded) & set(OPTIONAL), loaded
