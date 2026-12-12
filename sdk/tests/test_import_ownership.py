"""Each module of the package takes a name from the module that defines it, not through a module that gives it again.

Five modules give again names that other modules define: `evidence` (the `evidence_*` modules), `flight` (the
`flight_*` modules), `mcp_server` (the `mcp_*` modules), `runs` (the `runs_*` modules) and `capture` (the
`capture_*` modules). They keep every name they gave, for the package's users, the examples and the tests; the package's
own modules take each name from its owner, so the owner of an operation is seen where it is used and a test that
replaces a name for a module replaces it on the module that defines it. The five themselves are not held here: they
import from each other to give those names again.

The table is read from the source by `ast`: every `from <facade> import <name>`, at the top or inside a function, and
every attribute read through a facade imported as a module, with the module that defines the name followed through
each import. A name the facade defines itself (`evidence.main`, `flight.attach`, `capture.Session`) is taken from
it as from any owner. The exceptions are `ALLOWED`, each with its reason, and each must still be in use.

The second half imports the readers in a fresh interpreter and holds that none of them loads torch, pyarrow or
another package of an extra (`tests/test_import_without_torch.py` holds that they run with torch blocked).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "tensorquill"
FACADES = ("evidence", "flight", "mcp_server", "runs", "capture")
ALLOWED = {
    ("__init__", "evidence"): "the package API: the readers `tensorquill.build_evidence` and the others the README names "
                              "are given from the evidence module",
    ("__init__", "runs"): "the package API: `tensorquill.list_runs`",
    ("__init__", "capture"): "the package API: `Router`, imported under TYPE_CHECKING for a type checker beside the "
                             "lazy names, which `_LAZY` takes from capture",
}
READERS = ("evidence", "judge", "mcp_server", "runs", "compare")
OPTIONAL = ("torch", "pyarrow", "numpy", "rerun", "lightning", "pytorch_lightning", "transformers", "accelerate",
            "pynvml", "mcp", "pytest")


def _name(path: Path) -> str:
    return "__init__" if path.name == "__init__.py" else path.stem


def _source(module: str, node: ast.ImportFrom) -> str | None:
    """The package module a from-import reads from: "" for the package itself, None outside it."""
    if node.level == 0:
        name = node.module or ""
        if name == "tensorquill":
            return ""
        return name[len("tensorquill."):] if name.startswith("tensorquill.") else None
    return node.module or ""


class _Package:
    def __init__(self, root: Path) -> None:
        self.trees = {_name(path): ast.parse(path.read_text(encoding="utf-8")) for path in sorted(root.glob("*.py"))}
        self.tables = {module: self._table(module, tree) for module, tree in self.trees.items()}

    def _table(self, module: str, tree: ast.Module) -> dict[str, tuple[str, str | None]]:
        """Each top-level name of a module: ("local", name), or ("from", module) and the name there."""
        table: dict[str, tuple[str, str | None]] = {}
        nodes = list(tree.body)
        for node in nodes:
            if isinstance(node, (ast.If, ast.Try)):
                nodes.extend(node.body + node.orelse + getattr(node, "finalbody", []))
                for handler in getattr(node, "handlers", []):
                    nodes.extend(handler.body)
        local: set[str] = set()
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                local.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    local.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
            elif isinstance(node, ast.ImportFrom) and (source := _source(module, node)) is not None:
                for alias in node.names:
                    if not source and alias.name in self.trees:
                        table[alias.asname or alias.name] = ("module", None)
                    elif source in self.trees:
                        table[alias.asname or alias.name] = ("from:" + source, alias.name)
        for name in local:
            table[name] = ("local", name)
        return table

    def owner(self, module: str, name: str) -> tuple[str, str]:
        """The module that defines `name` as `module` gives it, and its name there."""
        seen = set()
        while (module, name) not in seen:
            seen.add((module, name))
            kind, there = self.tables[module].get(name, ("missing", None))
            if kind == "local":
                return module, name
            if not kind.startswith("from:"):
                raise AssertionError(f"{module}.{name} cannot be followed ({kind})")
            module, name = kind[len("from:"):], there
        raise AssertionError(f"{module}.{name} imports itself")

    def through_facades(self) -> list[dict[str, object]]:
        """Every name a module that is not a facade takes through one, with the module that defines it."""
        found = []
        for module, tree in self.trees.items():
            if module in FACADES:
                continue
            aliases = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (source := _source(module, node)) is not None:
                    for alias in node.names:
                        if source == "" and alias.name in FACADES:
                            aliases[alias.asname or alias.name] = alias.name
                        elif source in FACADES:
                            found.append(self._use(module, source, alias.name, node.lineno))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname and alias.name.startswith("tensorquill.") and alias.name[12:] in FACADES:
                            aliases[alias.asname] = alias.name[12:]
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                    found.append(self._use(module, aliases[node.value.id], node.attr, node.lineno))
        return found

    def _use(self, module: str, facade: str, name: str, line: int) -> dict[str, object]:
        owner, there = self.owner(facade, name)
        return {"module": module, "facade": facade, "name": name, "line": line, "owner": owner, "owner_name": there}


def test_the_table_follows_the_facades_to_the_modules_that_define_their_names():
    package = _Package(PACKAGE)
    assert package.owner("evidence", "build_evidence") == ("evidence_rank", "build_evidence")
    assert package.owner("evidence", "_parquet_parts") == ("evidence_records", "_parquet_parts")
    assert package.owner("evidence", "check_identity") == ("identity", "check")
    assert package.owner("flight", "row_to_record") == ("flight_rows", "row_to_record")
    assert package.owner("runs", "list_runs") == ("runs_listing", "list_runs")
    assert package.owner("mcp_server", "lookup_ids") == ("mcp_lookup", "lookup_ids")
    assert package.owner("capture", "Session") == ("capture", "Session")
    assert package.owner("evidence", "main") == ("evidence", "main")
    assert len(package.through_facades()) > 20


def test_no_module_takes_a_name_through_a_facade_that_another_module_defines():
    uses = _Package(PACKAGE).through_facades()
    through = [use for use in uses if use["owner"] != use["facade"]]
    allowed = [use for use in through if (use["module"], use["facade"]) in ALLOWED]
    unused = set(ALLOWED) - {(use["module"], use["facade"]) for use in allowed}
    assert not unused, f"ALLOWED names exceptions no module needs any more: {sorted(unused)}"
    said = [f"{use['module']}.py:{use['line']} takes {use['name']} through {use['facade']}; "
            f"it is {use['owner']}.{use['owner_name']}" for use in through if use not in allowed]
    assert not said, "\n".join(said)


def test_the_readers_load_no_package_of_an_extra(tmp_path):
    code = f"""
import json, sys
before = set(sys.modules)
for name in {READERS!r}:
    __import__("tensorquill." + name)
loaded = sorted({{m.split(".")[0] for m in set(sys.modules) - before}})
print(json.dumps(loaded))
"""
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    env["PYTHONPATH"] = str(PACKAGE.parent)
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert "tensorquill" in loaded, loaded
    assert not set(loaded) & set(OPTIONAL), loaded
    assert [name for name in loaded if name not in sys.stdlib_module_names and name != "tensorquill"] == [], loaded
