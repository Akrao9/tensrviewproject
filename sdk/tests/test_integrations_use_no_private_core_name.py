"""No module under integrations/ uses a private name of the core, except the uses listed here.

An integration is a module of the package that imports, at its top level, a package that is neither the standard
library, PyTorch nor this one: today accelerator.py, huggingface.py, lightning.py and olmo_core.py, all four under
integrations/, where every integration sits. Every module under integrations/ is read for private uses, sub-folders,
__init__.py and a helper that imports no framework included, and so is any module elsewhere that imports a framework
(which fails as not listed). Every other module is the core, wherever it sits, readers/ included. The test reads the
package's source text beside this file with the standard library's ast module; it imports neither tensorquill, torch
nor any framework, so it judges the tree it sits in and runs in every job.

What it reads:

- An integration is found by an import statement not inside a function (inside if, try, with and class bodies of the
  module too, but not under "if TYPE_CHECKING:") whose top-level package is not in sys.stdlib_module_names, is not
  torch, is not tensorquill and is not relative. The set found must equal INTEGRATIONS, and every module listed there
  must sit under integrations/: so no module outside that folder imports a framework at its top level. A helper under
  integrations/ that imports no framework is not listed there, and needs no entry anywhere while it uses nothing
  private.
- A private name of the core has one leading underscore and not two, and is bound by a core module: a def or a class at
  any depth; a name bound at module level or in a class body (assigned, annotated, imported, under an alias or not); a
  name a function declares global; an attribute assigned on any object anywhere; a string in __slots__. A function's
  local names are not counted. A name bound only by modules read for uses is theirs, not the core's.
- A use, anywhere in a module read for uses, is: an import from a relative module or from tensorquill of a name with
  one leading underscore, whatever the name, also from a module under integrations/; an attribute something._x, read,
  assigned or deleted, where _x is a private name of the core and something is not the bare name self or cls; a call of
  getattr, setattr, hasattr or delattr by that bare name whose second argument is a literal private name of the core
  and whose first is not bare self or cls; an import that names a private module of the core, as from .._x import y,
  from .. import _x, import tensorquill._x (with or without as) or from tensorquill._x import y, the relative ones
  resolved from where the module sits, with a private part anywhere in the dotted path (from .._x.y import z). A
  private module of the core is a module or a folder of the package whose name has one leading underscore and not two,
  wherever it sits, but a module read for uses and a folder under integrations/; the name counted is that module's (its
  first private part). So an import of a module or folder under integrations/ is not a use of the core, whatever its
  name: from ._common import thing, from . import _common, import tensorquill.integrations._common, from ._shared.x
  import thing.
- A place is one import statement that names the name (once, also when it names it as a module and as a name, as
  from .. import _x does), one attribute node, or one such call. ALLOWED holds, by the path of the module read and by
  name, the number of places. More places than listed fails, and so does a name not listed; fewer places than listed
  fails until the number is lowered, and an entry with no place fails until it is removed. The list only shrinks.

Limits, each shown by a case below that passes unseen: a name built at run time; a private name read through
vars(x)["_y"] or x.__dict__; a module outside integrations/ that imports its framework only inside a function, or only
under "if TYPE_CHECKING:", which is not seen as an integration at all; a class of an integration that inherits from a
core class and reaches an inherited private name through self; and a module under readers/ (as any other core module)
that uses a private name of the core, since it is the core and its uses are not read. An integration's own attribute
that has the name of a core private and is reached through another name than self or cls is counted as the core's. If
the core later binds a name that a framework also uses as its private (_orig_mod, say), this test fails for the
integration that reads the framework's; the answer is another name in the core, never a new entry. If a later Python
drops from its standard library a module that a core module imports at its top level, that module reads as an
integration there and the test fails on that Python.

The test never skips: a module that cannot be read or parsed, or a missing source folder, fails it.
"""

from __future__ import annotations

import ast
import functools
import sys
from collections.abc import Collection, Mapping
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src" / "tensorquill"

INTEGRATIONS = (
    "integrations/accelerator.py", "integrations/huggingface.py", "integrations/lightning.py", "integrations/olmo_core.py")

ALLOWED: dict[str, dict[str, int]] = {
    "integrations/accelerator.py": {
        "_add_to_newest": 1,
        "_clip_calls": 2,
        "_clip_is_l2": 1,
        "_clip_watched": 1,
        "_clips_session": 1,
        "_closed": 4,
        "_data_timing": 2,
        "_newest_scalars": 1,
        "_next_step": 2,
        "_pending_data_wait": 1,
        "_watching": 1,
    },
    "integrations/huggingface.py": {
        "_FIFO_LIMIT": 1,
        "_Fifo": 1,
        "_newest_scalars": 1,
        "_phase": 3,
        "_plain_copy": 1,
        "_sampler_info": 1,
        "_suggested_step": 1,
    },
    "integrations/lightning.py": {
        "_add_to_newest": 1,
        "_brief": 1,
        "_follows": 1,
        "_phase": 1,
        "_record_manifest": 1,
        "_say": 1,
    },
    "integrations/olmo_core.py": {
        "_brief": 1,
        "_say": 1,
    },
}

_SELF = frozenset({"self", "cls"})
_ATTRIBUTE_BUILTINS = frozenset({"getattr", "setattr", "hasattr", "delattr"})
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


@functools.lru_cache(maxsize=None)
def _parse(path: str, text: str) -> ast.Module:
    """The parsed tree of one module, shared between the tests and never changed."""
    return ast.parse(text, filename=path)


def read_sources(root: Path) -> dict[str, str]:
    """Every .py file under root, sub-packages included, by its path relative to root."""
    if not root.is_dir():
        raise FileNotFoundError(f"no source folder at {root}")
    sources = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.py"))}
    if not sources:
        raise FileNotFoundError(f"no .py file under {root}")
    return sources


def _is_type_checking(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _run_time_top_level(node: ast.AST):
    """The nodes under node that run when the module is imported: not inside a function, not under TYPE_CHECKING."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _FUNCTIONS):
            continue
        if isinstance(child, ast.If) and _is_type_checking(child.test):
            for other in child.orelse:
                yield other
                yield from _run_time_top_level(other)
            continue
        yield child
        yield from _run_time_top_level(child)


def outside_packages(tree: ast.Module) -> set[str]:
    """The top-level packages a module imports at its top level that are not the standard library, torch or ours."""
    found = set()
    for node in _run_time_top_level(tree):
        if isinstance(node, ast.Import):
            tops = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            tops = [node.module.split(".")[0]]
        else:
            continue
        found.update(t for t in tops if t not in sys.stdlib_module_names and t not in ("torch", "tensorquill"))
    return found


def _bound_at_this_level(body: list[ast.stmt]):
    """Names the statements of a module or class body bind, not looking inside functions, classes or comprehensions."""
    for stmt in body:
        stack: list[ast.AST] = [stmt]
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield node.name
                stack.extend(node.decorator_list)
                continue
            if isinstance(node, (ast.Lambda, *_COMPREHENSIONS)):
                continue
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                yield node.id
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    yield alias.asname or alias.name.split(".")[0]
            elif isinstance(node, ast.ExceptHandler) and node.name:
                yield node.name
            stack.extend(ast.iter_child_nodes(node))


def _slots(stmt: ast.stmt) -> list[str]:
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [getattr(stmt, "target", None)]
    value = getattr(stmt, "value", None)
    if value is None or not any(isinstance(t, ast.Name) and t.id == "__slots__" for t in targets):
        return []
    return [c.value for c in ast.walk(value) if isinstance(c, ast.Constant) and isinstance(c.value, str)]


def core_private_names(tree: ast.Module) -> set[str]:
    """The private names one core module binds."""
    names = set(_bound_at_this_level(tree.body))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
            names.update(_bound_at_this_level(node.body))
            for stmt in node.body:
                names.update(_slots(stmt))
        elif isinstance(node, ast.Global):
            names.update(node.names)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            names.add(node.attr)
    return {n for n in names if _private(n)}


def _is_self(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id in _SELF


def _from_the_package(node: ast.ImportFrom) -> bool:
    module = node.module or ""
    return node.level > 0 or module == "tensorquill" or module.startswith("tensorquill.")


def _dotted(path: str) -> tuple[str, ...]:
    """A module's dotted path under the package, from its path relative to the package's folder."""
    parts = tuple(path[: -len(".py")].split("/"))
    return parts[:-1] if parts[-1] == "__init__" else parts


def own_modules(read: Collection[str]) -> frozenset[tuple[str, ...]]:
    """The dotted paths of the modules read for uses and of every folder under integrations/ that holds one."""
    own = {_dotted(path) for path in read}
    own.update(
        _dotted(path)[:i] for path in read if in_the_integrations_folder(path) for i in range(1, len(_dotted(path))))
    return frozenset(own)


def private_modules(sources: Collection[str], own: Collection[tuple[str, ...]]) -> frozenset[tuple[str, ...]]:
    """The private modules of the core, as dotted paths: every module or folder of the package whose name has one
    leading underscore and not two, but the modules and folders read for uses."""
    found = set()
    for path in sources:
        parts = _dotted(path)
        found.update(parts[: i + 1] for i, part in enumerate(parts) if _private(part))
    return frozenset(found - set(own))


def _imported_modules(node: ast.Import | ast.ImportFrom, path: str) -> list[tuple[str, ...]]:
    """The dotted paths under the package an import statement names as a module, relative imports resolved from path;
    for from ... import, each name is also read as a module it may be."""
    if isinstance(node, ast.Import):
        return [tuple(alias.name.split(".")[1:]) for alias in node.names if alias.name.split(".")[0] == "tensorquill"]
    if node.level:
        package = _dotted(path)[:-1] if not path.endswith("__init__.py") else _dotted(path)
        if node.level - 1 > len(package):
            return []
        base = package[: len(package) - (node.level - 1)] + tuple(filter(None, (node.module or "").split(".")))
    elif _from_the_package(node):
        base = tuple(node.module.split(".")[1:])
    else:
        return []
    return [base, *(base + (alias.name,) for alias in node.names)]


def _first_private(dotted: tuple[str, ...], modules: Collection[tuple[str, ...]]) -> str | None:
    return next((dotted[i] for i in range(len(dotted)) if dotted[: i + 1] in modules), None)


def private_uses(
    tree: ast.Module,
    core: Collection[str],
    path: str = "",
    modules: Collection[tuple[str, ...]] = frozenset(),
    own: Collection[tuple[str, ...]] = frozenset(),
) -> dict[str, list[int]]:
    """The places a module read for uses at path uses a private core name, by name, as the line of each place; modules
    are the private modules of the core and own the dotted paths of the modules and folders read for uses, so one
    named with an underscore is not counted when imported."""
    uses: dict[str, list[int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            dotted = _imported_modules(node, path)
            names = {found for found in (_first_private(d, modules) for d in dotted) if found}
            if isinstance(node, ast.ImportFrom) and _from_the_package(node):
                base = dotted[0] if dotted else ()
                names.update(alias.name for alias in node.names
                             if _private(alias.name) and base + (alias.name,) not in own)
            for name in sorted(names):
                uses.setdefault(name, []).append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr in core and not _is_self(node.value):
            uses.setdefault(node.attr, []).append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _ATTRIBUTE_BUILTINS
            and len(node.args) >= 2
            and not _is_self(node.args[0])
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in core
        ):
            uses.setdefault(node.args[1].value, []).append(node.lineno)
    return uses


@functools.lru_cache(maxsize=None)
def _outside(path: str, text: str) -> frozenset[str]:
    return frozenset(outside_packages(_parse(path, text)))


@functools.lru_cache(maxsize=None)
def _bound(path: str, text: str) -> frozenset[str]:
    return frozenset(core_private_names(_parse(path, text)))


def find_integrations(sources: Mapping[str, str]) -> set[str]:
    return {path for path, text in sources.items() if _outside(path, text)}


def in_the_integrations_folder(path: str) -> bool:
    return path.startswith("integrations/")


def read_for_uses(sources: Mapping[str, str]) -> set[str]:
    """The modules read for private uses: every module under integrations/ and every module that imports a framework."""
    return find_integrations(sources) | {path for path in sources if in_the_integrations_folder(path)}


def core_names(sources: Mapping[str, str]) -> dict[str, list[str]]:
    """Every private name the core binds, with the core modules that bind it."""
    read = read_for_uses(sources)
    found: dict[str, list[str]] = {}
    for path, text in sorted(sources.items()):
        if path not in read:
            for name in _bound(path, text):
                found.setdefault(name, []).append(path)
    return found


def problems(
    sources: Mapping[str, str], integrations: Collection[str], allowed: Mapping[str, Mapping[str, int]]
) -> list[str]:
    """What the sources break against the list of integrations and the allowed list; empty when they keep both."""
    out = [
        f"{path} is in INTEGRATIONS but sits outside integrations/: an integration is a module of that folder"
        for path in sorted(integrations) if not in_the_integrations_folder(path)
    ]
    found = find_integrations(sources)
    for path in sorted(found - set(integrations)):
        out.append(
            f"{path} imports {', '.join(sorted(_outside(path, sources[path])))} at its top level and "
            "is not in INTEGRATIONS: add it there, so its private uses are read"
        )
    for path in sorted(set(integrations) - found):
        out.append(
            f"{path} is in INTEGRATIONS but is no longer a module that imports a framework at its top level: "
            "INTEGRATIONS is out of date, remove it there"
        )
    core = core_names(sources)
    read = read_for_uses(sources)
    own = own_modules(read)
    modules = private_modules(sources, own)
    uses = {path: private_uses(_parse(path, sources[path]), core, path, modules, own) for path in read}
    for path in sorted(read):
        listed = allowed.get(path, {})
        for name, lines in sorted(uses[path].items()):
            where = ", ".join(str(n) for n in sorted(lines))
            if name not in listed:
                out.append(
                    f"{path} uses the private core name {name} on line {where}, which ALLOWED does not list: "
                    "use a public call of the core instead"
                )
            elif len(lines) > listed[name]:
                out.append(
                    f"{path} uses the private core name {name} in {len(lines)} places (lines {where}), "
                    f"ALLOWED lists {listed[name]}: use a public call of the core instead"
                )
    for path in sorted(allowed):
        for name, count in sorted(allowed[path].items()):
            lines = uses.get(path, {}).get(name, [])
            if not lines:
                out.append(f"ALLOWED lists {name} for {path}, which no longer uses it: remove the entry")
            elif len(lines) < count:
                out.append(
                    f"ALLOWED lists {count} places of {name} for {path}, which now uses it in {len(lines)} "
                    f"(lines {', '.join(str(n) for n in sorted(lines))}): lower the number to {len(lines)}"
                )
    return out


@functools.lru_cache(maxsize=None)
def _real() -> Mapping[str, str]:
    return read_sources(SOURCE)


def _tree_with(changes: Mapping[str, str | None]) -> dict[str, str]:
    """The real sources with modules added, replaced or, given None, removed."""
    sources = dict(_real())
    for path, text in changes.items():
        if text is None:
            del sources[path]
        else:
            sources[path] = text
    return sources


def _appended(path: str, line: str, added: Mapping[str, str] = {}) -> tuple[dict[str, str], int]:
    """The real sources with the modules of added put in and one line added at the end of path, and that line's
    number; added is only read."""
    text = {**_real(), **added}[path].rstrip("\n") + "\n"
    return _tree_with({**added, path: text + line + "\n"}), text.count("\n") + 1


def _a_core_name() -> str:
    """A private name the real core binds, for the made-up cases."""
    return sorted(core_names(_real()))[0]


def test_the_integrations_use_no_private_core_name_but_the_listed_ones():
    assert problems(_real(), INTEGRATIONS, ALLOWED) == []


def test_the_integrations_are_the_four_modules_that_import_a_framework():
    assert find_integrations(_real()) == set(INTEGRATIONS)


_KINDS = ("import", "session attribute", "core module attribute", "getattr", "setattr", "hasattr", "delattr")


def _plant(kind: str, name: str, module: str, at: str) -> str:
    """One use of kind of the private name, which module binds, written in the integration at."""
    dots = "." * at.count("/") + "."
    parent, _, last = module[: -len(".py")].replace("/", ".").rpartition(".")
    return {
        "import": f"from {dots}{parent + '.' if parent else ''}{last} import {name}",
        "session attribute": f"session.{name}",
        "core module attribute": f"from {dots}{parent} import {last}; {last}.{name}",
        "getattr": f'getattr(session, "{name}")',
        "setattr": f'setattr(session, "{name}", 1)',
        "hasattr": f'hasattr(session, "{name}")',
        "delattr": f'delattr(session, "{name}")',
    }[kind]


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("path", INTEGRATIONS)
def test_a_new_private_use_in_an_integration_fails_by_module_name_and_line(path, kind):
    core = core_names(_real())
    name = sorted(n for n in core if n not in ALLOWED.get(path, {}))[0]
    sources, line = _appended(path, _plant(kind, name, core[name][0], path))
    assert problems(sources, INTEGRATIONS, ALLOWED) == [
        f"{path} uses the private core name {name} on line {line}, which ALLOWED does not list: "
        "use a public call of the core instead"
    ]


def _allowed_with(path: str, name: str, count: int) -> dict[str, dict[str, int]]:
    allowed = {p: dict(names) for p, names in ALLOWED.items()}
    allowed.setdefault(path, {})[name] = count
    return allowed


def _unlisted(path: str) -> str:
    return sorted(n for n in core_names(_real()) if n not in ALLOWED.get(path, {}))[0]


@pytest.mark.parametrize("path", INTEGRATIONS)
def test_one_more_place_of_a_listed_name_fails_by_the_count(path):
    core = core_names(_real())
    for name, count in sorted(ALLOWED.get(path, {}).items()):
        if name in core:
            sources, line = _appended(path, f"session.{name}")
            [problem] = problems(sources, INTEGRATIONS, ALLOWED)
            assert problem.startswith(f"{path} uses the private core name {name} in {count + 1} places (lines ")
            assert problem.endswith(f", {line}), ALLOWED lists {count}: use a public call of the core instead")
            break
    name = _unlisted(path)
    sources, line = _appended(path, f"session.{name}; session.{name}")
    [problem] = problems(sources, INTEGRATIONS, _allowed_with(path, name, 1))
    assert problem == (
        f"{path} uses the private core name {name} in 2 places (lines {line}, {line}), ALLOWED lists 1: "
        "use a public call of the core instead"
    )


def test_an_entry_no_integration_uses_fails_until_it_is_removed():
    allowed = _allowed_with("integrations/lightning.py", "_no_such_name_anywhere", 1)
    assert problems(_real(), INTEGRATIONS, allowed) == [
        "ALLOWED lists _no_such_name_anywhere for integrations/lightning.py, which no longer uses it: remove the entry"
    ]


def test_an_entry_for_a_module_that_is_no_integration_fails_until_it_is_removed():
    allowed = _allowed_with("capture.py", "_closed", 1)
    assert problems(_real(), INTEGRATIONS, allowed) == [
        "ALLOWED lists _closed for capture.py, which no longer uses it: remove the entry"
    ]


@pytest.mark.parametrize("path", INTEGRATIONS)
def test_an_entry_with_more_places_than_used_fails_until_it_is_lowered(path):
    for name, count in sorted(ALLOWED.get(path, {}).items()):
        [problem] = problems(_real(), INTEGRATIONS, _allowed_with(path, name, count + 1))
        assert problem.startswith(f"ALLOWED lists {count + 1} places of {name} for {path}, which now uses it in {count} ")
        assert problem.endswith(f"): lower the number to {count}")
    name = _unlisted(path)
    sources, line = _appended(path, f"session.{name}")
    assert problems(sources, INTEGRATIONS, _allowed_with(path, name, 2)) == [
        f"ALLOWED lists 2 places of {name} for {path}, which now uses it in 1 (lines {line}): lower the number to 1"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "import transformers\n",
        "from lightning.pytorch import Callback\n",
        "try:\n    import accelerate\nexcept ImportError:\n    accelerate = None\n",
        "if True:\n    import olmo_core\n",
        "with open(__file__):\n    import olmo_core\n",
        "class Holder:\n    import peft\n",
    ],
    ids=["import", "from", "try", "if", "with", "class body"],
)
@pytest.mark.parametrize("path", ["new_framework.py", "integrations/new_framework.py", "readers/new_library.py"])
def test_a_fifth_module_that_imports_a_framework_fails_until_it_is_listed(path, text):
    [problem] = problems(_tree_with({path: text}), INTEGRATIONS, ALLOWED)
    assert problem.startswith(f"{path} imports ")
    assert problem.endswith("at its top level and is not in INTEGRATIONS: add it there, so its private uses are read")


@pytest.mark.parametrize("path", INTEGRATIONS)
def test_a_listed_integration_gone_fails_as_out_of_date(path):
    found = problems(_tree_with({path: None}), INTEGRATIONS, ALLOWED)
    assert found[0] == (
        f"{path} is in INTEGRATIONS but is no longer a module that imports a framework at its top level: "
        "INTEGRATIONS is out of date, remove it there"
    )
    assert found[1:] == [
        f"ALLOWED lists {name} for {path}, which no longer uses it: remove the entry"
        for name in sorted(ALLOWED.get(path, {}))
    ]


def test_a_listed_integration_that_imports_its_framework_only_inside_a_function_fails_as_out_of_date():
    sources = _tree_with({"integrations/lightning.py": "def load():\n    import lightning.pytorch as L\n    return L\n"})
    found = problems(sources, INTEGRATIONS, ALLOWED)
    assert found[0] == (
        "integrations/lightning.py is in INTEGRATIONS but is no longer a module that imports a framework at its top level: "
        "INTEGRATIONS is out of date, remove it there"
    )


def test_a_listed_integration_that_imports_its_framework_only_inside_a_function_is_still_read_for_uses():
    path = "integrations/lightning.py"
    name = _unlisted(path)
    text = f"def load():\n    import lightning.pytorch as L\n    return L\ndef f(session):\n    return session.{name}\n"
    assert problems(_tree_with({path: text}), INTEGRATIONS, ALLOWED) == [
        f"{path} is in INTEGRATIONS but is no longer a module that imports a framework at its top level: "
        "INTEGRATIONS is out of date, remove it there",
        _unlisted_use(path, name, 5),
        *(f"ALLOWED lists {listed} for {path}, which no longer uses it: remove the entry"
          for listed in sorted(ALLOWED[path])),
    ]


def test_what_is_not_a_use_is_not_counted():
    name = _a_core_name()
    core = core_names(_real())
    for framework_private in ("_current_frames", "_orig_mod", "_loss_shifts_labels", "_metrics_reduce_type"):
        assert framework_private not in core
    text = (
        "import sys\n"
        "import transformers\n"
        f'"""A docstring that names session.{name} and getattr(session, "{name}")."""\n'
        f"# a comment: session.{name}\n"
        "class Mine:\n"
        "    def __init__(self):\n"
        f"        self.{name} = 1\n"
        f"        self._own = self.{name}\n"
        f'        getattr(self, "{name}")\n'
        f'        setattr(self, "{name}", 2)\n'
        "    @classmethod\n"
        "    def make(cls):\n"
        f"        return cls.{name}\n"
        "def f(model, trainer, args):\n"
        f'    text = "session.{name}"\n'
        "    sys._current_frames()\n"
        "    model._orig_mod\n"
        "    trainer._loss_shifts_labels\n"
        "    args._metrics_reduce_type\n"
        "    from ..capture import init\n"
        "    from .. import router_registry as _router_registry\n"
        "    return text, _router_registry\n"
    )
    assert problems(_tree_with({"integrations/mine.py": text}), (*INTEGRATIONS, "integrations/mine.py"), ALLOWED) == []


def test_the_limits_of_the_rule_pass_unseen():
    name = _a_core_name()
    unseen = {
        "integrations/built_at_run_time.py": f'import transformers\ndef f(session):\n    return getattr(session, "_" + "{name[1:]}")\n',
        "integrations/through_vars.py": "import transformers\ndef f(session):\n"
        f'    return vars(session)["{name}"], session.__dict__["{name}"]\n',
        "integrations/inherited.py": "import transformers\nfrom ..capture import Session\nclass Mine(Session):\n"
        f"    def f(self):\n        return self.{name}\n",
    }
    assert problems(_tree_with(unseen), (*INTEGRATIONS, *unseen), ALLOWED) == []
    not_integrations = {
        "imports_inside_a_function.py": f"def f(session):\n    import transformers\n    return session.{name}\n",
        "type_checking.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import transformers\n"
        f"def f(session):\n    return session.{name}\n",
        "typing_type_checking.py": "import typing\nif typing.TYPE_CHECKING:\n    import transformers\n"
        f"def f(session):\n    return session.{name}\n",
    }
    sources = _tree_with(not_integrations)
    assert find_integrations(sources) == set(INTEGRATIONS)
    assert problems(sources, INTEGRATIONS, ALLOWED) == []


def test_an_own_attribute_named_as_a_core_private_and_reached_through_another_name_counts_as_the_cores():
    name = _a_core_name()
    text = (
        "import transformers\n"
        "class Mine:\n"
        "    def __init__(self):\n"
        f"        self.{name} = 1\n"
        "def f(mine):\n"
        f"    return mine.{name}\n"
    )
    assert problems(_tree_with({"integrations/mine.py": text}), (*INTEGRATIONS, "integrations/mine.py"), ALLOWED) == [
        f"integrations/mine.py uses the private core name {name} on line 6, which ALLOWED does not list: "
        "use a public call of the core instead"
    ]


_MODULE_FORMS = {
    "from the module": "from .._flight_shutdown import install",
    "from the package": "from .. import _flight_shutdown",
    "import": "import tensorquill._flight_shutdown",
    "import as": "import tensorquill._flight_shutdown as shutdown",
    "absolute from the module": "from tensorquill._flight_shutdown import install",
    "absolute from the package": "from tensorquill import _flight_shutdown",
    "inside a function": "def f():\n    from .._flight_shutdown import install",
}


@pytest.mark.parametrize("form", _MODULE_FORMS)
@pytest.mark.parametrize("path", INTEGRATIONS)
def test_an_import_of_a_private_core_module_in_an_integration_fails_by_module_name_and_line(path, form):
    assert "_flight_shutdown.py" in _real() and "integrations/_flight_shutdown.py" not in _real()
    sources, line = _appended(path, _MODULE_FORMS[form])
    line += form == "inside a function"
    assert problems(sources, INTEGRATIONS, ALLOWED) == [
        f"{path} uses the private core name _flight_shutdown on line {line}, which ALLOWED does not list: "
        "use a public call of the core instead"
    ]


@pytest.mark.parametrize(
    ("planted", "text", "name"),
    [
        ({"_private_pkg/__init__.py": "", "_private_pkg/inner.py": "z = 1\n"}, "from .._private_pkg.inner import z",
         "_private_pkg"),
        ({"_private_pkg/__init__.py": "", "_private_pkg/inner.py": "z = 1\n"}, "import tensorquill._private_pkg.inner",
         "_private_pkg"),
        ({"plain/__init__.py": "", "plain/_inner.py": "z = 1\n"}, "from ..plain._inner import z", "_inner"),
        ({"plain/__init__.py": "", "plain/_inner.py": "z = 1\n"}, "from ..plain import _inner", "_inner"),
        ({"readers/_shared.py": "z = 1\n"}, "from ..readers._shared import z", "_shared"),
    ],
    ids=["private folder", "private folder imported", "private module of a public folder",
         "private module of a public folder from the folder", "private module beside the readers"],
)
def test_a_private_part_anywhere_in_the_path_and_wherever_the_module_sits_counts_once(planted, text, name):
    path = "integrations/olmo_core.py"
    sources, line = _appended(path, text)
    sources.update(planted)
    assert problems(sources, INTEGRATIONS, ALLOWED) == [
        f"{path} uses the private core name {name} on line {line}, which ALLOWED does not list: "
        "use a public call of the core instead"
    ]


def test_one_statement_that_names_a_private_module_twice_is_one_place():
    path = "integrations/lightning.py"
    sources, line = _appended(path, "import tensorquill._flight_shutdown, tensorquill._flight_shutdown as again")
    [problem] = problems(sources, INTEGRATIONS, ALLOWED)
    assert problem == (
        f"{path} uses the private core name _flight_shutdown on line {line}, which ALLOWED does not list: "
        "use a public call of the core instead"
    )


def test_imports_that_name_no_private_module_of_the_core_are_not_counted():
    text = (
        "import transformers\n"
        "import transformers._private_of_a_framework\n"
        "from transformers._private_of_a_framework import thing\n"
        "import tensorquill.capture\n"
        "import tensorquill.__main__\n"
        "from .. import __main__\n"
        "from ..capture import init\n"
        "from .._no_such_module import thing\n"
        "import tensorquill._no_such_module\n"
        "from ._hf import Thing\n"
        "from . import _hf\n"
        "import tensorquill.integrations._hf\n"
        "from tensorquill.integrations import _hf\n"
    )
    own = {"integrations/mine.py": text, "integrations/_hf.py": "import transformers\nclass Thing:\n    pass\n"}
    assert problems(_tree_with(own), (*INTEGRATIONS, *own), ALLOWED) == []


def test_a_listed_integration_outside_the_folder_fails_by_name():
    sources = _tree_with({"new_framework.py": "import transformers\n"})
    assert problems(sources, (*INTEGRATIONS, "new_framework.py"), ALLOWED) == [
        "new_framework.py is in INTEGRATIONS but sits outside integrations/: an integration is a module of that folder"
    ]


def _unlisted_use(path: str, name: str, line: int) -> str:
    return (
        f"{path} uses the private core name {name} on line {line}, which ALLOWED does not list: "
        "use a public call of the core instead"
    )


def test_a_helper_beside_the_integrations_that_imports_no_framework_is_read_and_fails_by_its_path():
    name = _a_core_name()
    sources, _ = _appended("integrations/accelerator.py", "from .common import closed")
    sources["integrations/common.py"] = f"def closed(session):\n    return session.{name}\n"
    assert find_integrations(sources) == set(INTEGRATIONS)
    assert problems(sources, INTEGRATIONS, ALLOWED) == [_unlisted_use("integrations/common.py", name, 2)]


_HELPERS = {
    "a helper": ("integrations/common.py", {"integrations/common.py": '"""A helper beside the integrations."""\n'}),
    "the folder's __init__": ("integrations/__init__.py", {}),
    "a helper of a sub-folder": (
        "integrations/shared/common.py",
        {"integrations/shared/__init__.py": "", "integrations/shared/common.py": '"""A helper of a sub-folder."""\n'},
    ),
}


@pytest.mark.parametrize("kind", (*_KINDS, "private module"))
@pytest.mark.parametrize("helper", _HELPERS)
def test_a_private_use_in_any_module_of_the_folder_fails_by_its_path_name_and_line(helper, kind):
    path, added = _HELPERS[helper]
    core = core_names(_real())
    if kind == "private module":
        assert "_flight_shutdown.py" in _real()
        name, planted = "_flight_shutdown", f"from {'.' * path.count('/') + '.'}_flight_shutdown import install"
    else:
        name = _a_core_name()
        planted = _plant(kind, name, core[name][0], path)
    sources, line = _appended(path, planted, added)
    assert find_integrations(sources) == set(INTEGRATIONS)
    assert problems(sources, INTEGRATIONS, ALLOWED) == [_unlisted_use(path, name, line)]


def test_a_helper_that_uses_nothing_private_needs_no_entry_anywhere():
    sources, _ = _appended("integrations/accelerator.py", "from .common import closed")
    sources["integrations/common.py"] = (
        "from ..capture import Session\ndef closed(session: Session):\n    return session.closed\n")
    assert find_integrations(sources) == set(INTEGRATIONS)
    assert problems(sources, INTEGRATIONS, ALLOWED) == []


_OWN_IMPORTS = (
    "from ._common import thing",
    "from . import _common",
    "import tensorquill.integrations._common",
    "import tensorquill.integrations._common as common",
    "from tensorquill.integrations import _common",
    "from tensorquill.integrations._common import thing",
    "from ._shared.x import thing",
    "from ._shared import x",
    "from . import _shared",
    "import tensorquill.integrations._shared.x",
)
_OWN_MODULES = {"integrations/_common.py": "thing = 1\n", "integrations/_shared/__init__.py": "",
                "integrations/_shared/x.py": "thing = 1\n"}


@pytest.mark.parametrize("text", _OWN_IMPORTS)
@pytest.mark.parametrize("path", ["integrations/accelerator.py", "integrations/common.py"])
def test_an_import_of_a_module_of_the_folder_is_not_a_use_of_the_core(path, text):
    sources, _ = _appended(path, text, {**_OWN_MODULES, "integrations/common.py": '"""A helper."""\n'})
    assert problems(sources, INTEGRATIONS, ALLOWED) == []


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("from .. import _flight_shutdown", "_flight_shutdown"),
        ("from .._flight_shutdown import install", "_flight_shutdown"),
        ("from ._common import _thing", "_thing"),
        ("from . import _thing", "_thing"),
    ],
)
@pytest.mark.parametrize("path", ["integrations/accelerator.py", "integrations/common.py"])
def test_the_same_imports_pointed_at_the_core_or_naming_a_private_name_still_count(path, text, name):
    sources, line = _appended(path, text, {**_OWN_MODULES, "integrations/common.py": '"""A helper."""\n'})
    assert problems(sources, INTEGRATIONS, ALLOWED) == [_unlisted_use(path, name, line)]


def test_a_helper_that_hands_a_core_private_on_counts_in_both_modules():
    sources, line = _appended("integrations/accelerator.py", "from .common import _say")
    sources["integrations/common.py"] = "from ..tracker import _say\n"
    assert "_say" not in ALLOWED["integrations/accelerator.py"]
    assert problems(sources, INTEGRATIONS, ALLOWED) == [
        _unlisted_use("integrations/accelerator.py", "_say", line), _unlisted_use("integrations/common.py", "_say", 1)]
    allowed = _allowed_with("integrations/common.py", "_say", 1)
    assert problems(sources, INTEGRATIONS, allowed) == [_unlisted_use("integrations/accelerator.py", "_say", line)]


def test_a_name_bound_only_in_the_folder_is_the_folders_own_but_one_the_core_binds_counts():
    name = _unlisted("integrations/accelerator.py")
    for attribute, counted in (("_only_in_the_folder", False), (name, True)):
        assert (attribute in core_names(_real())) is counted
        sources, line = _appended("integrations/accelerator.py", f"from .common import Helper; Helper().{attribute}")
        sources["integrations/common.py"] = f"class Helper:\n    def __init__(self):\n        self.{attribute} = 1\n"
        expected = [_unlisted_use("integrations/accelerator.py", attribute, line)] if counted else []
        assert problems(sources, INTEGRATIONS, ALLOWED) == expected


@pytest.mark.parametrize("path", ["integrations_extra/x.py", "integrations.py", "readers/integrations/x.py"])
def test_a_module_whose_path_only_resembles_the_folder_is_the_core(path):
    name = _a_core_name()
    sources, line = _appended("integrations/accelerator.py", "session._bound_by_the_look_alike")
    sources[path] = f"_bound_by_the_look_alike = 1\ndef f(session):\n    return session.{name}\n"
    assert problems(sources, INTEGRATIONS, ALLOWED) == [
        _unlisted_use("integrations/accelerator.py", "_bound_by_the_look_alike", line)]
    sources = _tree_with({path: "import transformers\n"})
    assert problems(sources, (*INTEGRATIONS, path), ALLOWED) == [
        f"{path} is in INTEGRATIONS but sits outside integrations/: an integration is a module of that folder"
    ]


@pytest.mark.parametrize("helper", [None, "def closed(session):\n    return session.closed\n"], ids=["gone", "clean"])
def test_an_entry_for_a_helper_that_no_longer_uses_the_name_fails_until_it_is_removed(helper):
    sources = _tree_with({"integrations/common.py": helper} if helper else {})
    assert problems(sources, INTEGRATIONS, _allowed_with("integrations/common.py", "_say", 1)) == [
        "ALLOWED lists _say for integrations/common.py, which no longer uses it: remove the entry"
    ]


def test_a_reader_module_that_uses_a_private_core_name_passes_unseen():
    name = _a_core_name()
    text = f"from ..tracker import _say\nfrom .. import _flight_shutdown\ndef f(session):\n    return session.{name}\n"
    sources = _tree_with({"readers/mine.py": text})
    assert find_integrations(sources) == set(INTEGRATIONS)
    assert problems(sources, INTEGRATIONS, ALLOWED) == []


@pytest.mark.parametrize(
    ("text", "bound"),
    [
        ("def _f():\n    def _inner():\n        class _Inner:\n            _z = 1\n", {"_f", "_inner", "_Inner", "_z"}),
        ("class _C:\n    _a = 1\n    _b: int\n    __slots__ = ('_s', '__t')\n", {"_C", "_a", "_b", "_s"}),
        (
            "_x = 1\n_y: int = 2\nfrom os import path as _p\nimport json as _j\nfrom .data import _d\n"
            "for _i in ():\n    pass\ntry:\n    pass\nexcept Exception as _e:\n    pass\n",
            {"_x", "_y", "_p", "_j", "_d", "_i", "_e"},
        ),
        (
            "def f(obj):\n    global _g\n    _local = 1\n    obj._a = 1\n    obj._b: int = 2\n    obj._c += 1\n"
            "    for obj._d in ():\n        pass\n",
            {"_g", "_a", "_b", "_c", "_d"},
        ),
        ("__all__ = []\n__dunder = 1\n_n = [_m for _m in ()]\n", {"_n"}),
    ],
    ids=["defs at any depth", "class body", "module level", "in a function", "not bound"],
)
def test_the_private_names_a_core_module_binds(text, bound):
    assert core_private_names(ast.parse(text)) == bound


@pytest.mark.parametrize("path", ["broken.py", "integrations/broken.py"])
def test_a_module_that_does_not_parse_fails(path):
    with pytest.raises(SyntaxError):
        problems(_tree_with({path: "def f(:\n"}), INTEGRATIONS, ALLOWED)


def test_a_missing_source_folder_fails():
    with pytest.raises(FileNotFoundError):
        read_sources(Path(__file__).resolve().parent / "no_such_source_folder")
