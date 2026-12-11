# The package requires nothing, imports torch only for the names that capture, and runs on Python 3.11 or later

Status: accepted. Recorded Dec 10, 2026 (the packaging fix made before 0.1.0), with the decision the comment above `dependencies` in sdk/pyproject.toml held, which was then deleted.

## Context

`import tensorquill` imported `capture`, `data` and `distributed`, and through them torch: 1.23 to 1.68 s of the package's import on an Apple M1 Pro with torch 2.15.0, against 0.050 to 0.053 s without it (`python -X importtime`, three runs each, Dec 10, 2026). The readers (`build_evidence`, the command line, the MCP server, `compare`, `runs`) import no torch of their own, and `manifest` reads the torch version only from `sys.modules`, which only `init` fills. torch and `tensorquill-server` were requirements of every install, so a machine that only reads a run's files installed both. Python 3.10 reached its end of life on Oct 1, 2026. A release cannot take these back without breaking installs made after it, so they are made before 0.1.0.

## Decision

- `__init__.py` imports the readers as before and gives the eight names that come from `capture`, `data` and `distributed` through a module-level `__getattr__` (PEP 562) that imports the module on first use and keeps the name in the module's globals, with a `__dir__` that lists them and `__all__` unchanged. The fourteen submodules the old eager import bound (`tensorquill.capture` and those it imports) are found the same way, because examples call `tensorquill.capture._select_layers` after a bare `import tensorquill`. A plain module function was chosen over a module class such as Transformers' `_LazyModule` or TRL's: one package of eight names needs no import structure, no placeholders for missing backends and no pickling support, and an `isinstance` check keeps working because the name is the class itself.
- Only a torch that is not installed (`ImportError.name` is `torch` or `torch.<sub>`) becomes the one-line ImportError `tensorquill.<name> needs PyTorch, which is not installed: pip install 'tensorquill[torch]'`, raised `from None` with `name="torch"`. A torch that is installed and fails to load, or any other missing module, is raised as it is.
- `dependencies = []`. torch is the `torch` extra (`torch>=2.6`) and the server program the `server` extra (`tensorquill-server>=0.1.0,<0.2`). The server requirement carries no platform marker: a platform without a binary wheel gets the near-empty fallback wheel and reads local files with the detectors, which run in Python everywhere. The range is the 0.1 series, which reports the protocol number `serve` checks (`judge.PROTOCOL`). `packaging/requirements.py` and `packaging/check_archives.py` fail when that requirement leaves the `server` extra, gains a marker or loses its range, and the archive check fails on any requirement of every install.
- `requires-python = ">=3.11"` in sdk/pyproject.toml. The server's wheel holds no Python and keeps its floor of 3.8, so the program installs on its own wherever a wheel exists. CI's floor cell is Python 3.11 with PyTorch 2.6, whose CPU wheels exist for 3.11. The full matrix already held that cell and keeps it once, so it has eleven cells, not twelve. The tomli steps went with 3.10.
- The `mcp` extra stays `mcp>=2.3.0,<2.4`: 2.3.0 (Oct 2, 2026, `requires-python >=3.10`, read at tag v2.3.0 of the python-sdk clone and on PyPI) was the newest release on Dec 10, 2026. Before the bound is raised, the next release is installed in a fresh environment and tests/test_mcp_server.py passes on it.

## Consequences

Without torch, `hasattr(tensorquill, "init")` and `from tensorquill import *` raise the ImportError above instead of answering, since `hasattr` passes only AttributeError. A user who wants to capture installs `tensorquill[torch]`, and `serve` needs `tensorquill[server]`; `pip install tensorquill` alone gives the readers. A name added to `__all__` from a module that imports torch goes into `_LAZY`, not into the eager imports, or test_import_without_torch.py fails. A name in `_LAZY` equal to a submodule's name (a `scan` from `.scan`) is the function only until something runs `import tensorquill.scan`, which binds the submodule over it. A type checker reads the eight names from the imports under `TYPE_CHECKING` in `__init__.py`, and tests/test_import_without_torch.py fails when `_LAZY` and that block name different things.

## Where

- sdk/src/tensorquill/__init__.py
- sdk/pyproject.toml
- sdk/packaging/requirements.py, sdk/packaging/check_archives.py, sdk/packaging/smoke.sh, sdk/packaging/installed_pair.py
- .github/workflows/ci.yml, .github/workflows/server-wheels.yml
- sdk/tests/test_import_without_torch.py, sdk/tests/test_packaging.py, sdk/tests/test_release_checks.py, sdk/tests/test_ci_workflow.py
