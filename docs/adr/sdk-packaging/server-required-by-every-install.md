# One pip install brings the server: tensorquill-server is required by every install

Status: accepted. Recorded Dec 14, 2026, on the owner's word ("one pip install should install all the packages required not as separate sdk and server just like wandb").

## Context

Since Dec 10, 2026 the package required nothing and the server program was the `server` extra ([the record of that change](lazy-torch-extras-and-python-311.md)), so a user who wanted `python -m tensorquill serve` or the page ran a second install. Before Dec 10 both torch and `tensorquill-server` were requirements of every install.

## Decision

- `dependencies = ["tensorquill-server>=0.1.0,<0.2"]` in sdk/pyproject.toml, with no platform marker, and the `server` extra is gone: nothing was published with it. The two stay two distributions on PyPI, the pure-Python SDK and the maturin wheels of the binary, installed by one command.
- torch stays the `torch` extra and `import tensorquill` stays free of it, as the Dec 10 record has it.
- `packaging/requirements.py` and `packaging/check_archives.py` fail when that requirement is dropped, gains a marker, loses its range or moves into an extra, and the archive check fails on any other requirement of every install.
- The message of a missing or older binary names `pip install tensorquill-server` (`judge.INSTALL_HINT`).

## Consequences

A machine that only reads a run's files gets the server binary too (the fallback wheel, metadata alone, on a platform with no build). `tensorquill-server` must be on PyPI before `tensorquill` is, or the SDK cannot be installed; until then CI and the smoke test keep their two-step install. `serve` still needs pyarrow (the `flight` extra), so the page is not yet one install away. One wheel that carries the binary, which is how wandb ships its own, was not built: it would move the SDK's build to maturin and make its wheels platform wheels.

## Where

- sdk/pyproject.toml
- sdk/packaging/requirements.py, sdk/packaging/check_archives.py, sdk/packaging/smoke.sh, sdk/packaging/installed_pair.py
- sdk/src/tensorquill/judge.py
- sdk/tests/test_packaging.py, sdk/tests/test_release_checks.py
