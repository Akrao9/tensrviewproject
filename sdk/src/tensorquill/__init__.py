"""TensorQuill capture SDK.

    import tensorquill
    session = tensorquill.init(model)   # after model.to(device), before torch.compile
    model = torch.compile(model)
    ...train as usual...
    session.close()

The readers (`build_evidence` and the other detectors, `compare_runs`, `list_runs`, the sinks) are imported
with the package and need no PyTorch. The names that capture inside a training job (`init`, `Session`, `Router`,
`batch_hash`, `checkpoint_manifest`, `parameter_fingerprints`, `replica_spread`, `spread_from_fingerprints`, and
the pre-flight report `scan`, which lives in `preflight.py`) are
imported on first use (PEP 562), which imports torch then; so are the submodules that importing them used to bind
(`tensorquill.capture` and the others in `_SUBMODULES`); a type checker or an editor sees them through the
imports under `TYPE_CHECKING`, which never run. Without torch, asking for one of those names raises one
ImportError that names `pip install 'tensorquill[torch]'`. Measured on Dec 10, 2026 on an Apple M1 Pro (Python 3.12,
torch 2.15.0), three runs each, the cumulative time `python -X importtime` gives the package: 1.23 to 1.68 s when it
imported torch, 0.050 to 0.053 s since.
"""

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

from .disabled import DisabledSession
from .data_checks import detect_duplicate_batches
from .evidence import (
    DEAD_COLOR,
    IDLE_COLOR,
    STARVED_COLOR,
    MISSING_COLOR,
    build_evidence,
    detect_activation_anomalies,
    detect_grad_spikes,
    detect_update_spikes,
    scalar_context,
    detect_replica_drift,
    detect_stalled_weights,
    weight_norm_trends,
    head_logit_trends,
    detect_starved_experts,
    effective_overload_threshold,
    expert_load_table,
    export_rerun,
    first_incident,
    incident_summary,
    load_records,
    routing_colors,
)
from .compare import compare_runs
from .evidence_system import detect_memory_imbalance, latest_memory
from .runs import list_runs
from .sink import JsonlSink, MemorySink, Sink
from .tracker import RunInfo, resolve_run

if _TYPE_CHECKING:
    from .capture import Router, Session, init
    from .data import batch_hash, checkpoint_manifest
    from .distributed import parameter_fingerprints, replica_spread, spread_from_fingerprints
    from .preflight import scan

__all__ = [
    "DEAD_COLOR",
    "DisabledSession",
    "IDLE_COLOR",
    "STARVED_COLOR",
    "JsonlSink",
    "MISSING_COLOR",
    "MemorySink",
    "Router",
    "RunInfo",
    "Session",
    "Sink",
    "batch_hash",
    "build_evidence",
    "checkpoint_manifest",
    "compare_runs",
    "detect_duplicate_batches",
    "detect_activation_anomalies",
    "detect_grad_spikes",
    "detect_update_spikes",
    "detect_memory_imbalance",
    "scalar_context",
    "detect_replica_drift",
    "detect_stalled_weights",
    "weight_norm_trends",
    "head_logit_trends",
    "detect_starved_experts",
    "effective_overload_threshold",
    "expert_load_table",
    "export_rerun",
    "first_incident",
    "incident_summary",
    "init",
    "latest_memory",
    "list_runs",
    "load_records",
    "parameter_fingerprints",
    "replica_spread",
    "resolve_run",
    "routing_colors",
    "scan",
    "spread_from_fingerprints",
]
__version__ = "0.1.0"

TORCH_EXTRA = "pip install 'tensorquill[torch]'"

_LAZY = {
    "Router": ".capture",
    "Session": ".capture",
    "init": ".capture",
    "batch_hash": ".data",
    "checkpoint_manifest": ".data",
    "parameter_fingerprints": ".distributed",
    "replica_spread": ".distributed",
    "spread_from_fingerprints": ".distributed",
    "scan": ".preflight",
}

_SUBMODULES = frozenset({
    "beatfile", "capture", "capture_files", "capture_options", "capture_routers", "capture_stats", "capture_transfer",
    "data", "datawait", "distributed", "environment", "probe", "router_registry", "system",
})


def _import(module: str, name: str):
    """Import `module` of this package for `name`. A torch that is not installed becomes one ImportError naming the
    extra to install; any other failure, a torch that is installed and fails to load among them, is raised as it is."""
    try:
        return _importlib.import_module(module, __name__)
    except ImportError as error:
        missing = error.name or ""
        if missing != "torch" and not missing.startswith("torch."):
            raise
        raise ImportError(f"tensorquill.{name} needs PyTorch, which is not installed: {TORCH_EXTRA}",
                          name="torch") from None


def __getattr__(name: str):
    """The torch-backed names of `__all__` and the submodules in `_SUBMODULES`, imported on first use and kept."""
    if name in _LAZY:
        value = getattr(_import(_LAZY[name], name), name)
    elif name in _SUBMODULES:
        value = _import("." + name, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | _SUBMODULES)
