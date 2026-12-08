"""The checks of `init`'s and `Session`'s arguments, and the plan `Session` works out from them before it
changes anything, below `Session`. Moved out of `capture.py` as it stood, which re-exports every name here,
so `tensorquill.capture.<name>` still resolves.

- The plan: `_plan_session` makes every check of the model and the options and returns a `_Plan`; it reads
  how the model is sharded (`_sharded`), the routers given (`_check_router`, from `capture_routers.py`), the
  watched blocks (`_select_layers`, from `capture_stats.py`), the optimizers given
  (`_check_given_optimizers`) and the replica probe's parameters (`_select_replica_params`).
- The settings it checks against: `CAPTURE_MODES` and `WEIGHT_EVERY`.
- One argument each: a step given to `session.log` or `session.step` (`_explicit_step`, `_counted_step`),
  `heartbeat_seconds` (`_beat_interval`), `compress` (`_compress_form`) and `min_free_bytes`
  (`_min_free_bytes`).

`_plan_session` looks `_sharded` up here, where its test replaces it.

Imports torch, the standard library, `capture_stats.py`, `capture_routers.py` and the package's
`probe.py`, `sink.py`, `manifest.py`, `router_registry.py` and `identity.py` only. It must not import
`capture.py`: `capture.py` imports it.
"""

from __future__ import annotations

import math
import numbers
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

from .probe import find_head, probe_callable
from .sink import COMPRESS_ENV, COMPRESS_FORMS
from . import manifest as _manifest
from . import router_registry as _router_registry
from .identity import BOUNDS as _BOUNDS
from .capture_stats import LayerFilter, _DTensor, _select_layers
from .capture_routers import Router, _AutoIndices, _AutoLogits, _check_router, _entropy_refusal


# Steps between weight checks when `weights=True`. A check reads every weight once, which
# no per-step method can make cheap (about 1.5 ms for Granite's 2.6 GB of bf16 weights on
# an RTX PRO 6000), so it is sampled, as wandb.watch (every 1,000 batches) and TrainCheck
# (`sampling_interval`) also do.
WEIGHT_EVERY = 50


# Settings per capture mode. Router load is the always-on signal; layer statistics and
# gradient and weight norms are a debugging mode, as in Composer's ActivationMonitor,
# wandb.watch and Lightning's grad_norm.
CAPTURE_MODES: dict[str, dict[str, Any]] = {
    "routers": {"layers": (), "grads": False, "weights": False},
    "full": {"layers": "blocks", "grads": True, "weights": True},
}


def _sharded(model: nn.Module) -> str | None:
    """How `model` is sharded across ranks, or None: FSDP1 (a `FullyShardedDataParallel` wrapper,
    at the root or nested, or a module inside one: FSDP1 marks every module it manages with
    `_is_fsdp_managed_module` and every original parameter it flattened with `_fsdp_flattened`),
    FSDP2 (a module `fully_shard` was applied to, or a parameter that is a DTensor with a `Shard`
    placement, which is what a module inside one holds).

    Under either, a forward is a collective: each sharded unit gathers its parameters from every
    rank. Read from types and attributes on this rank alone, so asking adds no collective, and
    anything unexpected reads as not sharded: this is asked at `init`, which it must never fail.
    Not seen: a model sharded after `init`."""
    try:
        fsdp = sys.modules.get("torch.distributed.fsdp")  # not imported: nothing here is FSDP's
        v1 = getattr(fsdp, "FullyShardedDataParallel", None)
        v2 = getattr(fsdp, "FSDPModule", None)
        for module in model.modules():
            if isinstance(v1, type) and isinstance(module, v1):
                return "FSDP1, FullyShardedDataParallel"
            if isinstance(v2, type) and isinstance(module, v2):
                return "FSDP2, fully_shard"
            # Inside a wrapper that is not part of `model` (Lightning's FSDP strategy with no wrap
            # policy wraps the LightningModule, and its callback passes the LightningModule).
            if getattr(module, "_is_fsdp_managed_module", False) is True:
                return "FSDP1, inside a FullyShardedDataParallel wrapper"
        for parameter in model.parameters():
            if getattr(parameter, "_fsdp_flattened", False) is True:
                return "FSDP1, inside a FullyShardedDataParallel wrapper"
        if _DTensor is not None:
            for parameter in model.parameters():
                if isinstance(parameter, _DTensor) and any(
                    type(placement).__name__ == "Shard" for placement in parameter.placements
                ):
                    return "FSDP2, sharded DTensor parameters"
    except Exception:  # noqa: BLE001
        return None
    return None


def _explicit_step(step: Any, what: str = "session.log(..., step=...): step", least: int = 0) -> int:
    """`Session.log`'s `step=` as an `int`, or the refusal of contract section 4.2: a bool, a float and
    anything not an integer raise `TypeError`, a negative integer `ValueError`. Any `numbers.Integral`
    but a bool is an integer, as `identity.check` takes a step. `None` never reaches here from `log`:
    it is no step, the same as leaving `step=` out (the owner's decision, Nov 24).

    The same rule for `init`'s `start_step` and `every` (BUG-05: a bool is an `int`, so
    `start_step=True` was written as `"step": true`, which every reader refuses), and for
    `Session.step`'s `step=`: `what` names the argument in the message, and `least` is the smallest
    value taken. The largest is 2**63 - 1, the most the step column's Int64 holds (`identity.BOUNDS`):
    a step past it was written, and every reader then refused the whole file, so it raises
    `ValueError` here. A tensor is named by its type alone, since its repr would read its values
    (a device sync for one on a GPU)."""
    if isinstance(step, bool) or not isinstance(step, numbers.Integral):
        shown = "" if isinstance(step, torch.Tensor) else f" {step!r}"
        raise TypeError(f"{what} must be an integer of {least} or more, not {type(step).__name__}{shown}")
    value = int(step)
    if value < least:
        raise ValueError(f"{what} must be an integer of {least} or more, not {value}")
    most = _BOUNDS["step"][0]
    if value > most:
        raise ValueError(f"{what} must be at most {most}, the most an Int64 holds, which is the largest step "
                         f"every reader takes; not {value}")
    return value


def _counted_step(step: Any) -> int | None:
    """The step a stopped session counts for `Session.step(step=...)`: the step by `_explicit_step`'s
    rule, or None (counted as a step given none) for one that is no valid step. Never raises. Kept out
    of `step` itself, whose first `try:` begins the code a cut takes the step back in."""
    try:
        return None if step is None else _explicit_step(step)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class _Plan:
    """What `Session` checks and works out from its options before it changes anything
    (`_plan_session`)."""

    grad_every: int
    weight_every: int
    probe_fn: Callable[[nn.Module], Any] | None
    probe_off: str | None  # why `probe=` was given and is not run (`_sharded`), said once
    params: list[tuple[str, torch.Tensor]]
    replicas: list[tuple[str, torch.Tensor]]
    selected: list[tuple[str, nn.Module]]
    routers: dict[str, Router]
    probe_blocks: list[tuple[str, nn.Module]]
    head: tuple[str | None, str | None, str | None]
    scaler: Any
    mirror_scalars: bool = False  # wrap the trackers' logging calls (`mirror.py`)
    auto: Any = None  # what `routers="auto"` resolved (`router_registry.Resolution`), or None without it
    # `token_entropy=True`: the routers whose token entropy is read (`_token_entropy`), and those refused
    # before any hook, with why (`_entropy_refusal`). Both empty without the option.
    entropy_routers: tuple[str, ...] = ()
    entropy_refused: Any = None


def _plan_session(
    model: nn.Module,
    *,
    every: int,
    layers: LayerFilter | Sequence[str] | str | None,
    routers: Mapping[str, Router | int] | str | None,
    grads: bool | int,
    weights: bool | int,
    replica_every: int,
    probe: Any,
    probe_every: int,
    probe_head: str | bool | None,
    replica_params: Any,
    scaler: Any,
    ends_step: Any = None,
    auto_step: bool = True,
    mirror_scalars: bool = False,
    start_step: Any = 0,
    token_entropy: bool = False,
    replica_probe: Any = False,
    resolved: Any = None,
    optimizers: Any = None,
) -> _Plan:
    """Every check `init` and `Session` make of the model and the options, and what they work
    out from them, with nothing changed: no hook, thread, file or global. `init` runs it before
    it resolves the run or opens anything, so an option it rejects leaves everything as it was.
    A layer filter, a `replica_params` filter and `get_output_embeddings` are each called once.
    `resolved`: what the router registry found for `routers="auto"`, when the caller has read it already
    (`init`, to choose the capture mode), so the registry is read once."""
    if hasattr(model, "_orig_mod"):
        raise ValueError("call tensorquill.init(model) before torch.compile(model)")
    # `log`'s rule for `step=` (BUG-05): a bool, a float or anything not an integer raises `TypeError`.
    if not isinstance(every, bool) and isinstance(every, numbers.Integral) and int(every) < 1:
        raise ValueError("every must be at least 1")  # the message it had
    _explicit_step(every, "every", least=1)
    _explicit_step(start_step, "start_step")
    if isinstance(grads, bool):
        grad_every = 1 if grads else 0
    elif isinstance(grads, int) and grads >= 0:
        grad_every = grads
    else:
        raise ValueError("grads must be a bool or a non-negative integer")
    if isinstance(weights, bool):
        weight_every = WEIGHT_EVERY if weights else 0
    elif isinstance(weights, int) and weights >= 0:
        weight_every = weights
    else:
        raise ValueError("weights must be a bool or a non-negative integer")
    if isinstance(replica_every, bool) or not isinstance(replica_every, int) or replica_every < 1:
        raise ValueError("replica_every must be a positive integer")
    if isinstance(probe_every, bool) or not isinstance(probe_every, int) or probe_every < 1:
        raise ValueError("probe_every must be a positive integer")
    if not isinstance(mirror_scalars, bool):
        raise ValueError(f"mirror_scalars must be True or False, not {type(mirror_scalars).__name__}")
    if not isinstance(token_entropy, bool):
        raise ValueError(f"token_entropy must be True or False, not {type(token_entropy).__name__}")
    if not isinstance(replica_probe, bool):
        raise ValueError(f"replica_probe must be True or False, not {type(replica_probe).__name__}")
    probe_fn = probe_callable(probe) if probe is not None else None
    probe_off = None
    if probe_fn is not None:
        # The author, Nov 24, 2026: on a sharded model the probe is off. Its forward would be a
        # collective, and a rank that skipped it (a stopped session) or left it part-way (a probe
        # that raised) leaves its peers' collectives to meet its next training ones: on two Gloo
        # ranks one process aborted and the other waited. Not an error: the rest is captured.
        how = _sharded(model)
        if how is not None:
            probe_fn = None
            probe_off = (
                f"the model is sharded across ranks ({how}), so a probe's forward would be a collective"
                " that every rank must enter"
            )
    if ends_step is not None:
        # Wave AE, section 3, this page's reading: refused here, never inside a step.
        if not isinstance(ends_step, torch.optim.Optimizer):
            raise ValueError(f"ends_step must be a torch.optim.Optimizer, not {type(ends_step).__name__}")
        model_ids = {id(p) for p in model.parameters()}
        if not any(id(p) in model_ids for group in ends_step.param_groups for p in group["params"]):
            raise ValueError("ends_step must be an optimizer that holds at least one of the model's parameters")
        if not auto_step:
            raise ValueError("ends_step cannot be combined with auto_step=False: session.step() ends each step there")
        if scaler is not None and scaler.is_enabled():
            raise ValueError("ends_step cannot be combined with scaler=: scaler.update() ends each step there")
    _check_given_optimizers(optimizers, model, auto_step)
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    # The parameters the cross-GPU drift check compares: every trainable parameter by
    # default (data parallelism), or only the replicated ones under tensor parallelism.
    replicas = _select_replica_params(params, replica_params)
    selected = _select_layers(model, layers, root=True)
    modules = dict(model.named_modules())
    auto = None
    if isinstance(routers, str) and routers == "auto":
        # Lane SR2: the routers from the registry, an exact class and the model's configuration, here,
        # before any hook is registered; nothing is called in the model. Only this option reads the
        # registry, so a run that does not pass it plans what it planned before.
        auto = resolved if resolved is not None else _router_registry.resolve(model)
        family = auto.entry.family if auto.entry is not None else auto.model_class
        routers = {
            name: Router(
                n,
                k,
                indices=_AutoIndices(family) if form == _router_registry.INDICES else None,
                logits=_AutoLogits(family, n) if form == _router_registry.INDICES else None,
            )
            for name, (n, k, form) in auto.routers.items()
        }
    if auto is None:
        for name, spec in (routers or {}).items():
            _check_router(name, spec)
    planned_routers = {
        name: spec if isinstance(spec, Router) else Router(int(spec))
        for name, spec in (routers or {}).items()
    }
    unknown = [name for name in planned_routers if name not in modules]
    if unknown:
        raise ValueError(f"no such router modules: {unknown}")
    probe_blocks: list[tuple[str, nn.Module]] = []
    head: tuple[str | None, str | None, str | None] = (None, None, None)
    if probe_fn is not None:
        probe_blocks = _select_layers(model, "blocks")
        head = find_head(model, probe_head)
    entropy_refused: dict[str, str] = {}
    if token_entropy:
        if not planned_routers and auto is None:
            # Asked for and nothing to read: refused here, as an option is, never left to read as not configured.
            raise ValueError("token_entropy=True reads routers' logits, and no router is named: pass routers=")
        for name in auto.refused if auto is not None else ():
            # `routers="auto"` refused it before any hook (or found none, under the model's class): no logits read.
            entropy_refused[name] = ("its expert loads are not counted (moe_refused says why), so its logits are not "
                                     "read either")
        for name, spec in planned_routers.items():
            why = _entropy_refusal(name, spec, auto)
            if why is not None:
                entropy_refused[name] = why
    return _Plan(
        grad_every=grad_every, weight_every=weight_every, probe_fn=probe_fn, probe_off=probe_off, params=params,
        replicas=replicas,
        selected=selected, routers=planned_routers, probe_blocks=probe_blocks, head=head,
        scaler=scaler if scaler is not None and scaler.is_enabled() else None,
        mirror_scalars=mirror_scalars, auto=auto,
        entropy_routers=tuple(name for name in planned_routers if token_entropy and name not in entropy_refused),
        entropy_refused=entropy_refused,
    )


def _check_given_optimizers(optimizers: Any, model: nn.Module, auto_step: bool) -> None:
    """`init(optimizers=...)`'s checks, before anything is opened: with `auto_step=False` only, a list or tuple
    of objects with `param_groups` (a list of mappings each with a list or tuple under `"params"`), each holding
    at least one of the model's parameters. Host reads only."""
    if optimizers is None:
        return
    if auto_step:
        raise ValueError("optimizers= is for auto_step=False: with automatic steps the optimizer hooks see every "
                         "optimizer that steps")
    if not isinstance(optimizers, (list, tuple)):
        raise TypeError(f"optimizers must be a list or tuple of optimizers, not {type(optimizers).__name__}")
    model_ids = {id(p) for p in model.parameters()}
    for optimizer in optimizers:
        groups = getattr(optimizer, "param_groups", None)
        if not isinstance(groups, (list, tuple)) or not all(
            isinstance(group, Mapping) and isinstance(group.get("params"), (list, tuple)) for group in groups
        ):
            raise ValueError(f"optimizers= takes objects with param_groups (a list of dicts with 'params'), "
                             f"not {type(optimizer).__name__}")
        if not any(id(p) in model_ids for group in groups for p in group["params"]):
            raise ValueError(f"each of optimizers= must hold one of the model's parameters; a "
                             f"{type(optimizer).__name__} given holds none")


def _select_replica_params(
    params: list[tuple[str, torch.Tensor]], selection: Any
) -> list[tuple[str, torch.Tensor]]:
    """`None`: every trainable parameter. A callable: those for which `fn(name, param)` is
    true. Otherwise an iterable of parameters or parameter names."""
    if selection is None:
        return list(params)
    if callable(selection):
        return [(name, p) for name, p in params if selection(name, p)]
    wanted = list(selection)
    names = {name for name in wanted if isinstance(name, str)}
    ids = {id(p) for p in wanted if isinstance(p, torch.Tensor)}
    if len(names) + len(ids) != len(wanted):
        raise TypeError("replica_params must be a callable, or parameters or parameter names")
    chosen = [(name, p) for name, p in params if name in names or id(p) in ids]
    missing = names - {name for name, _ in chosen}
    if missing or len(ids) != sum(1 for _, p in chosen if id(p) in ids):
        raise ValueError(f"replica_params names no trainable parameter of this model: {sorted(missing) or 'a tensor'}")
    return chosen


def _beat_interval(value: Any) -> float | None:
    """`heartbeat_seconds` as the beat file's interval: a real number above 0 and finite, else None (no
    beat file). Nothing is said of another value: without `endpoint=`, `init` has never read it."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        seconds = float(value)
    except Exception:  # noqa: BLE001
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _compress_form(compress: Any, sink: Any) -> str | None:
    """`init(compress=...)` checked: None or `"gzip"`, `TENSORQUILL_COMPRESS` when not given (its empty
    value is not given; another value is said once and the plain form written). Raises ValueError for
    another value given here, and for one given with `sink=`."""
    if compress is None:
        given = os.environ.get(COMPRESS_ENV) or None
        if given is None or sink is not None:
            return None  # the environment's setting is for init's own file; a sink of the caller's decides
        if given not in COMPRESS_FORMS:
            # As a project name from the environment is made to fit (`manifest.resolve_project`): a value
            # TensorQuill was never given in the call does not stop a run from starting.
            _manifest._say(f"{COMPRESS_ENV} is {given!r}, not one of {list(COMPRESS_FORMS)}, so this session writes "
                           "the plain .jsonl records file. Pass compress= to choose.", stacklevel=4)
            return None
        return given
    if not isinstance(compress, str) or compress not in COMPRESS_FORMS:
        raise ValueError(f"compress must be None or one of {list(COMPRESS_FORMS)}, got {compress!r}")
    if sink is not None:
        raise ValueError("compress= is for init's own records file; with sink=, the sink's file decides "
                         "(tensorquill.JsonlSink writes the gzip form for a path ending in .jsonl.gz)")
    return compress


def _min_free_bytes(value: Any) -> int | None:
    """`init(min_free_bytes=...)` checked: None or 0 (never looked at, given as None) or a whole number of
    bytes. Raises TypeError for a bool, a float or another type, ValueError for a negative number."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"min_free_bytes must be None or a whole number of bytes, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"min_free_bytes must be None, 0 or more, got {value}")
    return int(value) or None
