"""The checks of `init`'s and `Session`'s arguments, and the plan `Session` works out from them before it
changes anything, below `Session`. Moved out of `capture.py` as it stood, which re-exports every name here,
so `tensorquill.capture.<name>` still resolves.

- The plan: `_plan_session` makes every check of the model and the options and returns a `_Plan`; it reads
  how the model is sharded (`_sharded`), the routers given (`_check_router`, from `capture_routers.py`), the
  watched blocks (`_select_layers`, from `capture_stats.py`), the optimizers given
  (`_check_given_optimizers`) and the replica probe's parameters (`_select_replica_params`).
- Rules a session applies to its optimizers and modules, as functions `preflight.py` calls too: `_ownership`
  (`optimizer_ownership`), `_holds_shard_view` and `_ddp_config_verdict` (Megatron-LM's distributed optimizer).
- The settings it checks against: `CAPTURE_MODES` and `WEIGHT_EVERY`.
- One argument each: a step given to `session.log` or `session.step` (`_explicit_step`, `_counted_step`),
  `heartbeat_seconds` (`_beat_interval`), `compress` (`_compress_form`) and `min_free_bytes`
  (`_min_free_bytes`).

`_plan_session` looks `_sharded` up here, where its test replaces it.

Imports torch, the standard library, `capture_stats.py`, `capture_routers.py` and the package's
`probe.py`, `sink.py`, `manifest.py`, `router_registry.py`, `identity.py` and `distributed.py` only. It must not import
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

from .probe import check_attention_readers, find_head, held_gathered_why, probe_callable
from .sink import COMPRESS_ENV, COMPRESS_FORMS
from . import manifest as _manifest
from . import router_registry as _router_registry
from .identity import BOUNDS as _BOUNDS
from .distributed import unwrap_local
from .capture_stats import LayerFilter, _DTensor, _select_layers
from .capture_routers import Router, _AutoIndices, _AutoLogits, _check_router, _entropy_refusal
from .capture_updates import check_adapters


WEIGHT_EVERY = 50


CAPTURE_MODES: dict[str, dict[str, Any]] = {
    "routers": {"layers": (), "grads": False, "weights": False},
    "full": {"layers": "blocks", "grads": True, "weights": True},
}


def _sharding(model: nn.Module) -> dict[str, str]:
    """Each kind of sharding found anywhere in `model` (`fsdp1`, `fsdp2`) with the words of the first place it was
    found; empty when none is, or when anything unexpected is met. FSDP1: a `FullyShardedDataParallel` wrapper, at
    the root or nested, or a module inside one (FSDP1 marks every module it manages with `_is_fsdp_managed_module`
    and every original parameter it flattened with `_fsdp_flattened`). FSDP2: a module `fully_shard` was applied
    to, or a parameter that is a DTensor with a `Shard` placement, which is what a module inside one holds. FSDP2
    marks the modules it manages with `_is_fsdp_managed_module` too (PyTorch 2.6.0 and 2.15.0), so in a model that
    holds a module `fully_shard` was applied to that mark is not read as FSDP1; FSDP1 is still found there by its
    wrapper or its flattened parameters. Read from types and attributes on this rank alone, so asking adds no
    collective."""
    found: dict[str, str] = {}
    try:
        fsdp = sys.modules.get("torch.distributed.fsdp")
        v1 = getattr(fsdp, "FullyShardedDataParallel", None)
        v2 = getattr(fsdp, "FSDPModule", None)
        inside = "FSDP1, inside a FullyShardedDataParallel wrapper"
        ones: list[tuple[bool, str]] = []
        unit = False
        for module in model.modules():
            if isinstance(v1, type) and isinstance(module, v1):
                ones.append((False, "FSDP1, FullyShardedDataParallel"))
            if isinstance(v2, type) and isinstance(module, v2):
                unit = True
                found.setdefault("fsdp2", "FSDP2, fully_shard")
            if getattr(module, "_is_fsdp_managed_module", False) is True:
                ones.append((True, inside))
        for parameter in model.parameters():
            if getattr(parameter, "_fsdp_flattened", False) is True:
                ones.append((False, inside))
            if _DTensor is not None and isinstance(parameter, _DTensor) and any(
                type(placement).__name__ == "Shard" for placement in parameter.placements
            ):
                found.setdefault("fsdp2", "FSDP2, sharded DTensor parameters")
        kept = [words for mark, words in ones if not (mark and unit)]
        if kept:
            found["fsdp1"] = kept[0]
    except Exception:  # noqa: BLE001
        return {}
    return found


def _sharded(model: nn.Module) -> str | None:
    """How `model` is sharded across ranks, or None: the words of `_sharding`, FSDP1's where the model holds both
    kinds (an FSDP1 part under an FSDP2 unit reads as FSDP1).

    Under either, a forward is a collective: each sharded unit gathers its parameters from every
    rank. Read from types and attributes on this rank alone, so asking adds no collective, and
    anything unexpected reads as not sharded: this is asked at `init`, which it must never fail.
    Not seen: a model sharded after `init`."""
    found = _sharding(model)
    return found.get("fsdp1") or found.get("fsdp2")


def _sharded_ranks(model: nn.Module) -> int | None:
    """How many ranks a model `_sharded` calls sharded spans, read from the model's own parameters, or None when
    that cannot be read: the size of the device mesh of each DTensor parameter (every dimension of it, so a hybrid
    mesh of two replicas of one shard is two), the largest of them. FSDP2 makes every parameter of a module given
    to `fully_shard` a DTensor on its mesh. A DTensor's mesh is held by this process and its size is the count of
    the ranks it lists (`DeviceMesh.size()`, PyTorch 2.6.0 and 2.15.0 alike), so asking adds no collective and
    imports nothing: `_DTensor` is the class `capture_stats` tried to import at its own import.

    Not the process group or `WORLD_SIZE`: a process whose environment or group says one rank while the model's
    mesh lists several is judged by the mesh, and so is a model whose process group was destroyed after it was
    sharded (a mesh is made only with one: `DeviceMesh` asks the default group for this process's rank, and
    `init_device_mesh` starts the group itself when there is none). No group is started or asked here. A
    parameter on a one-rank slice of a larger mesh reads one, as its forward gathers over that slice alone; the
    probe's decision then also asks the default group (`_group_is_one_rank`), so in a job of several ranks it runs
    as every rank of a model sharded across ranks runs it. FSDP1 holds no DTensor and keeps no mesh, so a model it wraps reads None, as does one with no DTensor
    parameter or one whose mesh cannot be read: the probe's decision takes None as more than one rank."""
    if _DTensor is None:
        return None
    try:
        sizes = [int(p.device_mesh.size()) for p in model.parameters() if isinstance(p, _DTensor)]
    except Exception:  # noqa: BLE001
        return None
    return max(sizes) if sizes else None


def _group_is_one_rank() -> bool:
    """Whether the default process group, where one is initialised, holds one rank: True with no group (none started,
    or destroyed) and with a group of one, False with a larger one or when it cannot be read. Read from
    `torch.distributed` only if it is already imported (nothing is imported here); `get_world_size()` reads the
    group's size on this process, so asking adds no collective. Not `WORLD_SIZE` or any other environment variable."""
    dist = sys.modules.get("torch.distributed")
    try:
        if dist is None or not dist.is_available() or not dist.is_initialized():
            return True
        return int(dist.get_world_size()) == 1
    except Exception:  # noqa: BLE001
        return False


def _group_across_ranks() -> bool:
    """Whether a default process group of more than one rank is initialised, read as `_group_is_one_rank` reads it:
    its store is where the ranks compare their probe options."""
    dist = sys.modules.get("torch.distributed")
    try:
        return dist is not None and dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1
    except Exception:  # noqa: BLE001
        return False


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
    probe_off: str | None
    params: list[tuple[str, torch.Tensor]]
    replicas: list[tuple[str, torch.Tensor]]
    selected: list[tuple[str, nn.Module]]
    routers: dict[str, Router]
    probe_blocks: list[tuple[str, nn.Module]]
    head: tuple[str | None, str | None, str | None]
    scaler: Any
    mirror_scalars: bool = False
    auto: Any = None
    entropy_routers: tuple[str, ...] = ()
    entropy_refused: Any = None
    update_table: Any = None
    probe_ranks: bool = False
    attention_readers: tuple[Any, ...] = ()


def _auto_routers(found: Any) -> dict[str, Router]:
    """The routers `routers="auto"` counts, as `Router`s, from what `router_registry.resolve` found: a router of the
    `INDICES` form reads its chosen ids as the first integer tensor of its output (`_AutoIndices`) and its logits
    where the registry's 5.x layouts put them (`_AutoLogits`); one of the `LOGITS` form is a gate whose output is its
    logits, read with no function. `scoring` is the entry's. Also what the examples build their Granite routers from
    (`examples/moe_dogfood.py`'s `granite_routers`, `examples/overhead_harness.py`'s `registry_routers`), so a
    router's layout is told apart in one place.

    The routers of the `INDICES` form share one `_AutoIndices`, and those of one expert count one `_AutoLogits`:
    PyTorch 2.6 guards a compiled hook on which object these are, so one each per router gave every router of
    blocks compiled one by one a compiled entry of its own, up to PyTorch's limit of 8 (2.15 does not guard them;
    both measured on the CPU on Dec 16, 2026)."""
    family = found.entry.family if found.entry is not None else found.model_class
    scoring = found.entry.scoring if found.entry is not None else "softmax"
    by_ids = [n for n, _, form in found.routers.values() if form == _router_registry.INDICES]
    indices = _AutoIndices(family) if by_ids else None
    logits = {n: _AutoLogits(family, n) for n in set(by_ids)}
    return {
        name: Router(
            n,
            k,
            indices=indices if form == _router_registry.INDICES else None,
            logits=logits[n] if form == _router_registry.INDICES else None,
            scoring=scoring,
        )
        for name, (n, k, form) in found.routers.items()
    }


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
    optimizers: Any = None,
    updates: bool = False,
    update_adapters: Any = None,
    attention_readers: Any = None,
) -> _Plan:
    """Every check `init` and `Session` make of the model and the options, and what they work
    out from them, with nothing changed: no hook, thread, file or global. `init` runs it before
    it resolves the run or opens anything, so an option it rejects leaves everything as it was.
    A layer filter, a `replica_params` filter and `get_output_embeddings` are each called once."""
    if hasattr(model, "_orig_mod"):
        raise ValueError("call tensorquill.init(model) before torch.compile(model)")
    if not isinstance(every, bool) and isinstance(every, numbers.Integral) and int(every) < 1:
        raise ValueError("every must be at least 1")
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
    probe_ranks = False
    how = _sharded(model)
    fsdp2_alone = how is not None and set(_sharding(model)) == {"fsdp2"}
    if how is not None and not (fsdp2_alone and _sharded_ranks(model) == 1 and _group_is_one_rank()):
        held_why = held_gathered_why(model) if fsdp2_alone else None
        if fsdp2_alone and _group_across_ranks() and held_why is None:
            probe_ranks = True  # every rank runs it at the same steps, once `init` finds their options the same
        elif probe_fn is not None:
            probe_fn = None
            probe_off = (
                f"the model is sharded across ranks ({how}), so a probe's forward would be a collective"
                " that every rank must enter"
                + (f", and {held_why}" if held_why is not None else "")
            )
    if ends_step is not None:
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
    update_table = check_adapters(update_adapters, bool(updates))
    readers = check_attention_readers(attention_readers, probe)
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    replicas = _select_replica_params(params, replica_params)
    selected = _select_layers(model, layers, root=True)
    modules = dict(model.named_modules())
    auto = None
    if isinstance(routers, str) and routers == "auto":
        auto = _router_registry.resolve(model)
        routers = _auto_routers(auto)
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
            raise ValueError("token_entropy=True reads routers' logits, and no router is named: pass routers=")
        for name in auto.refused if auto is not None else ():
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
        entropy_refused=entropy_refused, update_table=update_table, probe_ranks=probe_ranks,
        attention_readers=tuple(readers),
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


def _ownership(holding: Sequence[Any], model_param_ids: set[int], param_names: Sequence[str],
               params: Sequence[torch.Tensor], auto_step: bool, raw: bool = False) -> dict[str, Any]:
    """`optimizer_ownership`: whether the optimizers in `holding` (each known to hold one of the model's parameters)
    hold each of `params`, the parameters trainable at `init`, named `param_names`. `{"state": "unknown",
    "reason": ...}` when no optimizer holds one (with `auto_step` False the reason names that the hooks are off), or,
    unless `raw`, when one holds tensors that are not the model's parameters (master copies, another module's
    weights), through which a weight it does not hold may be stepped; else `{"state": "known", "unheld": [...],
    "unheld_count": n}`. `Session._optimizer_ownership` reads it with the optimizers seen stepping or given, and
    `preflight.scan` with the optimizers given to it. Host reads only."""
    if not holding:
        if not auto_step:
            return {"state": "unknown", "reason": "auto_step=False, and no optimizer that holds this model's "
                                                  "parameters was seen stepping or given as optimizers="}
        return {"state": "unknown", "reason": "no optimizer that has stepped holds this model's parameters"}
    held = {id(p) for optimizer in holding for group in optimizer.param_groups for p in group["params"]}
    if not raw and held - model_param_ids:
        return {"state": "unknown", "reason": "an optimizer that stepped holds tensors that are not this model's "
                                              "parameters, master copies or another module's weights, through "
                                              "which a weight it does not hold may be stepped"}
    unheld = [name for name, p in zip(param_names, params) if id(p) not in held]
    return {"state": "known", "unheld": unheld, "unheld_count": len(unheld)}


def _holds_shard_view(optimizer: Any, params: Sequence[torch.Tensor], model_param_ids: set[int]) -> bool:
    """Whether `optimizer` holds, beside none of the model's parameters, a view of part of a parameter's own storage,
    as Megatron-LM's distributed optimizer holds its float32 shards (`Session._note_shards`, which calls it once for
    each optimizer and group sizes, and `preflight.scan`). A mixed-precision optimizer's float32 copies share no storage
    and are no such view. One pass over its tensors and `params`' storages, on the host. Raises what reading a
    storage raises; its callers catch it."""
    storages = set()
    for p in params:
        local = unwrap_local(p)
        if local.device.type != "meta" and local.numel() > 0:
            storages.add(local.untyped_storage().data_ptr())
    storages.discard(0)
    for group in optimizer.param_groups:
        for t in group["params"]:
            if (isinstance(t, torch.Tensor) and id(t) not in model_param_ids
                    and t.device.type != "meta" and t.numel() > 0
                    and t.untyped_storage().data_ptr() in storages):
                return True
    return False


def _ddp_config_verdict(modules: Sequence[Any]) -> bool | None:
    """What the `ddp_config` of `modules` (Megatron-LM's DistributedDataParallel) says: True when one has
    `use_distributed_optimizer` True, False when every one present says otherwise, None when none has one
    (`Session._ddp_verdict`, which passes the modules it keeps weak references to, and `preflight.scan`). Host reads.
    Raises what reading an attribute raises; its callers catch it."""
    seen = False
    for module in modules:
        config = getattr(module, "ddp_config", None) if module is not None else None
        if config is None:
            continue
        seen = True
        if getattr(config, "use_distributed_optimizer", False) is True:
            return True
    return False if seen else None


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
            return None
        if given not in COMPRESS_FORMS:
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
