"""`scan()` (`tensorquill.preflight.scan`): a pre-flight report over checks the SDK already makes, before any training step.

`scan(model, optimizers=None, *, routers=None)` asks, of a model and its optimizers as they are now, the questions
`init` and a session's first step ask without a step's data (the rule for pre-flight checks: only what is wrong in every setup is an invariant), and
says each answer as a finding:

    {"check": str, "class": "invariant" | "observation", "status": "ok" | "found" | "not_checked",
     "why": str, "names": [str, ...]}

Only what is wrong in every setup is an `invariant`: a trainable parameter no optimizer holds. A setting that is
normal somewhere (a model sharded across ranks, an optimizer that also holds master copies, settings that do not
promise bit-identical replicas) is an `observation`, with its context in `why`. What cannot be told before a step
(whether a router's output can be read, which parameters an optimizer holds when none is given) reads
`not_checked` with the reason, never `ok`.

Each check is the rule the capture applies, called here: `capture_options._ownership`,
`_check_given_optimizers`' rule, `_sharded`, `_ddp_config_verdict`, `_holds_shard_view`, `capture_routers._check_router`
and `_entropy_refusal`, `router_registry.resolve`, `manifest.numerical_settings_block` and the replica judge's
`bitwise_expected` (`evidence_replica._settings_said`). docs/adr/sdk-capture/pre-flight-role-hardware-mps-rows.md lists every
check the SDK makes at `init` or at the first step and which of them are here. The module is `preflight`, not `scan`:
the package gives its names lazily, and a submodule named `scan` would bind `tensorquill.scan` to the module once
imported, so `tensorquill.scan(model)` would call a module.

It registers no hook, runs no forward pass, changes nothing on the model or the optimizers, starts no thread, writes
no file and never raises: a check that raises reads `not_checked` with what it raised. A model wrapped by
`torch.compile` is read through its `_orig_mod` (and the finding `init_before_compile` says `init` would refuse it);
a model wrapped by DistributedDataParallel or FSDP is read as given, as `init` reads it, so router names carry the
wrapper's prefix (`module.`).

Imports torch, the standard library, `capture_options.py`, `capture_routers.py`, `capture_frozen.py`, `manifest.py`
and `router_registry.py`; `evidence_replica.py` and `capture_updates.py` inside the one check that reads each.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn

from . import manifest as _manifest
from . import router_registry as _router_registry
from .capture_options import (
    _auto_routers, _ddp_config_verdict, _holds_shard_view, _ownership, _sharded,
)
from .capture_routers import Router, _auto_refusal, _check_router, _entropy_refusal
from .capture_frozen import FROZEN_SAMPLES, FrozenWatch, check_options as _frozen_options, enabled as _frozen_enabled
from .reply_endings import TEMPLATE_CHECK, check_template

INVARIANT = "invariant"
OBSERVATION = "observation"
OK, FOUND, NOT_CHECKED = "ok", "found", "not_checked"
FIRST_FORWARD = "whether its output can be read is judged at its first forward pass, which scan does not run"


def _finding(check: str, klass: str, status: str, why: str, names: Any = ()) -> dict[str, Any]:
    return {"check": check, "class": klass, "status": status, "why": why, "names": [str(n) for n in names]}


def _raised(error: BaseException) -> str:
    text = f"{type(error).__name__}: {error}"
    return f"reading it raised {text[:200]}"


def _label(index: int, optimizer: Any) -> str:
    return f"optimizers[{index}] ({type(optimizer).__name__})"


def _param_groups(optimizer: Any) -> list[Any] | None:
    """`optimizer.param_groups` when it is what `_check_given_optimizers` takes (a list or tuple of mappings, each
    with a list or tuple under `"params"`), else None."""
    groups = getattr(optimizer, "param_groups", None)
    if not isinstance(groups, (list, tuple)) or not all(
        isinstance(group, Mapping) and isinstance(group.get("params"), (list, tuple)) for group in groups
    ):
        return None
    return list(groups)


class _Model:
    """What the checks read of the model, read once: the module (inside `torch.compile`'s wrapper), the trainable
    parameters as `init` takes them, every parameter's id, and the modules by name."""

    def __init__(self, model: nn.Module) -> None:
        inner = getattr(model, "_orig_mod", None)
        self.compiled = isinstance(inner, nn.Module)
        self.module: nn.Module = inner if self.compiled else model
        self.trainable = [(name, p) for name, p in self.module.named_parameters() if p.requires_grad]
        self.ids = {id(p) for p in self.module.parameters()}
        self.modules = dict(self.module.named_modules())


def _compiled(m: _Model, _: Any) -> dict[str, Any]:
    if m.compiled:
        return _finding("init_before_compile", OBSERVATION, FOUND,
                        "the model is wrapped by torch.compile: tensorquill.init refuses it (call init on the module "
                        "before compiling it, so its hooks are traced); scan read the module inside")
    return _finding("init_before_compile", OBSERVATION, OK, "the model is not wrapped by torch.compile")


def _optimizer_list(optimizers: Any) -> list[Any] | str:
    if optimizers is None:
        return "no optimizer was given"
    if _param_groups(optimizers) is not None:
        return [optimizers]
    if isinstance(optimizers, (list, tuple)):
        return list(optimizers)
    return f"optimizers= is a {type(optimizers).__name__}, not an optimizer or a list or tuple of them"


def _ownership_checks(m: _Model, optimizers: Any) -> list[dict[str, Any]]:
    """The invariant (`optimizer_ownership`: each trainable parameter is held by an optimizer given) and the two
    observations about the optimizers given: one that holds none of the model's parameters (`init(optimizers=...)`
    refuses it), and one that also holds tensors that are not the model's, which makes ownership unknown."""
    given = _optimizer_list(optimizers)
    if isinstance(given, str):
        why = (f"{given}; which parameters an optimizer holds is learnt when it steps (or from init(optimizers=...) "
               "with auto_step=False)")
        return [_finding("optimizer_ownership", INVARIANT, NOT_CHECKED, why),
                _finding("optimizer_holds_model_parameters", OBSERVATION, NOT_CHECKED, why),
                _finding("optimizer_holds_other_tensors", OBSERVATION, NOT_CHECKED, why)]
    not_optimizers = [_label(i, o) for i, o in enumerate(given) if _param_groups(o) is None]
    usable = [(i, o) for i, o in enumerate(given) if _param_groups(o) is not None]
    holding = [o for _, o in usable if any(id(p) in m.ids for g in o.param_groups for p in g["params"])]
    none_held = [_label(i, o) for i, o in usable if not any(id(p) in m.ids for g in o.param_groups for p in g["params"])]
    out: list[dict[str, Any]] = []
    if not_optimizers or none_held:
        parts = []
        if none_held:
            parts.append("holds none of the model's parameters: another model's optimizer, or one that steps "
                         "flattened or copied parameters (DeepSpeed ZeRO, Megatron-LM, FSDP1), which the capture "
                         "reads with auto_step=False; init(optimizers=...) refuses such an optimizer")
        if not_optimizers:
            parts.append("has no param_groups (a list of dicts with 'params'), so what it holds cannot be read")
        out.append(_finding("optimizer_holds_model_parameters", OBSERVATION, FOUND,
                            "an optimizer given " + "; and one ".join(parts), none_held + not_optimizers))
    else:
        out.append(_finding("optimizer_holds_model_parameters", OBSERVATION, OK,
                            "every optimizer given holds at least one of the model's parameters"))
    foreign = [_label(i, o) for i, o in usable if any(o is h for h in holding) and
               any(id(p) not in m.ids for g in o.param_groups for p in g["params"])]
    if foreign:
        out.append(_finding("optimizer_holds_other_tensors", OBSERVATION, FOUND,
                            "an optimizer given holds tensors that are not this model's parameters (master copies, "
                            "another module's weights), normal under mixed precision or when one optimizer steps "
                            "several models; which trainable parameters are held is then unknown", foreign))
    else:
        out.append(_finding("optimizer_holds_other_tensors", OBSERVATION, OK,
                            "no optimizer given that holds the model's parameters holds anything else"))
    names, params = [n for n, _ in m.trainable], [p for _, p in m.trainable]
    found = _ownership(holding, m.ids, names, params, auto_step=True)
    if found["state"] != "known":
        why = (found["reason"] if holding else
               "no optimizer given holds any of this model's parameters, so which are held cannot be told")
        out.insert(0, _finding("optimizer_ownership", INVARIANT, NOT_CHECKED, why))
    elif found["unheld"]:
        out.insert(0, _finding("optimizer_ownership", INVARIANT, FOUND,
                               f"{found['unheld_count']} trainable parameter{'s' if found['unheld_count'] != 1 else ''} "
                               "no optimizer given holds: such a parameter gets a gradient and is never updated",
                               found["unheld"]))
    else:
        out.insert(0, _finding("optimizer_ownership", INVARIANT, OK,
                               "every trainable parameter is held by an optimizer given"))
    return out


def _sharding(m: _Model, optimizers: Any) -> dict[str, Any]:
    """How the model is sharded across ranks, as the capture reads it: FSDP1 or FSDP2 (`_sharded`), and Megatron-LM's
    distributed optimizer (a `ddp_config` with `use_distributed_optimizer`, a parameter marked
    `main_param_sharded`, or an optimizer given that holds a view of part of a parameter's storage)."""
    seen: list[str] = []
    how = _sharded(m.module)
    if how is not None:
        seen.append(how)
    verdict = _ddp_config_verdict(list(m.modules.values()))
    if verdict is True:
        seen.append("Megatron-LM's distributed optimizer, a ddp_config with use_distributed_optimizer")
    elif verdict is None:
        if any(getattr(p, "main_param_sharded", False) is True for _, p in m.trainable):
            seen.append("Megatron-LM's distributed optimizer, parameters marked main_param_sharded")
        else:
            given = _optimizer_list(optimizers)
            params = [p for _, p in m.trainable]
            if not isinstance(given, str) and any(
                _param_groups(o) is not None
                and not any(id(p) in m.ids for g in o.param_groups for p in g["params"])
                and _holds_shard_view(o, params, m.ids)
                for o in given
            ):
                seen.append("an optimizer given holds shards of the parameters, as Megatron-LM's distributed "
                            "optimizer does")
    if seen:
        return _finding("sharding", OBSERVATION, FOUND,
                        f"the model is sharded across ranks ({'; '.join(seen)}): normal for a large model; the probe "
                        "is then off under FSDP1 (its forward would be a collective) and run by every rank at the same steps "
                        "under FSDP2, "
                        "and gradients kept in main_grad are not read where only this rank's shard is reduced", seen)
    return _finding("sharding", OBSERVATION, OK,
                    "no FSDP wrapper or fully_shard module, no sharded DTensor parameter, no Megatron-LM ddp_config or "
                    "main_param_sharded mark was found; DeepSpeed ZeRO is not seen from the model (an optimizer that "
                    "holds none of its parameters shows it)")


def _meta(m: _Model, _: Any) -> dict[str, Any]:
    names = [name for name, p in m.module.named_parameters() if p.device.type == "meta"]
    if names:
        return _finding("parameters_on_meta", OBSERVATION, FOUND,
                        "parameters on meta hold no values, so their gradients, weights and replica fingerprints are "
                        "not read; normal before to_empty, and then call tensorquill.init after it", names)
    return _finding("parameters_on_meta", OBSERVATION, OK, "no parameter is on meta")


def _exact_weights(m: _Model, _: Any) -> dict[str, Any]:
    names = sorted({str(p.device) for _, p in m.trainable if p.device.type == "mps"})
    if names:
        return _finding("weights_compared_exactly", OBSERVATION, FOUND,
                        "parameters on Apple MPS are read in float32, not float64, so the weight check compares none "
                        "of them and weights_unchanged names none", names)
    return _finding("weights_compared_exactly", OBSERVATION, OK,
                    "no trainable parameter is on Apple MPS, where weights are read in float32 only")


def _router_checks(m: _Model, routers: Any) -> list[dict[str, Any]]:
    """Router readability as `init` judges it before any hook (`routers="auto"` through the registry, a hand-given
    router's expert count and top_k, its module's name), and whether its token entropy would be read
    (`token_entropy=True`); what only a forward shows reads not_checked."""
    if routers is None:
        return []
    refused: dict[str, str] = {}
    planned: dict[str, Router] = {}
    auto = None
    if isinstance(routers, str):
        if routers != "auto":
            return [_finding("router_readable", OBSERVATION, FOUND,
                             f'routers must be "auto" or a mapping of module names to Routers, not {routers!r}')]
        auto = _router_registry.resolve(m.module)
        refused = {name: _auto_refusal(name, why, auto) for name, why in auto.refused.items()}
        planned = _auto_routers(auto)
    elif isinstance(routers, Mapping):
        for name, spec in routers.items():
            try:
                _check_router(name, spec)
            except ValueError as error:
                refused[str(name)] = str(error)
                continue
            if name not in m.modules:
                refused[str(name)] = f"no module of the model is named {name!r}"
                continue
            planned[name] = spec if isinstance(spec, Router) else Router(int(spec))
    else:
        return [_finding("router_readable", OBSERVATION, FOUND,
                         f"routers must be \"auto\" or a mapping, not a {type(routers).__name__}")]
    out = []
    if refused:
        out.append(_finding("router_readable", OBSERVATION, FOUND,
                            "; ".join(f"{name}: {why}" for name, why in refused.items()), list(refused)))
    if planned:
        out.append(_finding("router_readable", OBSERVATION, NOT_CHECKED,
                            f"{len(planned)} router{'s' if len(planned) != 1 else ''} named: {FIRST_FORWARD}",
                            list(planned)))
    entropy = {name: why for name, spec in planned.items()
               if (why := _entropy_refusal(name, spec, auto)) is not None}
    if entropy:
        out.append(_finding("router_token_entropy", OBSERVATION, FOUND,
                            "with token_entropy=True these routers' token entropy would not be read: "
                            + "; ".join(f"{name}: {why}" for name, why in entropy.items()), list(entropy)))
    rest = [name for name in planned if name not in entropy]
    if rest:
        out.append(_finding("router_token_entropy", OBSERVATION, NOT_CHECKED,
                            "with token_entropy=True these routers' logits would be read; whether their output holds "
                            "logits is judged at the first forward pass", rest))
    return out


def _frozen_checks(m: _Model, optimizers: Any, frozen_check: Any) -> list[dict[str, Any]]:
    """What `init(frozen_check=...)` would watch (`frozen_check_scope`: the tensors, the refused names with their
    reasons and the patterns that matched nothing, planned by `capture_frozen.FrozenWatch` with no hook and no device
    work), and the frozen parameters an optimizer given holds (`frozen_held_by_optimizer`): PyTorch's optimizers
    leave a parameter without a gradient as it is, so this is an observation, but an optimizer that decays or moves a
    parameter without one, or one built before a freeze and stepped after an unfreeze, changes it."""
    _frozen_options(frozen_check, FROZEN_SAMPLES)
    out: list[dict[str, Any]] = []
    if _frozen_enabled(frozen_check):
        plan = FrozenWatch(m.module, frozen_check, FROZEN_SAMPLES, 1, lambda _: None, _sharded(m.module))
        watched = [e.name for e in plan.entries]
        aliases = sum(len(e.aliases) for e in plan.entries)
        if plan.off is not None:
            out.append(_finding("frozen_check_scope", OBSERVATION, FOUND,
                                f"frozen_check= would be unavailable: {plan.off}", list(plan.refused)))
        elif plan.refused or plan.unmatched:
            parts = [f"{name}: {why}" for name, why in plan.refused.items()]
            parts += [f"the pattern {p!r} matches no parameter name" for p in plan.unmatched]
            out.append(_finding("frozen_check_scope", OBSERVATION, FOUND,
                                f"{len(watched)} frozen tensor{'s' if len(watched) != 1 else ''} would be watched; "
                                "not watched: " + "; ".join(parts), [*plan.refused, *plan.unmatched]))
        else:
            out.append(_finding("frozen_check_scope", OBSERVATION, OK,
                                f"{len(watched)} frozen tensor{'s' if len(watched) != 1 else ''} would be watched"
                                + (f" ({aliases} more names share their storage)" if aliases else "")
                                + f", {FROZEN_SAMPLES} positions and the norm each", watched))
    given = _optimizer_list(optimizers)
    if isinstance(given, str):
        out.append(_finding("frozen_held_by_optimizer", OBSERVATION, NOT_CHECKED,
                            f"{given}; which frozen parameters an optimizer holds cannot be told"))
        return out
    frozen = {id(p): name for name, p in m.module.named_parameters() if not p.requires_grad}
    held = sorted({frozen[id(p)] for o in given if _param_groups(o) is not None
                   for g in o.param_groups for p in g["params"] if id(p) in frozen})
    if held:
        out.append(_finding("frozen_held_by_optimizer", OBSERVATION, FOUND,
                            f"{len(held)} frozen parameter{'s' if len(held) != 1 else ''} an optimizer given holds: "
                            "PyTorch's optimizers leave one without a gradient as it is, but weight decay or momentum "
                            "applied without a gradient, or a later unfreeze, would change it (frozen_check= sees that)",
                            held))
    else:
        out.append(_finding("frozen_held_by_optimizer", OBSERVATION, OK,
                            "no optimizer given holds a frozen parameter"))
    return out


def _numerical_settings(_: _Model, __: Any) -> dict[str, Any]:
    """The numerical settings as `init` records them, and what the replica judge's rule says they promise:
    bit-identical replicas only with deterministic algorithms on, not warn-only, and cudnn.benchmark off."""
    from .evidence_replica import _settings_said

    block = _manifest.numerical_settings_block()
    settings = block.get("settings")
    if not isinstance(settings, Mapping):
        return _finding("numerical_settings", OBSERVATION, NOT_CHECKED,
                        str(block.get("not_read") or "the numerical settings could not be read"))
    said = _settings_said([0], {0: settings})
    shown = []
    for name, entry in settings.items():
        if isinstance(entry, Mapping):
            shown.append(f"{name}={entry['value']!r}" if "value" in entry else f"{name}: not read")
    if said.get("bitwise_expected"):
        return _finding("numerical_settings", OBSERVATION, OK,
                        "deterministic algorithms are on and not warn-only, and cudnn.benchmark is off: replicas "
                        "with the same settings are promised bit-identical", shown)
    return _finding("numerical_settings", OBSERVATION, FOUND,
                    "these settings do not promise bit-identical replicas (that needs deterministic algorithms on, "
                    "not warn-only, and cudnn.benchmark off), which is how most training runs; a replica drift is "
                    "then reported with bitwise_expected false", shown)


UPDATE_READER_NOT_PROOF = ("a reader declared or given is not proof that it gives a value: what it gives is checked at "
                           "each step, and a parameter it leaves out is said in update_not_read")


def _update_reader_check(m: _Model, optimizers: Any, update_adapters: Any) -> dict[str, Any]:
    """`update_reader`: for each optimizer given, which reader the session would read its update size with
    (`capture_updates.resolve`, the session's own resolver, with `update_adapters` checked as `init` checks them), or
    why it would read none. Calls no reader and takes no step; of the optimizer it reads its class and the keys of its
    `state` (`capture._not_adam`), which runs a property of that name where the optimizer's class defines one, and
    calls none of its methods. An observation: a run
    of an optimizer with no reader is normal, and says so in `update_not_read`."""
    from . import capture_updates as _updates

    given = _optimizer_list(optimizers)
    if isinstance(given, str):
        return _finding("update_reader", OBSERVATION, NOT_CHECKED,
                        f"{given}; which reader reads an optimizer's update size is decided when it steps")
    try:
        table = _updates.check_adapters(update_adapters, True)
    except ValueError as error:
        return _finding("update_reader", OBSERVATION, FOUND, f"init would refuse update_adapters: {error}")
    said, unread = [], []
    for index, optimizer in enumerate(given):
        label = _label(index, optimizer)
        found = _updates.resolve(optimizer, table)
        if found.source == _updates.EXPLICIT:
            said.append(f"{label}: the reader given in update_adapters")
        elif found.source == _updates.PROVIDER:
            said.append(f"{label}: its own {_updates.PROVIDER_METHOD}()")
        elif found.source == _updates.BUILTIN:
            said.append(f"{label}: Adam's own reading")
        else:
            unread.append(label)
            before = "" if getattr(optimizer, "state", None) else (
                " (said before its first step: one that keeps exp_avg and exp_avg_sq in its state is told so once it "
                "has stepped)")
            said.append(f"{label}: no reader, {found.why}{before}")
    why = "; ".join(said) + "; " + UPDATE_READER_NOT_PROOF
    return _finding("update_reader", OBSERVATION, FOUND if unread else OK, why, unread)


_CHECKS: tuple[tuple[str, str, Callable[..., Any]], ...] = (
    ("init_before_compile", OBSERVATION, _compiled),
    ("optimizer_ownership", INVARIANT, _ownership_checks),
    ("sharding", OBSERVATION, _sharding),
    ("parameters_on_meta", OBSERVATION, _meta),
    ("weights_compared_exactly", OBSERVATION, _exact_weights),
    ("numerical_settings", OBSERVATION, _numerical_settings),
)


def scan(
    model: nn.Module, optimizers: Any = None, *, routers: Any = None, frozen_check: Any = None, tokenizer: Any = None,
    reply_endings: Any = None, update_adapters: Any = None,
) -> list[dict[str, Any]]:
    """The pre-flight findings for `model` (and `optimizers`: one optimizer, or a list or tuple of them; and
    `routers`: `"auto"` or a mapping as `init` takes them), in a fixed order: `init_before_compile`,
    `optimizer_ownership`, `optimizer_holds_model_parameters`, `optimizer_holds_other_tensors`, `sharding`,
    `parameters_on_meta`, `weights_compared_exactly`, `numerical_settings`, then, with `routers`,
    `router_readable` and `router_token_entropy`, then, with `frozen_check` (as `init` takes it),
    `frozen_check_scope` and `frozen_held_by_optimizer`, then, with `tokenizer` (one with a chat template),
    `reply_terminator_template`: whether the template's assistant span ends on a terminator `reply_endings` (a
    `tensorquill.reply_endings.ReplyEndings`) declares (`reply_endings.check_template`; an observation, a template
    risk), then, with `update_adapters` (as `init` takes them; an empty mapping asks about the optimizers' own and the
    built-in readers alone), `update_reader` (`_update_reader_check`). See the module's docstring. Never raises."""
    findings: list[dict[str, Any]] = []
    try:
        if not isinstance(model, nn.Module):
            return [_finding("model", OBSERVATION, NOT_CHECKED,
                             f"scan reads a torch.nn.Module, not a {type(model).__name__}")]
        m = _Model(model)
    except Exception as error:  # noqa: BLE001
        return [_finding("model", OBSERVATION, NOT_CHECKED, _raised(error))]
    with torch.no_grad():
        for check, klass, run in _CHECKS:
            try:
                got = run(m, optimizers)
                findings.extend(got if isinstance(got, list) else [got])
            except Exception as error:  # noqa: BLE001
                findings.append(_finding(check, klass, NOT_CHECKED, _raised(error)))
        try:
            findings.extend(_router_checks(m, routers))
        except Exception as error:  # noqa: BLE001
            findings.append(_finding("router_readable", OBSERVATION, NOT_CHECKED, _raised(error)))
        if frozen_check is not None:
            try:
                findings.extend(_frozen_checks(m, optimizers, frozen_check))
            except Exception as error:  # noqa: BLE001
                findings.append(_finding("frozen_check_scope", OBSERVATION, NOT_CHECKED, _raised(error)))
    if tokenizer is not None:
        try:
            findings.append(check_template(tokenizer, reply_endings))
        except Exception as error:  # noqa: BLE001
            findings.append(_finding(TEMPLATE_CHECK, OBSERVATION, NOT_CHECKED, _raised(error)))
    if update_adapters is not None:
        try:
            findings.append(_update_reader_check(m, optimizers, update_adapters))
        except Exception as error:  # noqa: BLE001
            findings.append(_finding("update_reader", OBSERVATION, NOT_CHECKED, _raised(error)))
    return findings
