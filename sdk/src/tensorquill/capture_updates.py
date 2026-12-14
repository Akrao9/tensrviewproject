"""Update readers: the opt-in extension that reads the update size (`update_rms`) from optimizers other than Adam
and AdamW (Dec 14, 2026): what a reader gives, the order readers are tried in, and the checks made of what it gives.

The measurement, for a parameter `p` of `n` elements updated on step `t` with the learning rate `lr_t` applied to it,
is `|| lr_t * d_t(p) ||_2 / sqrt(n)`, worked out in float32 or wider before the result is rounded into the parameter's
storage. The direction `d_t(p)` holds whatever the optimizer folds into the gradient or its moments (coupled weight
decay, momentum, dampening, Nesterov's look-ahead, bias corrections, an orthogonalisation) and leaves out a decoupled
decay applied beside it (AdamW's, Muon's masked one). For Adam and AdamW it is the number recorded since the field
existed. A stored weight delta, an estimate, a norm over several parameters, an L2 norm not divided by `sqrt(n)` and a
shard's RMS are not this number, and a reader that can give only one of them gives nothing.

A reader is found for each optimizer by `resolve`, in this order: an explicit reader given to the session for that
optimizer instance, one given for a type the optimizer is an instance of, the optimizer's own `tensorquill_updates()`
method, the built-in Adam and AdamW reading, and none. A type key matches a subclass only when no class between them
changes the step, the guard `capture._not_adam` applies to Adam's subclasses. Two registered types that both match,
neither a subclass of the other, are ambiguous: the optimizer is not read, and the reason says so.

A reader gives, for each parameter of its optimizer's groups, keyed by the parameter tensor itself: a detached real 0-d
tensor on the parameter's device (measured, a 0 included), None (not updated on this step), or a string (not readable,
with the reason). `value_refusal` holds the checks made on the host, from Python-side attributes only (no value is
read, so no device sync). A value that is not finite or is below 0 is refused on the device by the session, with no
sync (held by a test that needs CUDA), and said when the record is built.

The session (`capture.Session`) keeps a flag beside each staged value: `MEASURED`, `REFUSED_ON_DEVICE`, `STALE` (the
tensor given on an earlier step, unwritten since) and `SHARED` (a parameter two optimizers stepped on one step, one of
them read by a reader). Only `MEASURED` reaches `update_rms`; the others are said under `update_not_read` when the
record is built (any other value is no flag the session writes and reads as not measured, with nothing said,
whatever the rest of the block holds), except on a record whose step the GradScaler skipped for that optimizer, where
nothing was applied and nothing is said. Each optimizer class says each kind of reason once, at most
`REASONS_PER_OPTIMIZER` kinds a session: a later kind is written on the record of the step it was found at, joined to
the earlier ones with that step ("R1; and from step S: R2"), so which record says it does not depend on how far the
writer lags; a reason found on an unrecorded step goes on the last pending record at close.
If the writer has already received every record, close warns instead.

What an orthogonalised step (Muon and its variants) gives depends on the implementation. nanochat's `MuonAdamW` holds
each matrix group's update at `lr * max(1, rows/cols)**0.5 / sqrt(max(rows, cols))` (measured within 5.2e-7 by the
optimizer-experiments lane, Dec 14, 2026, `experiments/optimizer_updates/nanochat_muon.py`): there a 1000x gradient
spike and a change of the gradient's rank leave it unchanged. `torch.optim.Muon`'s update also follows the singular
values of what it orthogonalises: at one rate and one gradient norm, a rank-one gradient gave 0.248 times the update of
a dense one for an 8 by 32 matrix, 0.10 to 0.26 times over four shapes (CPU, PyTorch 2.15.0, Dec 14, 2026,
`experiments/optimizer_updates/test_torch_muon_rank.py`), and Microsoft Dion's Muon gave 0.35 times (measured by the
repository's owner on that date, Dion at commit 7692479; not run by this repository's tests). `update_spike` is about
the update applied, whatever moved it: under such a step a gradient spike may leave the update unchanged, and a change
of the gradient's rank may move it at a constant rate. Neither it nor `grad_spike` is read from the other or from the
learning rate.
"""

from __future__ import annotations

import math
import weakref
from typing import Any, Mapping, NamedTuple

import torch

PROVIDER_METHOD = "tensorquill_updates"

NOT_MEASURED, MEASURED, REFUSED_ON_DEVICE, STALE, SHARED = 0.0, 1.0, 2.0, 3.0, 4.0

SAID_FLAGS = (REFUSED_ON_DEVICE, STALE, SHARED)

REASONS_PER_OPTIMIZER = 3

EXPLICIT, PROVIDER, BUILTIN = "explicit", "provider", "builtin"

REASONS: dict[str, str] = {
    "raised": "its update reader raised {error}",
    "shape": "its update reader gave a value that is not a 0-d tensor (shape {shape}) for {name}",
    "device": "its update reader gave a value on {device}, not on the parameter's device {param_device}, for {name}",
    "dtype": "its update reader gave a {dtype} value, not a real floating-point one, for {name}",
    "requires_grad": "its update reader gave a value that requires grad for {name}: a reader gives detached values",
    "not_plain": "its update reader gave a {kind}, not a plain torch.Tensor, for {name}",
    "foreign": "its update reader gave a value for a tensor that is not a parameter of this optimizer",
    "omitted": "its update reader gave no value for {count} parameter(s) that have a gradient, the first {name}",
    "stale": "its update reader gave the tensor it gave on an earlier step, unwritten since, for {name}",
    "refused_value": "its update reader gave a value that is not a finite number of 0 or more for {name}",
    "closure": "its update reader needs exactly one closure evaluation before the update",
    "manual_pre_step": ("its update reader reads before the step, which only the optimizer hooks do (auto_step=True); "
                        "session.record_updates(optimizer) is called after it"),
    "shared": "{name} is stepped by two optimizers on one step, so neither one's update is the update applied",
    "ambiguous": ("{cls} is an instance of {types}, each given a reader in update_adapters and none a subclass of the "
                  "others: give a reader for {cls} itself"),
    "own_step": "{cls} changes the step of {base}, whose reader was given: give a reader for {cls} itself",
    "pending": ("its update reader's before() gave something other than a detached 0-d tensor, None or a reason for "
                "each parameter"),
    "not_mapping": "its update reader gave {kind}, not a mapping of parameters to values",
    "unreadable": "what its update reader gave could not be read ({error})",
}


class UpdateReader:
    """The base of an object reader. `after(optimizer, before)` is called after each step of the optimizer it was
    given for and returns the values (the module docstring). When `reads_before_step` is True, `before(optimizer)` is
    called before the step, and what it returns (None, or a mapping from parameter to a 0-d tensor, None or a reason)
    is handed to that step's `after`; a reader that needs the gradient and the parameter as they were before the step
    (plain SGD, Nesterov with coupled decay) works out its numbers there, as scalars, and keeps no tensor of its own.
    A plain callable `reader(optimizer)` is taken as `after` alone."""

    reads_before_step: bool = False

    def before(self, optimizer: Any) -> Any:
        return None

    def after(self, optimizer: Any, before: Any) -> Any:
        raise NotImplementedError


class Resolved(NamedTuple):
    """What `resolve` found for one optimizer: `source` is `EXPLICIT`, `PROVIDER` or `BUILTIN` with the reader (None
    for the built-in reading, which the session makes itself), or None with `why`, the reason it is not read."""

    source: str | None
    reader: Any
    why: str | None


class AdapterTable(NamedTuple):
    """`update_adapters` as `check_adapters` took it: readers by optimizer instance (held weakly, as the session holds
    optimizers) and by type, in the order given."""

    instances: "weakref.WeakKeyDictionary[Any, Any]"
    types: tuple[tuple[type, Any], ...]


EMPTY = AdapterTable(weakref.WeakKeyDictionary(), ())


def _callable_reader(reader: Any) -> str | None:
    if isinstance(reader, UpdateReader) or callable(getattr(reader, "after", None)):
        if getattr(reader, "reads_before_step", False) and not callable(getattr(reader, "before", None)):
            return "reads_before_step is true and it has no callable before()"
        return None
    if callable(reader):
        if getattr(reader, "reads_before_step", False):
            return "reads_before_step is true and it has no callable before()"
        return None
    return f"a {type(reader).__name__} is neither callable nor has a callable after()"


def check_adapters(update_adapters: Any, updates: bool) -> AdapterTable:
    """`init`'s `update_adapters=` checked before anything is opened. Returns the table; raises ValueError for a value
    that is not a mapping, a key that is neither a `torch.optim.Optimizer` instance nor a subclass of it (a class name
    is not taken), a reader that is not one (`_callable_reader`), and readers given with `updates=False`, which would
    be passed over without a word. A reader that holds its optimizer (a bound method of it) keeps that optimizer
    alive as long as the session is: the table holds each reader for the session's life."""
    if update_adapters is None:
        return AdapterTable(weakref.WeakKeyDictionary(), ())
    if not isinstance(update_adapters, Mapping):
        raise ValueError(f"update_adapters must be a mapping of optimizers or optimizer types to readers, "
                         f"not a {type(update_adapters).__name__}")
    if update_adapters and not updates:
        raise ValueError("update_adapters= reads update sizes, which updates=True turns on: pass updates=True")
    instances: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
    types: list[tuple[type, Any]] = []
    for key, reader in update_adapters.items():
        if isinstance(key, type) and issubclass(key, torch.optim.Optimizer):
            kind = f"the reader for {key.__name__}"
        elif isinstance(key, torch.optim.Optimizer):
            kind = f"the reader for this {type(key).__name__}"
        else:
            raise ValueError(f"update_adapters keys must be torch.optim.Optimizer instances or subclasses, "
                             f"not {key!r} (a {type(key).__name__})")
        wrong = _callable_reader(reader)
        if wrong is not None:
            raise ValueError(f"update_adapters: {kind} is not a reader: {wrong}")
        if isinstance(key, type):
            types.append((key, reader))
        else:
            instances[key] = reader
    return AdapterTable(instances, tuple(types))


def _changes_step(cls: type) -> bool:
    from .capture import _own_step

    return "_init_group" in vars(cls) or _own_step(cls)


def _step_changed_below(cls: type, base: type) -> type | None:
    """The first class from `cls` up to, and not including, `base` in `cls`'s MRO that changes the step, or None."""
    for klass in cls.__mro__:
        if klass is base:
            return None
        if _changes_step(klass):
            return klass
    return None


def resolve(optimizer: Any, table: AdapterTable = EMPTY) -> Resolved:
    """The reader for `optimizer`, by the precedence the module docstring gives. It reads classes, the table and, for
    an optimizer with no reader, the keys of its `state` (`capture._not_adam`); it calls no reader and takes no step; the optimizer's method is found in its class's namespace and bound, never
    looked up on the instance, so a property of that name is not run (and is not a reader). With an empty table and an optimizer without `tensorquill_updates`, the
    answer is the one `capture._not_adam` gives, word for word."""
    from .capture import _not_adam

    cls = type(optimizer)
    try:
        found = table.instances.get(optimizer)
    except TypeError:
        found = None
    if found is not None:
        return Resolved(EXPLICIT, found, None)
    matches = [(base, reader) for base, reader in table.types if isinstance(optimizer, base)]
    if matches:
        best = [(base, reader) for base, reader in matches if all(issubclass(base, other) for other, _ in matches)]
        if len(best) != 1:
            names = ", ".join(sorted(base.__name__ for base, _ in matches))
            return Resolved(None, None, REASONS["ambiguous"].format(cls=cls.__name__, types=names))
        base, reader = best[0]
        changed = _step_changed_below(cls, base)
        if changed is not None:
            return Resolved(None, None, REASONS["own_step"].format(cls=changed.__name__, base=base.__name__))
        return Resolved(EXPLICIT, reader, None)
    owner = next((klass for klass in cls.__mro__ if PROVIDER_METHOD in vars(klass)), None)
    method = vars(owner)[PROVIDER_METHOD] if owner is not None else None
    if callable(method) and hasattr(method, "__get__"):
        changed = _step_changed_below(cls, owner)
        if changed is not None:
            return Resolved(None, None, REASONS["own_step"].format(cls=changed.__name__, base=owner.__name__))
        return Resolved(PROVIDER, method.__get__(optimizer, cls), None)
    why = _not_adam(optimizer)
    if why is None:
        return Resolved(BUILTIN, None, None)
    return Resolved(None, None, why)


def value_refusal(value: Any, param: torch.Tensor) -> tuple[str, dict[str, Any]] | None:
    """Why a reader's value for `param` is refused on the host, as a key of `REASONS` and the words that fill it
    (`name` is left to the caller), or None. Reads only Python-side attributes: the type, `dim()`, `dtype`,
    `requires_grad` and `device`, never a value, so it adds no device sync. Whether the value is finite and 0 or more
    is decided on the device by the session."""
    if not isinstance(value, torch.Tensor):
        return "not_plain", {"kind": type(value).__name__}
    if type(value) is not torch.Tensor:
        return "not_plain", {"kind": type(value).__name__}
    if value.dim() != 0:
        return "shape", {"shape": tuple(value.shape)}
    if not value.dtype.is_floating_point:
        return "dtype", {"dtype": str(value.dtype).replace("torch.", "")}
    if value.requires_grad:
        return "requires_grad", {}
    if value.device != param.device:
        return "device", {"device": str(value.device), "param_device": str(param.device)}
    return None


def pending_refused(before: Any) -> bool:
    """Whether what a reader's `before()` gave is refused (`REASONS["pending"]`): anything but None or a mapping
    whose every value is None, a reason string, or a plain detached 0-d tensor, so that no full-size tensor is held
    from the step's pre-hook to its post-hook. Reads only Python-side attributes (the type, `dim()`,
    `requires_grad`), no value."""
    if before is None:
        return False
    if not isinstance(before, Mapping):
        return True
    return not all(value is None or isinstance(value, str)
                   or (type(value) is torch.Tensor and value.dim() == 0 and not value.requires_grad)
                   for value in before.values())


def keep_reason(kept: list[Any], entry: Any) -> bool:
    """Add `entry`, a reason as `(kind, text, step)`, to `kept`, the reasons written for one optimizer class in
    the order they were taken, unless one of its kind is there or `REASONS_PER_OPTIMIZER` kinds are; whether it was
    added."""
    if len(kept) >= REASONS_PER_OPTIMIZER or any(known[0] == entry[0] for known in kept):
        return False
    kept.append(entry)
    return True


def joined_reasons(kept: Any) -> str:
    """The text written under `update_not_read` for reasons `keep_reason` kept: the first as it is, each later one
    joined to it with the step it was first seen ("R1; and from step S: R2")."""
    return kept[0][1] + "".join(f"; and from step {entry[2]}: {entry[1]}" for entry in kept[1:])


def version_of(value: torch.Tensor) -> tuple[torch.Tensor, int | None]:
    """The tensor whose storage `value` is (its `_base` when it is a view) and that tensor's version counter, which an
    in-place write moves, compiled or not; None for an inference-mode tensor, which keeps no counter."""
    owner = value._base if value._base is not None else value
    try:
        return owner, owner._version
    except RuntimeError:
        return owner, None


def is_stale(value: torch.Tensor, last: tuple[Any, int | None] | None) -> bool:
    """Whether `value` is the tensor this session accepted last for its parameter (`last`: a weak reference to the
    owner `version_of` gave and its version then), unwritten since. A new tensor is never stale; an inference-mode
    tensor is stale when it is the same object."""
    if last is None:
        return False
    owner, version = version_of(value)
    if last[0]() is not owner:
        return False
    return version is None or version == last[1]


SGD_REASONS: dict[str, str] = {
    "sparse": "SGDReader does not read a sparse gradient ({name}): its update is not worked out here",
    "fused": ("SGDReader does not read SGD with fused=True: its step unscales the gradient inside the kernel, so the "
              "gradient read after it is not the one applied"),
    "not_sgd": "SGDReader reads torch.optim.SGD's groups; this group has no {key}",
}


class SGDReader(UpdateReader):
    """The update size of `torch.optim.SGD` (PyTorch 2.6 to 2.15), worked out from the group's own settings for each
    parameter, in float32 or wider, as `lr * ||d|| / sqrt(n)` with SGD's direction `d`:

    - `g = ±grad + weight_decay * p` (`-grad` under `maximize`, `p` before the step);
    - without momentum, `d = g`;
    - with momentum, `buf = g` on the parameter's first step (no dampening), else `momentum * buf + (1 - dampening) * g`,
      and `d = buf`, or `g + momentum * buf` with `nesterov`.

    Read after the step where the values after it give `d` exactly: no decay and no momentum (`d = ±grad`, the gradient
    is not changed by the step) and momentum without Nesterov (`d` is the buffer after the step, decay and dampening
    included). Decay without momentum needs `p` before the step, and Nesterov needs the gradient before it (the
    foreach step adds `momentum * buf` into `p.grad` in place when there is no decay and no `maximize`, seen on
    PyTorch 2.15, Dec 14, 2026): their norm is worked out in `before()`, on the device, as one 0-d tensor per parameter,
    with `d = (1 + momentum * (1 - dampening)) * g + momentum**2 * buf` from the buffer before the step, and
    `(1 + momentum) * g` on a parameter's first step. A step with a closure is read when the closure returns,
    before SGD applies the gradient.

    Not read, said by name: a sparse gradient, and `fused=True` (the fused step unscales a GradScaler's gradient inside
    its kernel). Register it for SGD explicitly: `update_adapters={torch.optim.SGD: SGDReader()}`. Each combination
    of momentum (and its first step), dampening, `maximize`, `nesterov` and coupled `weight_decay` is checked against
    the parameter's actual float32 change in `tests/test_sgd_update_reader.py` (CPU, Dec 14, 2026)."""

    reads_before_step = True

    @staticmethod
    def _refusal(group: Mapping[str, Any]) -> str | None:
        for key in ("lr", "momentum", "dampening", "weight_decay", "nesterov", "maximize"):
            if key not in group:
                return SGD_REASONS["not_sgd"].format(key=key)
        if group.get("fused"):
            return SGD_REASONS["fused"]
        return None

    @staticmethod
    def _real(tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.detach()
        tensor = torch.view_as_real(tensor) if tensor.is_complex() else tensor
        return tensor.to(torch.promote_types(tensor.dtype, torch.float32))

    @classmethod
    def _signed(cls, group: Mapping[str, Any], p: torch.Tensor) -> torch.Tensor:
        grad = cls._real(p.grad)
        return grad.neg() if group["maximize"] else grad

    @staticmethod
    def _size(direction: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        n = p.numel() * (2 if p.is_complex() else 1)
        return torch.linalg.vector_norm(direction) / math.sqrt(n)

    @torch.no_grad()
    def before(self, optimizer: Any) -> dict[torch.Tensor, torch.Tensor]:
        out: dict[torch.Tensor, torch.Tensor] = {}
        for group in optimizer.param_groups:
            if self._refusal(group) is not None:
                continue
            momentum, decay = group["momentum"], group["weight_decay"]
            if (momentum == 0 and decay == 0) or (momentum != 0 and not group["nesterov"]):
                continue
            for p in group["params"]:
                if p.grad is None or p.grad.is_sparse:
                    continue
                g = self._signed(group, p).add(self._real(p), alpha=decay)
                if momentum != 0:
                    buf = optimizer.state.get(p, {}).get("momentum_buffer")
                    if buf is None:
                        g = g.mul(1 + momentum)
                    else:
                        g = g.mul(1 + momentum * (1 - group["dampening"])).add(self._real(buf), alpha=momentum**2)
                out[p] = self._size(g, p)
        return out

    @torch.no_grad()
    def after(self, optimizer: Any, before: Mapping[torch.Tensor, torch.Tensor] | None) -> dict[torch.Tensor, Any]:
        out: dict[torch.Tensor, Any] = {}
        before = before or {}
        for group in optimizer.param_groups:
            why = self._refusal(group)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if why is not None:
                    out[p] = why
                    continue
                if p.grad.is_sparse:
                    out[p] = SGD_REASONS["sparse"].format(name=tuple(p.shape))
                    continue
                lr, momentum = group["lr"], group["momentum"]
                if p in before:
                    size = before[p]
                elif momentum == 0:
                    size = self._size(self._signed(group, p), p)
                else:
                    size = self._size(self._real(optimizer.state[p]["momentum_buffer"]), p)
                out[p] = (size * lr).float().detach()
        return out
