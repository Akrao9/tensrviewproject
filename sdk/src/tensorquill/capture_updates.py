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
whatever the rest of the block holds), except on a record whose step the GradScaler skipped for that optimizer, or
whose step the optimizer's own flag given to `session.step(skipped=)` says it skipped, where nothing was applied and
nothing is said. Each optimizer class says each kind of reason once, at most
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

from itertools import compress
import math
import weakref
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import torch

from .capture_stats import _LOW_PRECISION, _copy_rows, _short
from .distributed import unwrap_local

PROVIDER_METHOD = "tensorquill_updates"

NOT_MEASURED, MEASURED, REFUSED_ON_DEVICE, STALE, SHARED = 0.0, 1.0, 2.0, 3.0, 4.0

SAID_FLAGS = (REFUSED_ON_DEVICE, STALE, SHARED)

REASONS_PER_OPTIMIZER = 3

EXPLICIT, PROVIDER, BUILTIN = "explicit", "provider", "builtin"

UPDATES_HOOKS_OFF = "auto_step=False"
UPDATES_NO_OPTIMIZER = "no optimizer"
_NO_OPTIMIZER_WHY = (
    "no optimizer that has stepped holds this model's parameters (DeepSpeed ZeRO, Megatron-LM and "
    "FSDP1 step flattened or copied parameters), so there is no Adam state to read for them"
)
_BY_READER = "\x00update reader"
_UPDATE_ROWS = "update_rows_by_optimizer"
_UPDATE_SKIPPED = "update_skipped_optimizer_"
_READER_ROWS = "reader_rows_by_optimizer"
_READER_SKIPPED = "reader_skipped_optimizer_"
_READER_OPTIMIZERS = "reader_optimizers"
SKIP_APPLIED, SKIP_SKIPPED, SKIP_NOT_FINITE, SKIP_NEITHER = 0.0, 1.0, 2.0, 3.0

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

    def skipped(self, optimizer: Any) -> Any:
        """The optimizer's own flag for the update `after` just read, a 0-d tensor (1 skipped, 0 applied) left on its
        device, or None: an optimizer that decides on the device whether to apply its update (OLMo-core's
        SkipStepAdamW). Given, the session takes it as the step's `skipped=` when the step call gives none, so the
        record says the optimizer skipped the update also when the optimizer hooks end the steps. Never read on the
        host."""
        return None


class Resolved(NamedTuple):
    """What `resolve` found for one optimizer: `source` is `EXPLICIT`, `PROVIDER` or `BUILTIN` with the reader (None
    for the built-in reading, which the session makes itself), or None with `why`, the reason it is not read."""

    source: str | None
    reader: Any
    why: str | None


class _ReaderFlag(NamedTuple):
    """The skip flag an update reader handed over for one optimizer's update, as a step call's `skipped=` tensor is
    kept, with the rows of the parameters that optimizer holds."""

    rows: tuple[int, ...]
    flag: torch.Tensor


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


def _profile_wrapper_code() -> Any:
    """The code of the wrapper `Optimizer.profile_hook_step` makes, or None where PyTorch has none."""
    try:
        return torch.optim.Optimizer.profile_hook_step(lambda *args, **kwargs: None).__code__
    except Exception:  # noqa: BLE001  another PyTorch: no step is taken for its wrapper
        return None


_PROFILE_WRAPPER_CODE = _profile_wrapper_code()


def _bare_step(step: Any) -> Any:
    """`step` without PyTorch's profiling wrappers around it: `Optimizer._patch_step_function` wraps a
    class's step with `profile_hook_step` (`functools.wraps`, so `__wrapped__`) and marks the wrapper
    `hooked = True`, the same in PyTorch 2.6 and 2.15 (read in `torch/optim/optimizer.py` of both). A
    wrapper is known by its code, which `functools.wraps` does not copy: a step of the caller's made with
    `functools.wraps(AdamW.step)` carries `hooked` and `__wrapped__` too, and is a step of its own."""
    while (_PROFILE_WRAPPER_CODE is not None and getattr(step, "__code__", None) is _PROFILE_WRAPPER_CODE
           and getattr(step, "hooked", False) is True and hasattr(step, "__wrapped__")):
        step = step.__wrapped__
    return step


def _own_step(cls: type) -> bool:
    """Whether `cls` defines a step of its own. PyTorch puts its profiling wrapper in a subclass's
    `__dict__` around the step it inherits when the class it inherits from was not built first (its
    first instance patches the instance's own class), so such a wrapper is not a step of its own."""
    step = vars(cls).get("step")
    if step is None:
        return False
    inherited = next((vars(base)["step"] for base in cls.__mro__[1:] if "step" in vars(base)), None)
    return inherited is None or _bare_step(step) is not _bare_step(inherited)


def _keeps_moments(optimizer: Any) -> bool:
    """Whether `optimizer` keeps `exp_avg` and `exp_avg_sq`: PyTorch's SparseAdam, NAdam and RAdam always, by class;
    any other when some entry of its state holds both (an optimizer that runs AdamW on some of its groups), read from
    the state's keys on the host, no value read. Before such an optimizer's first step its state is empty and this
    is False."""
    if isinstance(optimizer, (torch.optim.SparseAdam, torch.optim.NAdam, torch.optim.RAdam)):
        return True
    try:
        return any(isinstance(entry, Mapping) and "exp_avg" in entry and "exp_avg_sq" in entry
                   for entry in optimizer.state.values())
    except Exception:  # noqa: BLE001
        return False


def _not_adam(optimizer: Any) -> str | None:
    """Why `optimizer`'s update size cannot be read from its state, or None for Adam and AdamW.

    Only `torch.optim.Adam` and `torch.optim.AdamW` are read, and a subclass of either that
    leaves the step alone: the update is worked out from the two moments by Adam's formula,
    so an optimizer that keeps other state, or steps another way, would be misread. A class named Adam or AdamW
    that is not PyTorch's is named with its module, and one whose state holds both moments is not told that it lacks
    them (Dec 14, 2026: bitsandbytes' AdamW read "AdamW is not Adam or AdamW", and SparseAdam, NAdam, RAdam and
    nanochat's MuonAdamW were told they keep no exp_avg and exp_avg_sq).
    """
    name = type(optimizer).__name__
    own = (torch.optim.Adam, torch.optim.AdamW)
    for cls in type(optimizer).__mro__:
        if cls in own:
            return None
        if "_init_group" in vars(cls) or _own_step(cls):
            break
    if isinstance(optimizer, own):
        return f"{name} changes Adam's step, so its update is not known to be Adam's"
    if name in ("Adam", "AdamW"):
        shown = f"{type(optimizer).__module__}.{type(optimizer).__qualname__} is not torch.optim.Adam or torch.optim.AdamW"
    else:
        shown = f"{name} is not Adam or AdamW"
    if _keeps_moments(optimizer):
        return (f"{shown}: it keeps exp_avg and exp_avg_sq, but its update is not known to be worked out from them by "
                "Adam's formula")
    return (
        f"{shown}: the update size is worked out from the two moments Adam keeps "
        "(exp_avg and exp_avg_sq), which this optimizer does not have"
    )


def _changes_step(cls: type) -> bool:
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
    an optimizer with no reader, the keys of its `state` (`_not_adam`); it calls no reader and takes no step; the optimizer's method is found in its class's namespace and bound, never
    looked up on the instance, so a property of that name is not run (and is not a reader). With an empty table and an optimizer without `tensorquill_updates`, the
    answer is the one `_not_adam` gives, word for word."""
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


SKIP_STEP_REASONS: dict[str, str] = {
    "optimizer": ("SkipStepAdamWReader reads an optimizer with a 0-d step_skipped tensor and a stepfix bool, as "
                  "OLMo-core's SkipStepAdamW has; this one has {what}"),
    "group": "SkipStepAdamWReader reads SkipStepAdamW's groups; this group has no {key}",
    "state": ("SkipStepAdamWReader reads SkipStepAdamW's state (exp_avg, exp_avg_sq and a 0-d step tensor); a "
              "parameter's state here holds {keys}"),
}


class SkipStepAdamWReader(UpdateReader):
    """The update size of OLMo-core's SkipStepAdamW (read against OLMo-core 2.6.0, its for-loop and its foreach step),
    and of any optimizer that steps as it does: AdamW whose decay, both moments, update and, with `stepfix`, step
    count are multiplied by a factor of 0 or 1 that it decides on the device, keeping `step_skipped = 1 - factor`.

    Read after the step, from the optimizer's own state, by Adam's formula: `lr / (1 - beta1**t) * ||m / (sqrt(v) /
    sqrt(1 - beta2**t) + eps)|| / sqrt(n)`, in float32 or wider, with `t` the optimizer's own step count as its
    step used it: `state["step"]` after the step with `stepfix` (it does not move on a skipped step, so after a skip
    it is behind the session's numbering), `state["step"] + 1` without it (the count never moves). The bias
    corrections are worked out in the step count's own dtype (float32), as SkipStepAdamW works them out: in float64
    the size of its first update at beta2 = 0.999 differs from the update applied by a relative 6.7e-6. The decoupled
    decay is left out, as AdamW's is. Under FSDP2 the moments are the rank's shard and, as with the built-in Adam
    reading, the size is the shard's, not the whole parameter's this module's measurement asks for.

    A skipped update is never given a size: the value is divided by `step_skipped == 0` on the device, so a skipped
    step, or a factor that is neither 0 nor 1, gives a value that is not finite. The reader hands the optimizer's
    `step_skipped` to the step as well (`skipped`), which takes it when the step call gives no `skipped=` (with the
    optimizer hooks ending the steps, or a `step()` without it), as when the OLMo-core callback gives it: the record
    then says the update was skipped by the optimizer, its sizes are left out and nothing is said. An optimizer without a 0-d `step_skipped` tensor or a `stepfix` bool, a group without
    `lr`, `betas` or `eps`, and a state without `exp_avg`, `exp_avg_sq` and a 0-d `step` tensor are not read,
    with the reason; nothing is read on the host. The work is the built-in Adam reading's, all on the device: one
    float32 temporary the size of each parameter's moments (two for moments kept in a lower precision), elementwise
    operations and one norm a parameter.

    Register it for that class: `init(..., updates=True, update_adapters={SkipStepAdamW: SkipStepAdamWReader()})`; the
    OLMo-core callback does so when given `updates=True`. Another optimizer on OLMo-core's skip-step base (SkipStepLion)
    is not read by it and is named as not read. Checked against the weights' change in
    `tests/test_skip_step_update_reader.py` on an optimizer written there to step as SkipStepAdamW 2.6.0 does, and in
    `tests/test_olmo_core_callback.py` on SkipStepAdamW itself (CPU, PyTorch 2.11.0, OLMo-core 2.6.0, Dec 16,
    2026); not on a GPU."""

    @torch.no_grad()
    def after(self, optimizer: Any, before: Any) -> dict[torch.Tensor, Any]:
        out: dict[torch.Tensor, Any] = {}
        flag, stepfix = getattr(optimizer, "step_skipped", None), getattr(optimizer, "stepfix", None)
        why = None
        if not isinstance(flag, torch.Tensor) or flag.dim() != 0:
            why = SKIP_STEP_REASONS["optimizer"].format(what="no 0-d step_skipped tensor")
        elif not isinstance(stepfix, bool):
            why = SKIP_STEP_REASONS["optimizer"].format(what="no stepfix bool")
        for group in optimizer.param_groups:
            group_why = why or next(
                (SKIP_STEP_REASONS["group"].format(key=key) for key in ("lr", "betas", "eps") if key not in group), None)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if group_why is not None:
                    out[p] = group_why
                    continue
                state = optimizer.state.get(p)
                if not state:
                    out[p] = None
                    continue
                first, second, steps = state.get("exp_avg"), state.get("exp_avg_sq"), state.get("step")
                if not (isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
                        and isinstance(steps, torch.Tensor) and steps.dim() == 0):
                    out[p] = SKIP_STEP_REASONS["state"].format(keys=", ".join(sorted(map(str, state))))
                    continue
                first, second = (unwrap_local(x) if type(x) is not torch.Tensor else x for x in (first, second))
                dtype = torch.promote_types(first.dtype, torch.float32)
                first, second = first.to(dtype), second.to(dtype)
                beta1, beta2 = group["betas"]
                t = steps.detach() if stepfix else steps.detach() + 1
                update = torch.sqrt(second)
                update.div_(torch.sqrt(1 - beta2**t).to(dtype)).add_(group["eps"])
                torch.div(first, update, out=update)
                size = torch.linalg.vector_norm(update) * (group["lr"] / (1 - beta1**t)).to(dtype)
                out[p] = (size / math.sqrt(update.numel()) / (flag.detach() == 0)).float()
        return out

    def skipped(self, optimizer: Any) -> Any:
        flag = getattr(optimizer, "step_skipped", None)
        return flag if isinstance(flag, torch.Tensor) and flag.dim() == 0 else None


_BY_OPTIMIZER = ("optimizer",)


class UpdateTracker:
    """Training-thread staging and writer-thread decoding for per-parameter `update_rms` and `update_not_read`.

    The training thread resolves readers, runs `before()`/`after()` hooks, computes Adam/AdamW updates on the
    device without syncing, stages `MEASURED`/`REFUSED_ON_DEVICE`/`STALE`/`SHARED` flags into the update buffer,
    and appends reasons lock-free. The writer thread decodes those flags, filters out GradScaler-skipped rows,
    merges step-ordered reasons, and writes `update_rms` and `update_not_read` onto each step record.
    """

    def __init__(
        self,
        table: AdapterTable,
        params: list[torch.Tensor],
        param_index: dict[int, int],
        param_names: list[str],
        *,
        index_fn: Callable[[tuple[int, ...]], torch.Tensor],
        rows_by_put: bool,
        warn_fn: Callable[..., None],
        from_signal_fn: Callable[[BaseException], bool],
    ) -> None:
        self._table = table
        self._params = params
        self._param_index = param_index
        self._param_names = param_names
        self._index = index_fn
        self._rows_by_put = rows_by_put
        self._warn = warn_fn
        self._from_signal_handler = from_signal_fn
        self._why: dict[str, str] = {}
        self._why_written: set[str] = set()
        self._why_late: dict[str, str] = {}
        self._readable: weakref.WeakKeyDictionary[Any, str | None] = weakref.WeakKeyDictionary()
        self._rows_by: dict[int, set[int]] = {}
        self._last_rows: dict[int, set[int]] = {}
        self._readers: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
        self._readers_off: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()
        self.reader_skipped: Any = None
        self._reasons: dict[str, list[tuple[str, str, int | None, int | None]]] = {}
        self._reasons_placed: dict[str, tuple[set[int], list[tuple[str, str, int | None, int | None]]]] = {}
        self._pending: dict[int, tuple[Any, Any]] = {}
        self._last: dict[int, tuple[Any, int | None]] = {}
        self._owner: dict[int, str] = {}
        self._owners_now: dict[int, tuple[int | None, bool, int]] = {}
        self._reading_step = 0
        self._readers_possible = bool(table.types) or len(table.instances) > 0
        self.pre_readers = any(
            getattr(reader, "reads_before_step", False)
            for reader in [*table.instances.values(), *(reader for _, reader in table.types)]
        )

    def set_params(self, params: list[torch.Tensor], param_index: dict[int, int], param_names: list[str]) -> None:
        self._params = params
        self._param_index = param_index
        self._param_names = param_names

    @property
    def rows_by(self) -> dict[int, set[int]]:
        return self._rows_by

    @property
    def why(self) -> dict[str, str]:
        return self._why

    def invalidate_before(self, optimizer: Any) -> None:
        self._pending.pop(id(optimizer), None)

    def clear_owners(self) -> None:
        self._owners_now.clear()

    def on_commit(self, *, auto_step: bool, commit_on_update: bool, ends_step: Any) -> None:
        if auto_step and not commit_on_update and ends_step is None:
            self._last_rows = self._rows_by
        else:
            self._owners_now.clear()
        self._rows_by = {}

    def on_take_back(self) -> None:
        self._rows_by = {}
        self._last_rows = {}
        self._pending.clear()
        self._owners_now.clear()

    def on_close_cleanup(self) -> None:
        self._pending.clear()
        self._last.clear()
        self._owners_now.clear()

    def holds_any(self, optimizer: Any) -> bool:
        """Whether `optimizer`'s groups hold any parameter of this model (read on the host, never raises)."""
        try:
            return any(id(p) in self._param_index for group in optimizer.param_groups for p in group["params"])
        except Exception:  # noqa: BLE001  an optimizer of any shape
            return False

    def note_no_optimizer(self, name: str, why: str, *, late: bool = False) -> None:
        target = self._why_late if late else self._why
        target.setdefault(name, why)

    def _resolve_reader(self, optimizer: Any) -> str | None:
        found = resolve(optimizer, self._table)
        if found.source in (EXPLICIT, PROVIDER):
            if found.source == PROVIDER:
                found = Resolved(PROVIDER, None, None)
            try:
                self._readers[optimizer] = found
            except TypeError:
                return f"{type(optimizer).__name__} cannot be held by a weak reference, so its update reader is not used"
            self._readers_possible = True
            return _BY_READER
        return found.why

    def _say_update(self, name: str, reason: str, kind: str | None = None) -> None:
        self._join_update_reason(name, reason if kind is None else kind, reason, self._reading_step)

    def _join_update_reason(self, name: str, kind: str, reason: str, step: int | None) -> None:
        """Keep a reason of `kind` found at `step` for optimizer class `name`, lock-free for signal safety."""
        said = self._reasons.get(name)
        if said is None:
            earlier = self._why.get(name)
            said = self._reasons.setdefault(name, [] if earlier is None else [(earlier, earlier, None, None)])
        kinds = {entry[0] for entry in tuple(said)}
        if kind in kinds or len(kinds) >= REASONS_PER_OPTIMIZER:
            return
        said.append((kind, reason, step, step))

    def place_late_reasons(self, last: int, has_pending_steps: bool) -> None:
        for name, said in list(self._reasons.items()):
            for entry in tuple(said):
                if entry[3] is not None and entry[3] > last:
                    if has_pending_steps:
                        said.append((entry[0], entry[1], entry[2], last))
                    else:
                        self._warn(f"TensorQuill has no pending record for update_not_read at step {entry[2]} "
                                   f"({name}): {entry[1]}", stacklevel=3)

    def _place_reasons(self, record: dict[str, Any], step: int, found: Mapping[str, list[tuple[str, str]]]) -> None:
        lists, placed = self._reasons, self._reasons_placed
        for name in found:
            if name not in lists:
                earlier = self._why.get(name)
                lists.setdefault(name, [] if earlier is None else [(earlier, earlier, None, None)])
        for name in list(lists):
            entries = tuple(lists[name])
            taken, kept = placed.get(name, (set(), []))
            grew = False
            for index, entry in enumerate(entries):
                if index not in taken and (entry[3] is None or entry[3] <= step):
                    taken.add(index)
                    grew = keep_reason(kept, entry) and entry[3] is not None or grew
            for kind, text in found.get(name, ()):
                grew = keep_reason(kept, (kind, text, step, step)) or grew
            placed[name] = (taken, kept)
            if grew:
                record["update_not_read"] = {**record.get("update_not_read", {}), name: joined_reasons(kept)}

    def unwritten_why(self, notes: Mapping[str, str] | None = None) -> dict[str, str]:
        source = self._why if notes is None else notes
        written, reasons = self._why_written, self._reasons
        found = {name: why for name, why in source.items() if name not in written and name not in reasons}
        written.update(found)
        return found

    def new_why(self, snapshot: Mapping[str, str]) -> dict[str, str]:
        combined = dict(snapshot)
        for name, why in self._why_late.items():
            combined.setdefault(name, why)
        return self.unwritten_why(combined)

    def before_step(self, optimizer: Any, step: int) -> None:
        name = type(optimizer).__name__
        self._reading_step = step
        try:
            self._pending.pop(id(optimizer), None)
            try:
                known = optimizer in self._readable
            except TypeError:
                return
            why = self._readable[optimizer] if known else self._resolve_reader(optimizer)
            if not known and why is _BY_READER:
                self._readable[optimizer] = why
            if why is not _BY_READER or optimizer in self._readers_off:
                return
            found = self._readers.get(optimizer)
            reader = found.reader if found is not None and found.source == EXPLICIT else None
            if not getattr(reader, "reads_before_step", False):
                return
            before = reader.before(optimizer)
            if pending_refused(before):
                self._say_update(name, REASONS["pending"], "pending")
                return
            self._pending[id(optimizer)] = (weakref.ref(optimizer), before)
        except Exception as error:  # noqa: BLE001
            if self._from_signal_handler(error):
                raise
            try:
                self._readers_off[optimizer] = True
            except TypeError:
                pass
            self._say_update(name, REASONS["raised"].format(error=_short(error)), "raised")

    @torch.no_grad()
    def read_step(
        self,
        optimizer: Any,
        buf: torch.Tensor,
        next_step: int,
        *,
        closure: bool = False,
        manual: bool = False,
        late: bool = False,
    ) -> bool:
        try:
            known = optimizer in self._readable
        except TypeError:
            known = False
        had_readers = self._readers_possible
        why = self._readable[optimizer] if known else self._resolve_reader(optimizer)
        name = type(optimizer).__name__
        if not known:
            try:
                self._readable[optimizer] = why
            except TypeError:
                pass
        if why is _BY_READER:
            self._reading_step = next_step - 1 if late else next_step
            if not had_readers:
                for owner, rows in self._rows_by.items():
                    for index in rows:
                        self._owners_now[index] = (owner, False, self._reading_step)
            return self._read_by_reader(optimizer, buf, closure=closure, manual=manual)
        if why is not None:
            if name in self._reasons:
                self._reading_step = next_step - 1 if late else next_step
                self._say_update(name, why, why)
            else:
                self._why.setdefault(name, why)
            return False
        try:
            found: list[tuple[int, torch.Tensor]] = []
            corrections: dict[tuple[float, float, float], tuple[float, float]] = {}
            for group in optimizer.param_groups:
                lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
                second = "max_exp_avg_sq" if group.get("amsgrad") else "exp_avg_sq"
                for param in group["params"]:
                    index = self._param_index.get(id(param))
                    state = optimizer.state.get(param) if index is not None else None
                    if not state or param.grad is None:
                        continue
                    first, moment = state["exp_avg"], state[second]
                    if type(first) is not torch.Tensor:
                        first = unwrap_local(first)
                    if type(moment) is not torch.Tensor:
                        moment = unwrap_local(moment)
                    if first.numel() == 0:
                        continue
                    if first.is_complex():
                        first = torch.view_as_real(first.resolve_conj())
                        moment = torch.view_as_real(moment.resolve_conj())
                    if first.dtype in _LOW_PRECISION:
                        first, moment = first.float(), moment.float()
                    steps = state["step"]
                    if isinstance(steps, torch.Tensor) and type(steps) is not torch.Tensor:
                        steps = unwrap_local(steps)
                    update = torch.sqrt(moment)
                    on_device = any(isinstance(v, torch.Tensor) and v.device.type != "cpu" for v in (steps, beta1, beta2))
                    if not on_device:
                        count = max(float(steps), 1.0)
                        key = (count, float(beta1), float(beta2))
                        if key not in corrections:
                            corrections[key] = (math.sqrt(1 - key[2] ** count), 1 / (1 - key[1] ** count))
                        root, first_correction = corrections[key]
                        update.add_(eps * root)
                        torch.div(first, update, out=update)
                        rms = torch.linalg.vector_norm(update) * (lr * (root * first_correction / math.sqrt(update.numel())))
                    else:
                        if not isinstance(steps, torch.Tensor):
                            steps = torch.tensor(float(steps))
                        steps = steps.clamp(min=1)
                        if steps.device.type != "mps":
                            steps = steps.double()
                        update.div_(((1 - beta2**steps) ** 0.5).to(update.dtype)).add_(eps)
                        torch.div(first, update, out=update)
                        norm = torch.linalg.vector_norm(update)
                        step_size = torch.as_tensor(lr / (1 - beta1**steps)).to(norm.dtype)
                        rms = norm * step_size / math.sqrt(update.numel())
                    found.append((index, rms.reshape(())))
            if not found:
                return False
            by_device: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
            for index, rms in found:
                by_device.setdefault(rms.device, []).append((index, rms))
            for items in by_device.values():
                stacked = torch.stack([rms for _, rms in items]).to(buf).abs_()
                _copy_rows(buf, self._index(tuple(index for index, _ in items)),
                           torch.stack((stacked, torch.ones_like(stacked)), dim=1), self._rows_by_put)
            self._rows_by.setdefault(id(optimizer), set()).update(index for index, _ in found)
            if self._readers_possible:
                self._reading_step = next_step - 1 if late else next_step
                self._claim_rows(optimizer, [index for index, _ in found], False, buf)
            return True
        except Exception as error:  # noqa: BLE001
            self._why.setdefault(name, f"reading its state failed ({_short(error)})")
            try:
                self._readable[optimizer] = self._why[name]
            except TypeError:
                pass
            return False

    @torch.no_grad()
    def read_late(
        self,
        optimizer: Any,
        buf: torch.Tensor,
        ring_row: torch.Tensor,
        next_step: int,
        *,
        seen_before: bool,
        closure: bool = False,
    ) -> bool:
        pending = self._rows_by
        self._rows_by = self._last_rows
        try:
            recorded = self.read_step(optimizer, buf, next_step, closure=closure, late=True)
        finally:
            self._rows_by = pending
        if not recorded:
            return False
        if not seen_before:
            ring_row.zero_()
        ring_row.copy_(torch.where(buf[:, 1:] > 0, buf, ring_row))
        buf.zero_()
        return True

    def _read_by_reader(self, optimizer: Any, buf: torch.Tensor, *, closure: bool = False, manual: bool = False) -> bool:
        name = type(optimizer).__name__
        try:
            if optimizer in self._readers_off:
                return False
            found = self._readers[optimizer]
        except (TypeError, KeyError):
            return False
        reader = found.reader
        try:
            if found.source == PROVIDER:
                values = getattr(optimizer, PROVIDER_METHOD)()
            elif getattr(reader, "reads_before_step", False):
                if manual:
                    self._say_update(name, REASONS["manual_pre_step"], "manual_pre_step")
                    return False
                pending = self._pending.pop(id(optimizer), None)
                if pending is None or pending[0]() is not optimizer:
                    if closure:
                        self._say_update(name, REASONS["closure"], "closure")
                    return False
                values = reader.after(optimizer, pending[1])
            elif callable(getattr(reader, "after", None)):
                values = reader.after(optimizer, None)
            else:
                values = reader(optimizer)
            if callable(getattr(reader, "skipped", None)):
                flag = reader.skipped(optimizer)
                self.reader_skipped = ((flag, self._rows_of(optimizer))
                                       if isinstance(flag, torch.Tensor) and flag.dim() == 0 else None)
        except Exception as error:  # noqa: BLE001
            if self._from_signal_handler(error):
                raise
            self._readers_off[optimizer] = True
            self._say_update(name, REASONS["raised"].format(error=_short(error)), "raised")
            return False
        if not isinstance(values, (Mapping, Iterable)) or isinstance(values, (str, bytes)):
            self._readers_off[optimizer] = True
            kind = "None" if values is None else f"a {type(values).__name__}"
            self._say_update(name, REASONS["not_mapping"].format(kind=kind), "not_mapping")
            return False
        try:
            items = list(values.items()) if isinstance(values, Mapping) else [tuple(pair) for pair in values]
            return self._stage_from_reader(optimizer, name, items, buf)
        except Exception as error:  # noqa: BLE001
            if self._from_signal_handler(error):
                raise
            self._readers_off[optimizer] = True
            self._say_update(name, REASONS["unreadable"].format(error=_short(error)), "unreadable")
            return False

    def _rows_of(self, optimizer: Any) -> tuple[int, ...]:
        """The rows of this model's parameters `optimizer` holds, whose sizes its skip flag covers."""
        return tuple(sorted({index for group in optimizer.param_groups for p in group["params"]
                             if (index := self._param_index.get(id(p))) is not None and self._params[index] is p}))

    def _stage_from_reader(self, optimizer: Any, name: str, items: list[Any], buf: torch.Tensor) -> bool:
        group_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        given: set[int] = set()
        stale: list[int] = []
        by_device: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
        for pair in items:
            key, value = pair
            if not isinstance(key, torch.Tensor) or id(key) not in group_ids:
                self._say_update(name, REASONS["foreign"], "foreign")
                continue
            index = self._param_index.get(id(key))
            if index is None or self._params[index] is not key or index in given:
                continue
            given.add(index)
            if value is None:
                continue
            if isinstance(value, str):
                self._say_update(name, value if len(value) <= 200 else value[:199] + "…")
                continue
            refused = value_refusal(value, key)
            if refused is not None:
                words = REASONS[refused[0]].format(name=self._param_names[index], **refused[1])
                self._say_update(name, words, refused[0])
                continue
            if is_stale(value, self._last.get(index)):
                stale.append(index)
                continue
            owner, version = version_of(value)
            self._last[index] = (weakref.ref(owner), version)
            by_device.setdefault(value.device, []).append((index, value))
        missing = [index for group in optimizer.param_groups for p in group["params"]
                   if p.grad is not None and (index := self._param_index.get(id(p))) is not None
                   and self._params[index] is p and index not in given]
        if missing:
            self._say_update(name, REASONS["omitted"].format(count=len(missing), name=self._param_names[missing[0]]),
                             "omitted")
        for staged in by_device.values():
            values = torch.stack([value for _, value in staged]).to(buf)
            ok = torch.isfinite(values) & (values >= 0)
            flags = torch.where(ok, torch.ones_like(values), torch.full_like(values, REFUSED_ON_DEVICE))
            rows = torch.stack((torch.where(ok, values, torch.zeros_like(values)), flags), dim=1)
            _copy_rows(buf, self._index(tuple(index for index, _ in staged)), rows, self._rows_by_put)
        if stale:
            rows = buf.new_zeros(len(stale), 2)
            rows[:, 1] = STALE
            _copy_rows(buf, self._index(tuple(stale)), rows, self._rows_by_put)
        read = [index for staged in by_device.values() for index, _ in staged] + stale
        if not read:
            return False
        for index in read:
            self._owner[index] = name
        self._rows_by.setdefault(id(optimizer), set()).update(read)
        self._claim_rows(optimizer, read, True, buf)
        return True

    def _claim_rows(self, optimizer: Any, indices: list[int], by_reader: bool, buf: torch.Tensor) -> None:
        mine, owners, clash, step = id(optimizer), self._owners_now, [], self._reading_step
        for index in indices:
            held = owners.get(index)
            if held is not None and held[2] == step and held[0] != mine and (by_reader or held[1]):
                clash.append(index)
                owners[index] = (None, True, step)
            else:
                owners[index] = (mine, by_reader, step)
        if clash:
            for index in clash:
                self._owner[index] = type(optimizer).__name__
            rows = buf.new_zeros(len(clash), 2)
            rows[:, 1] = SHARED
            _copy_rows(buf, self._index(tuple(clash)), rows, self._rows_by_put)

    def _say_flagged(
        self,
        record: dict[str, Any],
        flagged: list[tuple[int, float]],
        gone: set[str],
        names: Sequence[str],
        step: int,
    ) -> None:
        kinds = {STALE: "stale", SHARED: "shared"}
        found: dict[str, list[tuple[str, str]]] = {}
        for index, flag in flagged:
            if names[index] in gone:
                continue
            kind = kinds.get(flag, "refused_value")
            owner = self._owner.get(index, "")
            found.setdefault(owner, []).append((kind, REASONS[kind].format(name=names[index])))
        self._place_reasons(record, step, found)

    def finish_block(
        self,
        records: list[dict[str, Any]],
        *,
        updates: torch.Tensor | None,
        update_seen: Sequence[bool] | None,
        amps: Sequence[Mapping[str, Any]] | None,
        names: Sequence[str],
        steps: Sequence[int],
        update_why: Mapping[str, str] | None,
    ) -> None:
        """Finish each step record's `update_rms` and `update_not_read` fields on the writer thread."""
        if not records:
            return
        n_params = len(names)
        update_rms = update_flags = None
        update_odd = False
        if updates is not None and n_params > 0:
            update_block = updates.reshape(len(records), n_params, 2)
            update_rms, update_flags = update_block[:, :, 0].tolist(), update_block[:, :, 1].tolist()
            flag_column = update_block[:, :, 1]
            update_odd = bool(((flag_column != 0) & (flag_column != MEASURED)).any())
        for i, record in enumerate(records):
            flagged: list[tuple[int, float]] = []
            gone: set[str] = set()
            if update_rms is not None and update_seen and update_seen[i]:
                if not update_odd:
                    record["update_rms"] = dict(
                        zip(compress(names, update_flags[i]), compress(update_rms[i], update_flags[i]))
                    )
                else:
                    record["update_rms"] = {
                        name: size for name, size, flag in zip(names, update_rms[i], update_flags[i]) if flag == MEASURED
                    }
                    flagged = [(index, flag) for index, flag in enumerate(update_flags[i]) if flag in SAID_FLAGS]
            amp = amps[i] if amps is not None else None
            by_scaler = bool(amp and "step_skipped" in amp and amp["step_skipped"])
            if by_scaler and _UPDATE_ROWS in amp:
                gone = {
                    names[index]
                    for n, rows in enumerate(amp[_UPDATE_ROWS])
                    if amp.get(f"{_UPDATE_SKIPPED}{n}")
                    for index in rows
                }
                if "update_rms" in record:
                    kept = {name: size for name, size in record["update_rms"].items() if name not in gone}
                    if kept:
                        record["update_rms"] = kept
                    else:
                        del record["update_rms"]
            if record.get("step_skipped_by") in _BY_OPTIMIZER and amp is not None and _READER_ROWS in amp:
                gone = {
                    names[index]
                    for n, rows in enumerate(amp[_READER_ROWS])
                    if amp.get(f"{_READER_SKIPPED}{n}") != SKIP_APPLIED
                    for index in rows
                }
                if "update_rms" in record:
                    record["update_rms"] = {name: size for name, size in record["update_rms"].items() if name not in gone}
            elif record.get("step_skipped_by") in _BY_OPTIMIZER:
                gone = set(names)
                record.pop("update_rms", None)
            if flagged or self._reasons:
                self._say_flagged(record, flagged, gone, names, steps[i])
            if not record.get("update_rms", True):
                del record["update_rms"]
        if update_why:
            records[0]["update_not_read"] = {**update_why, **records[0].get("update_not_read", {})}
