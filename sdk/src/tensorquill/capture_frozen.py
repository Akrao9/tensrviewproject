"""The frozen-parameter check (`frozen_check=`, off by default): whether a parameter that is expected to stay as it
is changed its value while it was frozen, read at the weight checks' cadence and compared on the device.

What is watched: with `frozen_check=True`, every parameter of the model that does not require a gradient at `init`;
with a name or a list of `fnmatch` patterns, those of them whose name matches. Parameters that are the same object
(tied embeddings) or views of the same storage at the same offset, shape and stride are one watched tensor, under the
first name `named_parameters` gives, with the others as its aliases; a frozen name that shares its storage with a
trainable parameter is not watched (it is not frozen). Buffers (a BatchNorm's running statistics) are never watched.
Refused by name, with the reason, and never compared: a parameter on meta, a DTensor (a shard is not gathered), a
flattened FSDP1 parameter, a sparse or nested one, an empty one, a 16-byte element type, and every parameter of a model
`capture_options._sharded` finds sharded across ranks. A scope that leaves nothing watched makes the check unavailable.

The method, for each watched tensor: `samples` positions (64 by default; all of them for a smaller tensor), one in
each of `samples` equal stretches of its elements in row-major order, at a place inside the stretch fixed by its name
(`sample_positions`, which the writer uses to name a position), whose values are kept on the device as their bit
patterns, and the float64 norm of the whole tensor (float32 on Apple MPS). At a check, a sampled position whose bits
differ from the baseline's is a proven change at that position; a norm whose bits differ proves the tensor changed
somewhere, not where. Writing the same values again (which moves PyTorch's version counter) changes neither. Blind
spots, stated in every record: a change at positions not sampled that leaves the norm's bits as they were (a sign flip,
a permutation, a swap of equal magnitudes) is not seen, and a change undone before the next check is not seen. The
whole tensor is never claimed to be verified: a record gives the positions compared and the elements they stand for.

The baseline is fixed: a check compares with the values at the baseline, not with the previous check, so a change
stays visible at every later check until a new baseline is taken. A new baseline is taken, and the interval before it
is not judged, for a tensor that became trainable since the last check (it is left out while it is trainable, and
baselined again once frozen), one whose parameter object, storage, dtype, device or shape changed (`model.to`, a
`.data` swap, a replaced attribute), one whose module had `load_state_dict` called on it or on a module above it
(a post hook registered at `init`, before the model's first compiled call), and every tensor after `Session.rebaseline_frozen` or a
`Session.frozen_change` block (a declared adapter merge or unmerge, a restore done another way). Inside a
`frozen_change` block no tensor is compared. A new process (a resume) starts with new baselines.

Cost, opt-in only: per watched tensor on its device, `samples` positions (int64) and their values, an owner index
(int64), its first sample's place and its norm: at most `samples` x 24 + 24 bytes, 1,560 bytes at the
default (`device_bytes`). No copy of a
tensor is kept. On the training thread at every step end, one host pass over the watched tensors (their
`requires_grad`); at a check, one host pass over `named_parameters`, one gather of the samples per tensor, one fused
norm per device and dtype and a handful of reductions, all queued on the device with no host read. The result leaves
the device with the step's other values at the next flush, as 0-dim floating tensors of the step's scaler entries
(`_ring_amp`), so a count or a sample number is exact up to 2**24 and a difference is kept to float32 when a float32
scaler value shares the transfer. Up to `FROZEN_NAMED` changed tensors are named per check and device group, with
their counts; the rest are counted. Values and weights are never written: only counts, a sample's flat index and the
largest absolute difference at the sampled positions.

Never raises into training: a failure turns the check off with one warning and writes `unavailable` with the reason on
the step it happened. Imports torch, the standard library and `distributed.py` only.
"""

from __future__ import annotations

import fnmatch
import hashlib
import weakref
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import nn

from .distributed import DTensor

FROZEN_SAMPLES = 64
FROZEN_SAMPLES_MAX = 4096
FROZEN_NAMED = 8
FROZEN_REFUSED_SHOWN = 8
FROZEN_METHOD = "sampled_positions_and_norm"
FROZEN_LIMITS = (
    "changes are proven only at the sampled positions; a change elsewhere is seen only when it moves the tensor's "
    "norm, so a sign flip, a permutation or a swap of equal magnitudes there is not seen, nor is a change undone "
    "before the next check"
)
_META = "frozen_meta"
_VALUE = "frozen_v"
_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_HASH_MULT = 2654435761
_HASH_MOD = 2147483648
_STRIDE_MULT = 40503


def check_options(frozen_check: Any, frozen_samples: Any) -> None:
    """`init`'s checks of `frozen_check` (False, True, a parameter name or pattern, or a list or tuple of them) and
    `frozen_samples` (an integer from 1 to `FROZEN_SAMPLES_MAX`). Raises `TypeError` or `ValueError`."""
    if not isinstance(frozen_check, (bool, str, list, tuple)):
        raise TypeError(f"frozen_check must be True, False, a parameter name or pattern, or a list of them, not "
                        f"{type(frozen_check).__name__}")
    if isinstance(frozen_check, (list, tuple)) and not all(isinstance(p, str) and p for p in frozen_check):
        raise TypeError("frozen_check's list must hold parameter names or fnmatch patterns, each a non-empty string")
    if isinstance(frozen_check, str) and not frozen_check:
        raise ValueError("frozen_check must not be an empty string")
    if isinstance(frozen_samples, bool) or not isinstance(frozen_samples, int):
        raise TypeError(f"frozen_samples must be an integer, not {type(frozen_samples).__name__}")
    if not 1 <= frozen_samples <= FROZEN_SAMPLES_MAX:
        raise ValueError(f"frozen_samples must be from 1 to {FROZEN_SAMPLES_MAX}, not {frozen_samples}")


def enabled(frozen_check: Any) -> bool:
    """Whether `frozen_check` asks for the check: True, a name or a non-empty list."""
    return frozen_check is True or (isinstance(frozen_check, str) and bool(frozen_check)) or (
        isinstance(frozen_check, (list, tuple)) and bool(frozen_check))


def name_seed(name: str) -> int:
    """A tensor's place inside each stretch: 20 bits of the SHA-256 of its name, the same in every process."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big") & 0xFFFFF


def sample_count(numel: int, samples: int) -> int:
    return min(int(numel), int(samples))


def sample_positions(name: str, numel: int, samples: int) -> list[int]:
    """The flat row-major indices sampled of a tensor named `name` with `numel` elements: every index when
    `numel <= samples`, else one in each of `samples` stretches `[j * numel // samples, (j + 1) * numel // samples)`,
    at `hash(j, name) % width` inside it. The device computes the same integers (`_device_positions`)."""
    k = sample_count(numel, samples)
    if numel <= samples:
        return list(range(numel))
    seed = name_seed(name)
    out = []
    for j in range(k):
        lo, hi = j * numel // k, (j + 1) * numel // k
        h = ((j * _STRIDE_MULT + seed) * _HASH_MULT) % _HASH_MOD
        out.append(lo + h % (hi - lo))
    return out


def _device_positions(name: str, numel: int, samples: int, device: torch.device) -> torch.Tensor:
    k = sample_count(numel, samples)
    j = torch.arange(k, dtype=torch.int64, device=device)
    if numel <= samples:
        return j
    lo = torch.div(j * numel, k, rounding_mode="floor")
    hi = torch.div((j + 1) * numel, k, rounding_mode="floor")
    h = torch.remainder((j * _STRIDE_MULT + name_seed(name)) * _HASH_MULT, _HASH_MOD)
    return lo + torch.remainder(h, hi - lo)


def _storage_key(t: torch.Tensor) -> tuple[Any, ...] | None:
    try:
        return (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.dtype,
                str(t.device))
    except Exception:  # noqa: BLE001
        return None


def _identity(t: torch.Tensor) -> tuple[Any, ...]:
    return (t.data_ptr(), t.dtype, str(t.device), tuple(t.shape), tuple(t.stride()))


def _refusal(param: torch.Tensor) -> str | None:
    if DTensor is not None and isinstance(param, DTensor):
        return (f"a DTensor ({', '.join(type(p).__name__ for p in param.placements)}): its shard on this rank is not "
                "the parameter, and the check does not gather it")
    if getattr(param, "_fsdp_flattened", False) is True:
        return "flattened by FSDP1: this rank holds a shard, which the check does not gather"
    if param.device.type == "meta":
        return "on the meta device, so it holds no values"
    if param.layout != torch.strided or param.is_nested:
        return f"its layout ({param.layout}) is not strided"
    if param.numel() == 0:
        return "it holds no elements"
    if param.element_size() not in _BITS:
        return f"its element type ({param.dtype}) is {param.element_size()} bytes, which has no integer view"
    return None


def _gather(data: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """`data`'s elements at the flat positions `positions` (row-major over its shape), read where they are, without a
    copy of the tensor: `torch.take`, or on Apple MPS, which has no `take` in PyTorch 2.6, an index for each
    dimension (measured on an M1 Pro on Dec 12, 2026: PyTorch 2.6.0 raised NotImplementedError for `aten::take` on MPS)."""
    if data.device.type != "mps":
        return torch.take(data, positions)
    if data.dim() == 0:
        return data.reshape(1)[positions]
    index = []
    rest = positions
    for size in reversed(data.shape):
        index.append(rest % size)
        rest = rest // size
    return data[tuple(reversed(index))]


def _float_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "mps" else torch.float64


class _Entry:
    """One watched tensor."""

    __slots__ = ("name", "aliases", "ref", "identity", "numel", "k", "positions", "bits", "norm", "since",
                 "invalid", "trainable_seen", "loaded", "dtype", "device", "__weakref__")

    def __init__(self, name: str, aliases: list[str], param: torch.Tensor) -> None:
        self.name = name
        self.aliases = aliases
        self.ref = weakref.ref(param)
        self.identity = _identity(param)
        self.numel = param.numel()
        self.k = 0
        self.positions: torch.Tensor | None = None
        self.bits: torch.Tensor | None = None
        self.norm: torch.Tensor | None = None
        self.since: int | None = None
        self.invalid: str | None = "first baseline"
        self.trainable_seen = False
        self.loaded = False
        self.dtype = param.dtype
        self.device = param.device


class _Group:
    """The entries of one device and dtype compared together, and what is fixed between their baselines: which
    entry each sample belongs to, where each entry's samples start, and the baseline norms."""

    __slots__ = ("entries", "owner", "start", "norms", "dtype", "device", "has_norm", "total")

    def __init__(self, entries: list[_Entry]) -> None:
        self.entries = entries
        first = entries[0]
        self.dtype, self.device = first.dtype, first.device
        self.owner = torch.cat([torch.full((e.k,), i, dtype=torch.int64, device=first.device)
                                for i, e in enumerate(entries)])
        starts, at = [], 0
        for e in entries:
            starts.append(at)
            at += e.k
        self.total = at
        self.start = torch.cat([torch.full((1,), b, dtype=torch.int64, device=first.device) for b in starts])
        self.has_norm = all(e.norm is not None for e in entries)
        self.norms = torch.stack([e.norm for e in entries]) if self.has_norm else None


class FrozenWatch:
    """A session's frozen-parameter check (the module docstring). Made by `start`; `step_end` is called by
    `Session._commit` at every step end, before the step's scaler entries go to the ring."""

    def __init__(self, model: nn.Module, scope: Any, samples: int, every: int,
                 warn: Callable[[str], None], sharded: str | None) -> None:
        self.samples = int(samples)
        self.every = int(every)
        self._warn = warn
        self._model = weakref.ref(model)
        self.off: str | None = None
        self.off_written = False
        self.refused: dict[str, str] = {}
        self.unmatched: list[str] = []
        self.entries: list[_Entry] = []
        self._by_name: dict[str, _Entry] = {}
        self._groups: dict[tuple[str, torch.dtype], _Group] = {}
        self._dirty = True
        self.declared: str | None = None
        self._declared: list[str] = []
        self.refused_written = False
        self.checks = 0
        try:
            self._plan(model, scope, sharded)
        except Exception as error:  # noqa: BLE001
            self.entries, self._by_name = [], {}
            self.off = f"planning it raised {type(error).__name__}: {str(error)[:200]}"

    def _plan(self, model: nn.Module, scope: Any, sharded: str | None) -> None:
        named = list(model.named_parameters(remove_duplicate=False))
        patterns = None if scope is True else ([scope] if isinstance(scope, str) else list(scope))
        trainable_keys: dict[Any, str] = {}
        for name, p in named:
            if p.requires_grad:
                key = _storage_key(p.detach()) if _refusal(p) is None else None
                if key is not None:
                    trainable_keys.setdefault(key, name)
        matched_patterns: set[str] = set()
        by_object: dict[int, _Entry] = {}
        by_storage: dict[Any, _Entry] = {}
        for name, p in named:
            if patterns is not None:
                hits = [pattern for pattern in patterns if fnmatch.fnmatchcase(name, pattern)]
                if not hits:
                    continue
                matched_patterns.update(hits)
            if p.requires_grad:
                if patterns is not None:
                    self.refused[name] = "trainable at init: the check watches frozen parameters only"
                continue
            if id(p) in by_object:
                by_object[id(p)].aliases.append(name)
                continue
            if sharded is not None:
                self.refused[name] = f"the model is sharded across ranks ({sharded}); the check does not gather shards"
                continue
            why = _refusal(p)
            if why is not None:
                self.refused[name] = why
                continue
            key = _storage_key(p.detach())
            if key is not None and key in trainable_keys:
                self.refused[name] = f"it shares its storage with the trainable parameter {trainable_keys[key]!r}"
                continue
            if key is not None and key in by_storage:
                by_storage[key].aliases.append(name)
                by_object[id(p)] = by_storage[key]
                continue
            entry = _Entry(name, [], p)
            self.entries.append(entry)
            self._by_name[name] = entry
            by_object[id(p)] = entry
            if key is not None:
                by_storage[key] = entry
        if patterns is not None:
            self.unmatched = [pattern for pattern in patterns if pattern not in matched_patterns]
        if not self.entries:
            why = "no parameter in its scope could be watched"
            if self.refused:
                first = next(iter(self.refused.items()))
                why += f" ({len(self.refused)} refused, the first {first[0]!r}: {first[1]})"
            elif self.unmatched:
                why += f" (no parameter name matched {', '.join(repr(p) for p in self.unmatched[:4])})"
            else:
                why += " (every parameter requires a gradient at init)"
            self.off = why

    def hook_modules(self, model: nn.Module) -> None:
        """A `load_state_dict` post hook on each module that directly holds a watched tensor (registered once, at
        `init`, before the model's first compiled call, and never removed): a load marks that module's tensors for a new baseline."""
        if self.off is not None:
            return
        owners: dict[int, tuple[nn.Module, list[_Entry]]] = {}
        names = {name: entry for entry in self.entries for name in (entry.name, *entry.aliases)}
        for module_name, module in model.named_modules(remove_duplicate=False):
            for local, _ in module.named_parameters(prefix="", recurse=False):
                full = f"{module_name}.{local}" if module_name else local
                entry = names.get(full)
                if entry is not None:
                    owners.setdefault(id(module), (module, []))[1].append(entry)
        me = weakref.ref(self)
        for module, held in owners.values():
            refs = [weakref.ref(e) for e in held]

            def loaded(_module: Any, _keys: Any, refs: list[Any] = refs) -> None:
                try:
                    if me() is None:
                        return
                    for ref in refs:
                        entry = ref()
                        if entry is not None:
                            entry.loaded = True
                except Exception:  # noqa: BLE001
                    pass

            module.register_load_state_dict_post_hook(loaded)

    def device_bytes(self) -> int:
        """The bytes the check holds on the devices now: each entry's positions, bit patterns and norm, and each
        group's owner indices, sample starts and norms."""
        total = 0
        for e in self.entries:
            for t in (e.positions, e.bits, e.norm):
                if t is not None:
                    total += t.numel() * t.element_size()
        for group in self._groups.values():
            for t in (group.owner, group.start, group.norms):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total

    def positions_of(self, name: str) -> list[int]:
        """The flat indices sampled of the watched tensor named `name` (an alias names it too)."""
        for e in self.entries:
            if name == e.name or name in e.aliases:
                return sample_positions(e.name, e.numel, self.samples)
        raise KeyError(name)

    def rebaseline(self, reason: str) -> None:
        for e in self.entries:
            e.invalid = e.invalid or reason
        self._dirty = True

    def begin_declared(self, reason: str) -> None:
        self._declared.append(reason)
        self.declared = reason

    def end_declared(self, reason: str) -> None:
        if reason in self._declared:
            self._declared.remove(reason)
        self.declared = self._declared[-1] if self._declared else None
        self.rebaseline(f"declared: {reason}")

    def step_end(self, committed: int, step: int, pending: dict[str, Any]) -> dict[str, Any]:
        """At every step end: the host pass over `requires_grad`, and at a check (`committed` steps a multiple of
        `every`) the comparison. Returns the scaler entries with this step's frozen-check entries added."""
        if self.off is not None:
            if self.off_written:
                return pending
            self.off_written = True
            return {**pending, _META: self._unavailable_meta()}
        try:
            for e in self.entries:
                p = e.ref()
                if p is not None and p.requires_grad:
                    e.trainable_seen = True
            if committed % self.every:
                return pending
            return {**pending, **self._check(step)}
        except Exception as error:  # noqa: BLE001
            self.off = f"the check raised {type(error).__name__}: {str(error)[:200]}"
            self.off_written = True
            self._warn(f"TensorQuill turned the frozen-parameter check off at step {step}: {self.off}. Training goes "
                       "on; the records from this step say the check is unavailable.")
            return {**pending, _META: self._unavailable_meta()}

    def _unavailable_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = {"unavailable": self.off}
        if self.refused:
            meta["refused"] = self.refused
        return meta

    def _lifecycle(self) -> dict[int, str]:
        """Which entries need a new baseline before they can be compared, and why; the trainable ones are left out."""
        model = self._model()
        current: dict[str, torch.Tensor] = {}
        if model is not None:
            current = {name: p for name, p in model.named_parameters(remove_duplicate=False)}
        why: dict[int, str] = {}
        for index, e in enumerate(self.entries):
            p = e.ref()
            now = current.get(e.name)
            if p is None or now is None or now is not p:
                if now is None:
                    why[index] = "removed"
                    continue
                e.ref = weakref.ref(now)
                e.identity = _identity(now)
                e.numel, e.dtype, e.device = now.numel(), now.dtype, now.device
                why[index] = "replaced by another parameter object"
                p = now
            if p.requires_grad:
                e.trainable_seen = True
                why[index] = "trainable"
                continue
            if e.trainable_seen:
                e.trainable_seen = False
                why[index] = "frozen again after being trainable"
                continue
            ident = _identity(p)
            if ident != e.identity:
                changed = [what for what, a, b in zip(("storage", "dtype", "device", "shape", "stride"), ident,
                                                       e.identity) if a != b]
                e.identity = ident
                e.numel, e.dtype, e.device = p.numel(), p.dtype, p.device
                why[index] = f"its {', '.join(changed)} changed"
                continue
            if e.loaded:
                e.loaded = False
                why[index] = "load_state_dict"
                continue
            if e.invalid is not None:
                why[index] = e.invalid
        return why

    @torch.no_grad()
    def _check(self, step: int) -> dict[str, Any]:
        self.checks += 1
        why = self._lifecycle()
        declared = self.declared
        baselined: list[tuple[str, str]] = []
        left_out: list[tuple[str, str]] = []
        for index, reason in why.items():
            e = self.entries[index]
            if reason in ("trainable", "removed"):
                left_out.append((e.name, reason))
                e.bits = e.norm = None
                e.since = None
                continue
            if declared is not None:
                continue
            refusal = _refusal(e.ref())
            if refusal is not None:
                left_out.append((e.name, refusal))
                e.bits = e.norm = None
                e.since = None
                continue
            self._baseline(e, step)
            e.invalid = None
            baselined.append((e.name, reason))
            self._dirty = True
        meta: dict[str, Any] = {
            "step": step, "every": self.every, "samples": self.samples, "watched": len(self.entries),
            "baselined": len(baselined), "groups": [],
        }
        if baselined:
            meta["baselined_why"] = _count_reasons(baselined)
            meta["baselined_names"] = [name for name, _ in baselined[:FROZEN_REFUSED_SHOWN]]
        if left_out:
            meta["left_out"] = dict(left_out[:FROZEN_REFUSED_SHOWN])
            meta["left_out_count"] = len(left_out)
        if declared is not None:
            meta["declared"] = declared
        if not self.refused_written:
            self.refused_written = True
            if self.refused:
                meta["refused"] = self.refused
            if self.unmatched:
                meta["unmatched"] = list(self.unmatched)
        out: dict[str, Any] = {}
        if declared is None:
            compare = [e for i, e in enumerate(self.entries) if i not in why and e.bits is not None]
            if self._dirty:
                self._groups = {}
                self._dirty = False
            by_group: dict[tuple[str, torch.dtype], list[_Entry]] = {}
            for e in compare:
                by_group.setdefault((str(e.device), e.dtype), []).append(e)
            for g, (key, members) in enumerate(by_group.items()):
                group = self._groups.get(key)
                if group is None or group.entries != members:
                    group = _Group(members)
                    self._groups[key] = group
                values = self._compare(group)
                for j, value in enumerate(values):
                    out[f"{_VALUE}{g}_{j}"] = value
                meta["groups"].append({
                    "names": tuple(e.name for e in members), "since": tuple(e.since for e in members),
                    "k": tuple(e.k for e in members), "numel": tuple(e.numel for e in members),
                    "norm": group.has_norm, "width": len(values),
                })
                for e in members:
                    e.since = step
        meta["compared"] = sum(len(group["names"]) for group in meta["groups"])
        meta["positions"] = sum(sum(group["k"]) for group in meta["groups"])
        meta["elements"] = sum(sum(group["numel"]) for group in meta["groups"])
        return {_META: meta, **out}

    def _baseline(self, e: _Entry, step: int) -> None:
        p = e.ref()
        data = p.detach()
        e.k = sample_count(e.numel, self.samples)
        e.positions = _device_positions(e.name, e.numel, self.samples, data.device)
        e.bits = _gather(data, e.positions).view(_BITS[data.element_size()]).clone()
        e.norm = None
        if data.is_floating_point():
            try:
                e.norm = next(iter(_norms([data], _float_dtype(data.device)))).reshape(())
            except Exception:  # noqa: BLE001
                e.norm = None
        e.since = step

    def _compare(self, group: _Group) -> list[torch.Tensor]:
        """The group's result as 0-dim floating tensors on its device: the count of changed tensors, then for the
        first `FROZEN_NAMED` of them (by order): index, changed flag, positions changed, largest difference, first
        changed sample and whether the norm changed."""
        device, n = group.device, len(group.entries)
        fdt = _float_dtype(device)
        params = [e.ref().detach() for e in group.entries]
        current = torch.cat([_gather(t, e.positions) for t, e in zip(params, group.entries)])
        baseline = torch.cat([e.bits for e in group.entries])
        bits = current.view(_BITS[current.element_size()])
        differ = bits != baseline
        flags = differ.to(fdt)
        changed_positions = torch.zeros(n, dtype=fdt, device=device).index_add_(0, group.owner, flags)
        before = baseline.view(group.dtype)
        if current.is_complex():
            delta = (current.to(torch.complex128 if fdt == torch.float64 else torch.complex64)
                     - before.to(torch.complex128 if fdt == torch.float64 else torch.complex64)).abs().to(fdt)
        else:
            delta = (current.to(fdt) - before.to(fdt)).abs()
        delta = torch.where(differ, torch.nan_to_num(delta, nan=float("inf")), torch.zeros_like(delta))
        largest = torch.zeros(n, dtype=fdt, device=device).scatter_reduce_(0, group.owner, delta, "amax")
        sample = (torch.arange(group.total, dtype=torch.int64, device=device) - group.start[group.owner]).to(fdt)
        big = float(FROZEN_SAMPLES_MAX + 1)
        first = torch.full((n,), big, dtype=fdt, device=device).scatter_reduce_(
            0, group.owner, torch.where(differ, sample, torch.full_like(sample, big)), "amin")
        if group.has_norm and group.norms is not None:
            norms = torch.stack(list(_norms(params, fdt)))
            norm_bits = _BITS[norms.element_size()]
            norm_changed = (norms.view(norm_bits) != group.norms.view(norm_bits)).to(fdt)
        else:
            norm_changed = torch.zeros(n, dtype=fdt, device=device)
        changed = ((changed_positions > 0) | (norm_changed > 0)).to(fdt)
        count = changed.sum().reshape(1)
        m = min(FROZEN_NAMED, n)
        order = torch.arange(n, 0, -1, dtype=fdt, device=device)
        score, index = torch.topk(changed * order, m)
        picked = torch.cat([
            count, index.to(fdt), (score > 0).to(fdt), changed_positions[index], largest[index], first[index],
            norm_changed[index],
        ])
        return list(picked.unbind())


def _norms(tensors: list[torch.Tensor], dtype: torch.dtype) -> Iterable[torch.Tensor]:
    foreach = getattr(torch, "_foreach_norm", None)
    if foreach is not None:
        try:
            return foreach(tensors, 2, dtype=dtype)
        except (RuntimeError, TypeError):
            pass
    return [torch.linalg.vector_norm(t, 2, dtype=dtype) for t in tensors]


def _count_reasons(items: Sequence[tuple[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _, reason in items:
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def start(model: nn.Module, frozen_check: Any, frozen_samples: int, every: int,
          warn: Callable[[str], None]) -> FrozenWatch:
    """The session's `FrozenWatch`, its load hooks registered. A failure while planning (not an option's check,
    which `check_options` made first) gives a watch that is off, with the reason, never an exception. Whether the
    model is sharded is `capture_options._sharded`'s answer, looked up there at the call."""
    from . import capture_options

    try:
        how = capture_options._sharded(model)
    except Exception:  # noqa: BLE001
        how = None
    watch = FrozenWatch(model, frozen_check, frozen_samples, every, warn, how)
    try:
        watch.hook_modules(model)
    except Exception as error:  # noqa: BLE001
        watch.off = f"registering its load_state_dict hooks raised {type(error).__name__}: {str(error)[:200]}"
    if watch.off is not None:
        warn(f"TensorQuill's frozen-parameter check (frozen_check=) is unavailable for this session: {watch.off}.")
    return watch


def record_entry(amp: dict[str, Any]) -> dict[str, Any] | None:
    """The record's `frozen_weights` object from a step's scaler entries, on the writer, after the values reached
    the host as Python floats; None when the step has none. See `FROZEN_FIELDS`."""
    meta = amp.get(_META)
    if not isinstance(meta, dict):
        return None
    try:
        return _record_entry(amp, meta)
    except Exception as error:  # noqa: BLE001
        return {"v": 1, "unavailable": f"the writer could not read the check's values ({type(error).__name__})"}


def _record_entry(amp: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    if "unavailable" in meta:
        out: dict[str, Any] = {"v": 1, "unavailable": meta["unavailable"]}
        if meta.get("refused"):
            out["refused"] = _bounded(meta["refused"])
            out["refused_count"] = len(meta["refused"])
        return out
    entry: dict[str, Any] = {
        "v": 1, "method": FROZEN_METHOD, "samples": meta["samples"], "every": meta["every"],
        "watched": meta["watched"], "compared": meta["compared"], "baselined": meta["baselined"],
        "positions": meta["positions"], "elements": meta["elements"],
    }
    named: dict[str, dict[str, Any]] = {}
    changed = 0
    for g, group in enumerate(meta["groups"]):
        width = group["width"]
        values = [amp.get(f"{_VALUE}{g}_{j}") for j in range(width)]
        m = (width - 1) // 6
        changed += int(values[0])
        for slot in range(m):
            at = 1 + slot
            if not values[at + m]:
                continue
            index = int(values[at])
            name = group["names"][index]
            if len(named) >= FROZEN_NAMED:
                continue
            k, numel = group["k"][index], group["numel"][index]
            positions_changed = int(values[at + 2 * m])
            shown: dict[str, Any] = {
                "since": group["since"][index], "positions_changed": positions_changed, "positions_compared": k,
                "norm_changed": bool(values[at + 5 * m]),
            }
            if positions_changed:
                sample = int(values[at + 4 * m])
                shown["first_position"] = sample_positions(name, numel, meta["samples"])[sample]
                shown["max_abs_diff"] = float(values[at + 3 * m])
            named[name] = shown
    entry["changed"] = changed
    if named:
        entry["parameters"] = named
    for key in ("baselined_why", "baselined_names", "left_out", "left_out_count", "declared", "unmatched"):
        if key in meta:
            entry[key] = meta[key]
    if meta.get("refused"):
        entry["refused"] = _bounded(meta["refused"])
        entry["refused_count"] = len(meta["refused"])
    entry["limits"] = FROZEN_LIMITS
    return entry


def _bounded(found: dict[str, str]) -> dict[str, str]:
    return dict(list(found.items())[:FROZEN_REFUSED_SHOWN])
