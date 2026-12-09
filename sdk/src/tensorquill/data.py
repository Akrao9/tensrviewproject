"""Data progress and checkpoint manifests: host-side metadata only.

Nothing here reads a sample or a weight. A step's `data` record holds how many batches
were drawn, a hash of their sample indices (or ids), the loader pass and the sampler's own
epoch; a checkpoint's manifest says which components a state dict holds and a few cheap
identities of each (counts, an optimizer's step, a scheduler's `last_epoch`, a loss scale).

- `session.data(indices, ...)` notes one batch. `session.watch_loader(loader)` does it for
  every batch of a `torch.utils.data.DataLoader`, reading the indices its batch sampler
  yields (map-style datasets) or the ids a callable takes from each batch (`ids=`, needed for
  an `IterableDataset`, whose sampler yields no indices).
- `session.checkpoint(state, event="save" | "load")` records the manifest of the state dict
  that was saved or loaded. At a load the checkpoint's tensors are also compared with the
  model's by name and shape (`load_manifest`, CHECKPOINT_TENSOR_CONTRACT.md): names and shapes
  only, read from each module's own tables, never through `state_dict()`.
  `session.checkpoint_files(folder, event="load")` compares a folder's `.safetensors` weights
  the same way, listed from their headers alone (`safetensors_listing`): no tensor byte is read.

The hash is BLAKE2b (8 bytes, unkeyed) over each batch's length and bytes, in order, so
every process, rank and attempt that draws the same samples in the same order gets the same
hash. A batch of integers that fit int64 is its indices as little-endian int64 after a tag
byte (one C loop: the common case); any other batch is a tag byte, then each item's type,
byte length and bytes (text as UTF-8, bytes as they are), so batches of different ids do
not share their bytes. It is written as `v2:` and 16 hex digits, or `v3:` for a step that drew
a batch holding both bools and other integers (below).

The prefix is the encoding's version. A writer before it wrote the 16 hex digits alone,
from int64 indices or from the items' text joined by NUL bytes, in which different batches
could share their bytes (`["a\\x00b", "c"]` and `["a", "b\\x00c"]`; byte ids decoded with
replacement). Hashes of two versions are of different encodings: equal batches give
different hashes, so a reader compares only hashes of one version (the text before the first
`:`, none for the old writer's) and leaves a pair of two versions not compared.

`v3` (C16, lane X4, Nov 19, 2026) is `v2` without its one exception: the `v2` writer hashed a
list that starts with an int and holds a bool as its integers (`[1, True]` as `[1, 1]`), and
now such a batch is typed items, as `(1, True)` already was. Every other batch's bytes are as
they were, so a step whose batches hold no bool beside another integer keeps its `v2:` hash
(and resumes from a `v2` run are still compared); a step that drew one is written `v3:`, so its
hash is never compared with the `v2` writer's hash of the same batch. A tuple `(1, True)`,
which `v2` hashed right, is written `v3:` too, so a batch's kind does not depend on what holds
it. Telling the two apart
costs one C loop over the batch's types beside the one that packs it.
"""

from __future__ import annotations

import collections
import copyreg
import hashlib
import itertools
import weakref
import json

from .jsontext import loads as _json_loads
import numbers
import os
import re
import stat
import sys
import threading
import warnings
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import torch

# Component names a manifest can list, in the order they are reported.
COMPONENTS = ("model", "optimizer", "scheduler", "scaler", "rng", "data")
_DATA_WORDS = ("dataloader", "data_loader", "sampler", "data_state", "data_position", "loops", "dataset")
_COUNTER_KEYS = ("step", "global_step", "epoch", "iteration", "steps", "global_steps")
_MAX_OTHER = 20


HASH_PREFIX = "v2:"  # the version of the encoding below; the old writer's hashes have none
MIXED_PREFIX = "v3:"  # a step that drew a batch of bools and other integers (C16, lane X4)
_INTS, _ITEMS = b"i", b"t"  # a batch's first byte: int64 indices, or typed items


def _int_bytes(values: Any) -> bytes | None:
    """Little-endian int64, in one C loop (a Python loop over 1,024 indices took 0.6 ms)."""
    try:
        packed = array("q", values)
    except (TypeError, ValueError, OverflowError):
        return None
    if sys.byteorder == "big":
        packed.byteswap()
    return _INTS + packed.tobytes()


def _item_bytes(value: Any) -> bytes:
    """One id of a batch that is not all int64: its type, its byte length, its bytes."""
    if isinstance(value, str):
        kind, raw = b"s", value.encode("utf-8", "surrogatepass")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        kind, raw = b"b", bytes(value)
    elif isinstance(value, bool):
        kind, raw = b"?", b"1" if value else b"0"
    elif isinstance(value, numbers.Integral):
        kind, raw = b"n", str(int(value)).encode()
    elif isinstance(value, numbers.Real):
        kind, raw = b"f", repr(float(value)).encode()
    else:
        cls = type(value)
        kind, raw = b"o", f"{cls.__module__}.{cls.__qualname__}\x00{value}".encode("utf-8", "surrogatepass")
    return kind + len(raw).to_bytes(8, "little") + raw


def _mixed(values: list[Any]) -> bool:
    """Whether a batch holds a bool and another integer: the batches whose bytes `v2` got wrong."""
    return any(isinstance(v, bool) for v in values) and any(
        isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in values
    )


def _identity(values: Any) -> tuple[bytes | None, bool]:
    """The bytes a batch's sample indices (or ids) are hashed from (None when there are none), and
    whether the batch is mixed (`_mixed`)."""
    if values is None:
        return None, False
    if isinstance(values, list) and values and set(map(type, values)) == {int}:
        # The common case: a batch sampler's list of Python ints. Only `int` itself: `array("q")`
        # also takes anything with `__index__`, a one-element bool tensor among them, which would
        # pack as 1. The rest are read item by item below, and an integer one packs the same.
        fast = _int_bytes(values)
        if fast is not None:
            return fast, False
    if isinstance(values, torch.Tensor):
        values = values.detach().reshape(-1).tolist()
    elif isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(values, Iterable):
        values = [values]
    else:
        values = [v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v for v in values]
    if not values or any(v is None for v in values):
        return None, False  # an IterableDataset's sampler yields None for every sample
    if all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in values):
        fast = _int_bytes(values)
        if fast is not None:
            return fast, False  # else an index beyond int64: typed items below
    return _ITEMS + b"".join(_item_bytes(v) for v in values), _mixed(values)


MAX_REF_IDS = 128
MAX_REF_ID_CHARS = 128
MAX_MICROBATCHES_RECORDED = 16


def _short_text(value: Any, limit: int = MAX_REF_ID_CHARS) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:limit]


def dataset_info(dataset: Any, *, revision: Any = None, name: Any = None) -> dict[str, str] | None:
    """Extract a compact, JSON-safe dataset identity (revision/fingerprint, name, config, split)
    by duck-typing common dataset objects (Hugging Face `datasets.Dataset`/`IterableDataset`,
    PyTorch `Subset`, or custom `.dataset_revision`/`.revision`/`.fingerprint`) without importing
    `datasets`. Explicit `revision` and `name` override auto-detected values."""
    rev = _short_text(revision)
    ds_name = _short_text(name)
    config: str | None = None
    split: str | None = None
    cur = dataset
    seen: set[int] = set()
    for _ in range(8):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        info = getattr(cur, "info", None)
        if rev is None:
            for attr in ("dataset_revision", "_fingerprint", "revision", "fingerprint"):
                val = getattr(cur, attr, None)
                if isinstance(val, (str, int)) and not isinstance(val, bool):
                    rev = _short_text(val)
                    if rev is not None:
                        break
            if rev is None and info is not None:
                ver = getattr(info, "version", None)
                if ver is not None:
                    rev = _short_text(ver)
            if rev is None:
                ver = getattr(cur, "version", None)
                if isinstance(ver, (str, int)) and not isinstance(ver, bool):
                    rev = _short_text(ver)
        if ds_name is None:
            if info is not None:
                ds_name = _short_text(getattr(info, "dataset_name", None)) or _short_text(getattr(info, "builder_name", None))
            if ds_name is None:
                for attr in ("dataset_name", "name"):
                    val = getattr(cur, attr, None)
                    if isinstance(val, str):
                        ds_name = _short_text(val)
                        if ds_name is not None:
                            break
        if config is None and info is not None:
            config = _short_text(getattr(info, "config_name", None))
        if split is None:
            raw_split = getattr(cur, "split", None)
            if raw_split is not None:
                split = _short_text(raw_split)
        nxt = getattr(cur, "dataset", None)
        if nxt is None:
            nxt = getattr(cur, "data_source", None)
        if nxt is cur:
            break
        cur = nxt
    out: dict[str, str] = {}
    if rev is not None:
        out["revision"] = rev
    if ds_name is not None:
        out["name"] = ds_name
    if config is not None:
        out["config"] = config
    if split is not None:
        out["split"] = split
    return out or None


def batch_reference(
    values: Any, *, batch_index: Any = None, shard: Any = None, offset: Any = None,
) -> dict[str, Any] | None:
    """A bounded, retrievable reference to one microbatch's samples (only recorded when
    `batch_refs=True`). Never stores raw text or token payloads: only sample indices/IDs and
    optional batch/shard/offset coordinates."""
    ref: dict[str, Any] = {}
    if values is not None:
        if isinstance(values, torch.Tensor):
            items: list[Any] = values.detach().reshape(-1).tolist()
        elif isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(values, Iterable):
            items = [values]
        else:
            items = [v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v for v in values]
        if items and not any(v is None for v in items):
            total = len(items)
            head = items[:MAX_REF_IDS]
            if all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in head):
                ref["indices"] = [int(v) for v in head]
                if total > MAX_REF_IDS:
                    ref["indices_truncated"] = total
            else:
                safe: list[Any] = []
                for v in head:
                    if isinstance(v, numbers.Integral) and not isinstance(v, bool):
                        safe.append(int(v))
                    elif isinstance(v, (bytes, bytearray, memoryview)):
                        safe.append(bytes(v).decode("utf-8", "replace")[:MAX_REF_ID_CHARS])
                    else:
                        safe.append(str(v)[:MAX_REF_ID_CHARS])
                ref["ids"] = safe
                if total > MAX_REF_IDS:
                    ref["ids_truncated"] = total
    idx = _int_or_none(batch_index)
    if idx is not None:
        ref["batch_index"] = idx
    if shard is not None:
        ref["shard"] = shard if isinstance(shard, (int, str)) and not isinstance(shard, bool) else str(shard)
    off = _int_or_none(offset)
    if off is not None:
        ref["offset"] = off
    return ref or None


def _maybe_tensor(value: Any) -> torch.Tensor | None:
    return value if isinstance(value, torch.Tensor) else None


def _should_defer(tensor: torch.Tensor, defer_device: bool | str) -> bool:
    if defer_device == "always":
        return True
    return bool(defer_device) and tensor.device.type != "cpu"


def _count_mask(cond: torch.Tensor, *, defer_device: bool | str = False) -> int | torch.Tensor:
    total = cond.sum()
    if _should_defer(total, defer_device):
        return total.detach().to(torch.int64).reshape(())
    return int(total.item())


def _int_or_deferred(value: Any, *, defer_device: bool | str = False) -> int | torch.Tensor | None:
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        if _should_defer(value, defer_device) and not value.is_floating_point():
            return value.detach().to(torch.int64).reshape(())
        return _int_or_none(value)
    return _int_or_none(value)


def _pad_tokens_from_attention_mask(
    attention_mask: torch.Tensor,
    input_ids: torch.Tensor | None,
    pad_token_id: int | None,
    *,
    defer_device: bool | str = False,
) -> tuple[int | torch.Tensor | None, bool]:
    """Count padded tokens from a 2D `(B, S)` `attention_mask` without misreading additive or
    ambiguous masks. Returns `(pad_tokens, uses_sentinel)` where `uses_sentinel=True` means a
    deferred negative `int64` device scalar (`-1`) encodes unknown/ambiguous padding.

    Supported conventions:
    - `bool`: `True` = attend, `False` = pad.
    - Non-negative integers (`0` = pad, `>= 1` = real token or packed segment ID).
    - Binary float (`0.0` / `1.0` with at least one `1.0`, no NaN): `0.0` = pad.
    - Additive float (`0.0` = attend, `<= -1e3` such as `-inf`, `-1e4`, `-1e9`, `finfo.min` = pad,
      at least one `< 0`, no NaN or `+inf`): `< 0` = pad.
    Ambiguous masks (all-zero float, mixed positive/negative, small float biases, negative
    integers, NaN/`+inf`) fall back to `input_ids == pad_token_id` when available, otherwise
    report padding as unknown (`None`).
    """
    defer = _should_defer(attention_mask, defer_device)
    has_fallback = pad_token_id is not None and input_ids is not None

    if attention_mask.dtype == torch.bool:
        return _count_mask(~attention_mask, defer_device=defer_device), False

    if not attention_mask.is_floating_point():
        has_neg = (attention_mask < 0).any()
        if not defer:
            if bool(has_neg.item()):
                if has_fallback:
                    assert input_ids is not None
                    return _count_mask(input_ids == pad_token_id, defer_device=defer_device), False
                return None, False
            return int((attention_mask == 0).sum().item()), False
        raw_pad = (attention_mask == 0).sum().to(torch.int64)
        if has_fallback:
            assert input_ids is not None
            fallback = (input_ids == pad_token_id).sum().to(torch.int64)
            return torch.where(has_neg, fallback, raw_pad).detach().reshape(()), False
        sentinel = torch.full((), -1, dtype=torch.int64, device=attention_mask.device)
        return torch.where(has_neg, sentinel, raw_pad).detach().reshape(()), True

    # Floating-point 2D attention mask: distinguish binary 0/1 from additive 0/-inf masks.
    has_nan = torch.isnan(attention_mask).any()
    has_pos_inf = torch.isposinf(attention_mask).any()
    is_binary = (~has_nan) & ((attention_mask == 0) | (attention_mask == 1)).all() & (attention_mask == 1).any()
    is_additive = (
        (~has_nan)
        & (~has_pos_inf)
        & ((attention_mask == 0) | (attention_mask <= -1000.0)).all()
        & (attention_mask < 0).any()
    )
    if not defer:
        if bool(is_binary.item()):
            return int((attention_mask == 0).sum().item()), False
        if bool(is_additive.item()):
            return int((attention_mask < 0).sum().item()), False
        if has_fallback:
            assert input_ids is not None
            return _count_mask(input_ids == pad_token_id, defer_device=defer_device), False
        return None, False

    raw_bin = (attention_mask == 0).sum().to(torch.int64)
    raw_add = (attention_mask < 0).sum().to(torch.int64)
    if has_fallback:
        assert input_ids is not None
        fallback = (input_ids == pad_token_id).sum().to(torch.int64)
        pad_t = torch.where(is_binary, raw_bin, torch.where(is_additive, raw_add, fallback))
        return pad_t.detach().reshape(()), False
    sentinel = torch.full((), -1, dtype=torch.int64, device=attention_mask.device)
    pad_t = torch.where(is_binary, raw_bin, torch.where(is_additive, raw_add, sentinel))
    return pad_t.detach().reshape(()), True


def batch_token_stats(
    batch: Any,
    *,
    shift_labels: bool = True,
    ignore_index: int = -100,
    pad_token_id: int | None = None,
    defer_device: bool | str = False,
) -> dict[str, Any] | None:
    """Count input, padding, and effective loss-bearing tokens in a single microbatch.

    Follows the loss function's actual target alignment:
    - Explicit `loss_mask`: counts entries `> 0` (float) or `!= 0` (int/bool), unshifted.
    - Explicit `shift_labels`: counts `shift_labels != ignore_index`, unshifted.
    - Standard `labels`: shifts `labels[..., 1:]` when `shift_labels=True` (Hugging Face
      `ForCausalLMLoss` convention, where position 0 is never a prediction target), or counts
      `labels != ignore_index` when `shift_labels=False` (encoder-decoder / MLM / unshifted).
    - Padding: interprets 2D `(B, S)` masks by convention (bool, non-negative integer, binary 0/1
      float, or additive 0/`-inf` float), never misreading 4D packed masks or ambiguous float masks;
      falls back to `input_ids == pad_token_id` when `pad_token_id` is given, and leaves
      `pad_tokens` omitted when padding cannot be observed unambiguously.

    When `defer_device=True`, scalar reductions on non-CPU tensors remain 0-d `int64` device
    tensors (`deferred=True`) so no `.item()` or device sync happens during the training step;
    `DataStep` and the session flush path materialize them in one batched transfer per device.
    """
    if not isinstance(batch, Mapping):
        return None
    input_ids = _maybe_tensor(batch.get("input_ids"))
    if input_ids is None:
        input_ids = _maybe_tensor(batch.get("tokens"))
    labels = _maybe_tensor(batch.get("labels"))
    shift_labels_t = _maybe_tensor(batch.get("shift_labels"))
    loss_mask = _maybe_tensor(batch.get("loss_mask"))
    attention_mask = _maybe_tensor(batch.get("attention_mask"))

    if input_ids is None and labels is None and shift_labels_t is None and loss_mask is None:
        return None

    with torch.no_grad():
        if input_ids is not None:
            input_tokens = int(input_ids.numel())
        elif labels is not None:
            input_tokens = int(labels.numel())
        elif shift_labels_t is not None:
            input_tokens = int(shift_labels_t.numel())
        else:
            assert loss_mask is not None
            input_tokens = int(loss_mask.numel())

        pad_tokens: int | torch.Tensor | None = None
        pad_sentinel = False
        if (
            attention_mask is not None
            and attention_mask.ndim == 2
            and (
                (input_ids is not None and attention_mask.shape == input_ids.shape)
                or attention_mask.numel() == input_tokens
            )
        ):
            pad_tokens, pad_sentinel = _pad_tokens_from_attention_mask(
                attention_mask, input_ids, pad_token_id, defer_device=defer_device
            )
        elif pad_token_id is not None and input_ids is not None:
            pad_tokens = _count_mask(input_ids == pad_token_id, defer_device=defer_device)

        loss_tokens: int | torch.Tensor | None = None
        convention: str | None = None
        if loss_mask is not None:
            cond = (loss_mask > 0) if loss_mask.is_floating_point() else (loss_mask != 0)
            loss_tokens = _count_mask(cond, defer_device=defer_device)
            convention = "loss_mask"
        elif shift_labels_t is not None:
            loss_tokens = _count_mask(shift_labels_t != ignore_index, defer_device=defer_device)
            convention = "shift_labels"
        elif labels is not None:
            if shift_labels:
                if labels.ndim >= 1 and labels.shape[-1] > 1:
                    loss_tokens = _count_mask(labels[..., 1:] != ignore_index, defer_device=defer_device)
                else:
                    loss_tokens = 0
                convention = "causal_lm_shifted"
            else:
                loss_tokens = _count_mask(labels != ignore_index, defer_device=defer_device)
                convention = "unshifted"

    if isinstance(pad_tokens, torch.Tensor) or isinstance(loss_tokens, torch.Tensor):
        out_deferred: dict[str, Any] = {
            "deferred": True,
            "input_tokens": input_tokens,
            "pad_tokens": pad_tokens,
            "loss_tokens": loss_tokens,
            "convention": convention,
        }
        if pad_sentinel:
            out_deferred["pad_sentinel"] = True
        return out_deferred

    non_pad_tokens = max(0, input_tokens - pad_tokens) if pad_tokens is not None else None
    return _finalize_token_stats(
        input_tokens=input_tokens,
        pad_tokens=pad_tokens,
        non_pad_tokens=non_pad_tokens,
        loss_tokens=loss_tokens,
        convention=convention,
    )


def explicit_token_stats(
    *,
    input_tokens: Any = None,
    pad_tokens: Any = None,
    loss_tokens: Any = None,
    convention: str | None = None,
    defer_device: bool | str = False,
) -> dict[str, Any] | None:
    """Build normalized microbatch token stats from caller-supplied counts."""
    inp = _int_or_deferred(input_tokens, defer_device=defer_device)
    pad = _int_or_deferred(pad_tokens, defer_device=defer_device)
    loss = _int_or_deferred(loss_tokens, defer_device=defer_device)
    if inp is None and pad is None and loss is None:
        return None
    conv = convention or ("explicit" if loss is not None else None)
    if isinstance(inp, torch.Tensor) or isinstance(pad, torch.Tensor) or isinstance(loss, torch.Tensor):
        return {
            "deferred": True,
            "input_tokens": inp,
            "pad_tokens": pad,
            "loss_tokens": loss,
            "convention": conv,
        }
    if inp is not None:
        inp = max(0, inp)
    if pad is not None:
        pad = max(0, pad)
    if loss is not None:
        loss = max(0, loss)
    non_pad = max(0, inp - pad) if (inp is not None and pad is not None) else None
    return _finalize_token_stats(
        input_tokens=inp,
        pad_tokens=pad,
        non_pad_tokens=non_pad,
        loss_tokens=loss,
        convention=conv,
    )


def _finalize_token_stats(
    *,
    input_tokens: int | None,
    pad_tokens: int | None,
    non_pad_tokens: int | None,
    loss_tokens: int | None,
    convention: str | None,
) -> dict[str, Any]:
    denom = non_pad_tokens if non_pad_tokens is not None else input_tokens
    loss_frac = (loss_tokens / denom) if (loss_tokens is not None and denom is not None and denom > 0) else None
    padding_only = bool(
        pad_tokens is not None and non_pad_tokens == 0 and input_tokens is not None and input_tokens > 0
    )
    empty = bool(loss_tokens == 0 and denom is not None and denom > 0)
    out: dict[str, Any] = {}
    if input_tokens is not None:
        out["input_tokens"] = input_tokens
    if pad_tokens is not None:
        out["pad_tokens"] = pad_tokens
    if non_pad_tokens is not None:
        out["non_pad_tokens"] = non_pad_tokens
    if loss_tokens is not None:
        out["loss_tokens"] = loss_tokens
    if loss_frac is not None:
        out["loss_frac"] = loss_frac
    if convention is not None:
        out["convention"] = convention
    out["padding_only"] = padding_only
    out["empty"] = empty
    return out


def _is_deferred_stats(token_stats: Mapping[str, Any] | None) -> bool:
    if token_stats is None:
        return False
    return bool(token_stats.get("deferred")) or any(
        isinstance(token_stats.get(k), torch.Tensor)
        for k in ("input_tokens", "pad_tokens", "loss_tokens")
    )


def _resolve_deferred_stats(
    raw: Mapping[str, Any],
    mb: int,
    resolved: Mapping[tuple[int, str], int],
) -> dict[str, Any]:
    pad_sentinel = bool(raw.get("pad_sentinel"))

    def _val(field: str) -> int | None:
        v = raw.get(field)
        if isinstance(v, torch.Tensor):
            v = resolved.get((mb, field))
        if v is None:
            return None
        iv = int(v)
        if field == "pad_tokens" and pad_sentinel and iv < 0:
            return None
        return max(0, iv)

    inp = _val("input_tokens")
    pad = _val("pad_tokens")
    loss = _val("loss_tokens")
    non_pad = max(0, inp - pad) if (inp is not None and pad is not None) else None
    conv = raw.get("convention")
    return _finalize_token_stats(
        input_tokens=inp,
        pad_tokens=pad,
        non_pad_tokens=non_pad,
        loss_tokens=loss,
        convention=conv if isinstance(conv, str) else None,
    )


class _TokenStatsAccumulator:
    """Folds per-microbatch token stats and retains bounded microbatch samples (prioritizing
    empty microbatches, min/max supervised fraction, then earliest microbatches)."""

    def __init__(self) -> None:
        self.batches_counted = 0
        self.input_tokens: int | None = None
        self.pad_tokens: int | None = None
        self.pad_known = True
        self.non_pad_tokens: int | None = None
        self.counted_input_tokens = 0
        self.counted_input_known = True
        self.counted_non_pad_tokens = 0
        self.counted_pad_known = True
        self.loss_tokens = 0
        self.min_loss_tokens: int | None = None
        self.max_loss_tokens: int | None = None
        self.min_loss_frac: float | None = None
        self.max_loss_frac: float | None = None
        self.zero_loss_batches = 0
        self.padding_only_batches = 0
        self.conventions: set[str] = set()
        self.entries_seen = 0
        self._first: list[dict[str, Any]] = []
        self._empty: list[dict[str, Any]] = []
        self._min_frac_entry: dict[str, Any] | None = None
        self._max_frac_entry: dict[str, Any] | None = None
        self._min_tokens_entry: dict[str, Any] | None = None
        self._max_tokens_entry: dict[str, Any] | None = None

    def copy(self) -> "_TokenStatsAccumulator":
        dup = _TokenStatsAccumulator()
        dup.batches_counted = self.batches_counted
        dup.input_tokens = self.input_tokens
        dup.pad_tokens = self.pad_tokens
        dup.pad_known = self.pad_known
        dup.non_pad_tokens = self.non_pad_tokens
        dup.counted_input_tokens = self.counted_input_tokens
        dup.counted_input_known = self.counted_input_known
        dup.counted_non_pad_tokens = self.counted_non_pad_tokens
        dup.counted_pad_known = self.counted_pad_known
        dup.loss_tokens = self.loss_tokens
        dup.min_loss_tokens = self.min_loss_tokens
        dup.max_loss_tokens = self.max_loss_tokens
        dup.min_loss_frac = self.min_loss_frac
        dup.max_loss_frac = self.max_loss_frac
        dup.zero_loss_batches = self.zero_loss_batches
        dup.padding_only_batches = self.padding_only_batches
        dup.conventions = set(self.conventions)
        dup.entries_seen = self.entries_seen
        dup._first = list(self._first)
        dup._empty = list(self._empty)
        dup._min_frac_entry = self._min_frac_entry
        dup._max_frac_entry = self._max_frac_entry
        dup._min_tokens_entry = self._min_tokens_entry
        dup._max_tokens_entry = self._max_tokens_entry
        return dup

    def fold(
        self,
        mb: int,
        token_stats: Mapping[str, Any] | None,
        batch_ref: Mapping[str, Any] | None,
        dataset: Mapping[str, str] | None = None,
    ) -> None:
        if token_stats is None and batch_ref is None:
            return
        self.entries_seen += 1
        entry: dict[str, Any] = {"mb": mb}
        is_empty = False
        frac: float | None = None
        loss: int | None = None
        if token_stats is not None:
            inp = token_stats.get("input_tokens")
            pad = token_stats.get("pad_tokens")
            non_pad = token_stats.get("non_pad_tokens")
            loss = token_stats.get("loss_tokens")
            frac = token_stats.get("loss_frac")
            conv = token_stats.get("convention")
            is_empty = bool(token_stats.get("empty"))
            is_pad_only = bool(token_stats.get("padding_only"))
            if inp is not None:
                self.input_tokens = (self.input_tokens or 0) + inp
                entry["input_tokens"] = inp
            if pad is not None and self.pad_known:
                self.pad_tokens = (self.pad_tokens or 0) + pad
                self.non_pad_tokens = (self.non_pad_tokens or 0) + (non_pad or 0)
                entry["pad_tokens"] = pad
                entry["non_pad_tokens"] = non_pad
            elif pad is not None:
                entry["pad_tokens"] = pad
                entry["non_pad_tokens"] = non_pad
            else:
                self.pad_known = False
                self.pad_tokens = None
                self.non_pad_tokens = None
            if loss is not None:
                self.batches_counted += 1
                self.loss_tokens += loss
                if inp is not None:
                    self.counted_input_tokens += inp
                else:
                    self.counted_input_known = False
                if non_pad is not None:
                    self.counted_non_pad_tokens += non_pad
                else:
                    self.counted_pad_known = False
                self.min_loss_tokens = loss if self.min_loss_tokens is None else min(self.min_loss_tokens, loss)
                self.max_loss_tokens = loss if self.max_loss_tokens is None else max(self.max_loss_tokens, loss)
                entry["loss_tokens"] = loss
            if frac is not None:
                self.min_loss_frac = frac if self.min_loss_frac is None else min(self.min_loss_frac, frac)
                self.max_loss_frac = frac if self.max_loss_frac is None else max(self.max_loss_frac, frac)
                entry["loss_frac"] = frac
            if is_empty:
                self.zero_loss_batches += 1
                entry["empty"] = True
            if is_pad_only:
                self.padding_only_batches += 1
                entry["padding_only"] = True
            if isinstance(conv, str) and conv:
                self.conventions.add(conv)
                entry["convention"] = conv
        if dataset:
            ds_copy = dict(dataset)
            entry["dataset"] = ds_copy
            if "revision" in ds_copy:
                entry["dataset_revision"] = ds_copy["revision"]
        if batch_ref is not None:
            ref_copy = dict(batch_ref)
            if dataset:
                if "revision" in dataset and "dataset_revision" not in ref_copy:
                    ref_copy["dataset_revision"] = dataset["revision"]
                if "dataset" not in ref_copy:
                    ref_copy["dataset"] = dict(dataset)
            entry["ref"] = ref_copy

        if len(self._first) < MAX_MICROBATCHES_RECORDED:
            self._first.append(entry)
        elif mb < max(e["mb"] for e in self._first):
            self._first.append(entry)
            self._first.sort(key=lambda e: e["mb"])
            del self._first[MAX_MICROBATCHES_RECORDED:]

        if is_empty:
            if len(self._empty) < MAX_MICROBATCHES_RECORDED:
                self._empty.append(entry)
            elif mb < max(e["mb"] for e in self._empty):
                self._empty.append(entry)
                self._empty.sort(key=lambda e: e["mb"])
                del self._empty[MAX_MICROBATCHES_RECORDED:]

        if frac is not None:
            if (
                self._min_frac_entry is None
                or frac < self._min_frac_entry["loss_frac"]
                or (frac == self._min_frac_entry["loss_frac"] and mb < self._min_frac_entry["mb"])
            ):
                self._min_frac_entry = entry
            if (
                self._max_frac_entry is None
                or frac > self._max_frac_entry["loss_frac"]
                or (frac == self._max_frac_entry["loss_frac"] and mb < self._max_frac_entry["mb"])
            ):
                self._max_frac_entry = entry
        if loss is not None:
            if (
                self._min_tokens_entry is None
                or loss < self._min_tokens_entry["loss_tokens"]
                or (loss == self._min_tokens_entry["loss_tokens"] and mb < self._min_tokens_entry["mb"])
            ):
                self._min_tokens_entry = entry
            if (
                self._max_tokens_entry is None
                or loss > self._max_tokens_entry["loss_tokens"]
                or (loss == self._max_tokens_entry["loss_tokens"] and mb < self._max_tokens_entry["mb"])
            ):
                self._max_tokens_entry = entry

    def retained_microbatches(self) -> tuple[list[dict[str, Any]], bool]:
        if self.entries_seen == 0:
            return [], False
        if self.entries_seen <= MAX_MICROBATCHES_RECORDED:
            return sorted(self._first, key=lambda e: e["mb"]), False
        selected: dict[int, dict[str, Any]] = {}
        # Priority 1: never drop empty microbatches in favor of healthy ones.
        for entry in sorted(self._empty, key=lambda e: e["mb"]):
            if len(selected) >= MAX_MICROBATCHES_RECORDED:
                break
            selected[entry["mb"]] = entry
        # Priority 2: preserve the step's min and max supervised-fraction microbatches (and their refs).
        min_ext = self._min_frac_entry if self._min_frac_entry is not None else self._min_tokens_entry
        max_ext = self._max_frac_entry if self._max_frac_entry is not None else self._max_tokens_entry
        for extremum in (min_ext, max_ext):
            if (
                extremum is not None
                and extremum["mb"] not in selected
                and len(selected) < MAX_MICROBATCHES_RECORDED
            ):
                selected[extremum["mb"]] = extremum
        # Priority 3: fill remaining slots with the earliest microbatches in order.
        for entry in sorted(self._first, key=lambda e: e["mb"]):
            if len(selected) >= MAX_MICROBATCHES_RECORDED:
                break
            selected.setdefault(entry["mb"], entry)
        return sorted(selected.values(), key=lambda e: e["mb"]), True


class DataStep:
    """What one step drew: the batches noted since the previous step, hashed in order, plus
    optional per-microbatch token/loss-mask counts, dataset revision, and retrievable references."""

    def __init__(self) -> None:
        self.batches = 0
        self._hash: Any = hashlib.blake2b(digest_size=8)
        self._known = True
        self._mixed = False
        self.fields: dict[str, Any] = {}
        self._stats = _TokenStatsAccumulator()
        self._deferred_raw: list[tuple[int, Mapping[str, Any], dict[str, Any] | None, dict[str, str] | None]] = []
        self._datasets: list[dict[str, str]] = []
        self._missing_dataset = False
        self._world_size: int | None = None

    def add(
        self,
        values: Any,
        fields: Mapping[str, Any],
        *,
        token_stats: Mapping[str, Any] | None = None,
        batch_ref: Mapping[str, Any] | None = None,
        dataset: Mapping[str, str] | None = None,
        world_size: int | None = None,
    ) -> None:
        mb = self.batches
        raw, mixed = _identity(values)
        self._mixed |= mixed
        if raw is None:
            self._known = False
        else:
            # The length first, so [1, 2] + [3] and [1] + [2, 3] differ.
            self._hash.update(len(raw).to_bytes(8, "little"))
            self._hash.update(raw)
        self.batches += 1
        self.fields.update((k, v) for k, v in fields.items() if v is not None)
        ds_copy: dict[str, str] | None = dict(dataset) if dataset else None
        if ds_copy is None:
            self._missing_dataset = True
        elif ds_copy not in self._datasets:
            self._datasets.append(ds_copy)
        if world_size is not None and not isinstance(world_size, bool) and int(world_size) > 0:
            self._world_size = int(world_size)
        if token_stats is None and batch_ref is None:
            return
        if _is_deferred_stats(token_stats):
            assert token_stats is not None
            self._deferred_raw.append(
                (mb, token_stats, dict(batch_ref) if batch_ref is not None else None, ds_copy)
            )
            return
        self._stats.fold(mb, token_stats, batch_ref, dataset=ds_copy)

    def has_deferred(self) -> bool:
        return bool(self._deferred_raw)

    def deferred_tensors(self) -> list[tuple[int, str, torch.Tensor]]:
        out: list[tuple[int, str, torch.Tensor]] = []
        for mb, raw, _, _ in self._deferred_raw:
            for field in ("input_tokens", "pad_tokens", "loss_tokens"):
                val = raw.get(field)
                if isinstance(val, torch.Tensor):
                    out.append((mb, field, val))
        return out

    def snapshot(self) -> "dict[str, Any] | DataStep":
        """Step-end handoff into the ring buffer: returns a plain dict when all counts are already
        on the host, or `self` when device scalar counts are deferred until flush (zero sync)."""
        if self._deferred_raw:
            return self
        return self._build_record(self._stats)

    def finalize(self, resolved: Mapping[tuple[int, str], int]) -> dict[str, Any]:
        """Materialize the step record from host-side resolved scalar counts without mutating
        `self` (safe when `hold_newest=True` keeps the newest step's snapshot in the ring)."""
        if not self._deferred_raw:
            return self._build_record(self._stats)
        acc = self._stats.copy()
        for mb, raw, ref, ds_copy in self._deferred_raw:
            stats = _resolve_deferred_stats(raw, mb, resolved)
            acc.fold(mb, stats, ref, dataset=ds_copy)
        return self._build_record(acc)

    def _build_record(self, acc: _TokenStatsAccumulator) -> dict[str, Any]:
        out: dict[str, Any] = {"batches": self.batches}
        if self.batches and self._known:
            out["batch_hash"] = (MIXED_PREFIX if self._mixed else HASH_PREFIX) + self._hash.hexdigest()
        out.update(self.fields)
        if len(self._datasets) == 1 and not self._missing_dataset:
            out["dataset"] = dict(self._datasets[0])
        elif self._datasets:
            out["datasets"] = [dict(d) for d in self._datasets]
        if self._datasets:
            revs = list(dict.fromkeys(d["revision"] for d in self._datasets if "revision" in d))
            if len(revs) == 1 and not self._missing_dataset and all("revision" in d for d in self._datasets):
                out["dataset_revision"] = revs[0]
            elif revs:
                out["dataset_revisions"] = revs
        if acc.batches_counted > 0 or acc.input_tokens is not None:
            coverage_complete = bool(self.batches > 0 and acc.batches_counted == self.batches)
            out["batches_counted"] = acc.batches_counted
            out["coverage_complete"] = coverage_complete
            if not coverage_complete and self.batches > acc.batches_counted:
                out["uncounted_batches"] = self.batches - acc.batches_counted
            if acc.input_tokens is not None:
                out["input_tokens"] = acc.input_tokens
            if acc.pad_tokens is not None:
                out["pad_tokens"] = acc.pad_tokens
                out["non_pad_tokens"] = acc.non_pad_tokens
            if acc.batches_counted > 0:
                out["loss_tokens"] = acc.loss_tokens
                if acc.counted_pad_known:
                    counted_denom = acc.counted_non_pad_tokens if acc.counted_non_pad_tokens > 0 else None
                elif acc.counted_input_known:
                    counted_denom = acc.counted_input_tokens if acc.counted_input_tokens > 0 else None
                else:
                    counted_denom = None
                if counted_denom is not None and counted_denom > 0:
                    if coverage_complete:
                        out["loss_frac"] = acc.loss_tokens / counted_denom
                    else:
                        out["counted_loss_frac"] = acc.loss_tokens / counted_denom
                out["min_loss_tokens"] = acc.min_loss_tokens
                out["max_loss_tokens"] = acc.max_loss_tokens
                if acc.min_loss_frac is not None:
                    out["min_loss_frac"] = acc.min_loss_frac
                if acc.max_loss_frac is not None:
                    out["max_loss_frac"] = acc.max_loss_frac
                out["zero_loss_batches"] = acc.zero_loss_batches
                if acc.padding_only_batches > 0:
                    out["padding_only_batches"] = acc.padding_only_batches
                if acc.conventions:
                    out["label_convention"] = (
                        next(iter(acc.conventions)) if len(acc.conventions) == 1 else "mixed"
                    )
                if self._world_size is not None:
                    out["world_size"] = self._world_size
        microbatches, truncated = acc.retained_microbatches()
        if microbatches:
            out["microbatches"] = microbatches
            if truncated:
                out["microbatches_truncated"] = self.batches
        return out

    def record(self) -> dict[str, Any]:
        if not self._deferred_raw:
            return self._build_record(self._stats)
        by_device: dict[torch.device, list[tuple[int, str, torch.Tensor]]] = {}
        for mb, field, tensor in self.deferred_tensors():
            by_device.setdefault(tensor.device, []).append((mb, field, tensor))
        resolved: dict[tuple[int, str], int] = {}
        for entries in by_device.values():
            values = torch.stack([t.to(torch.int64).reshape(()) for _, _, t in entries]).cpu().tolist()
            for (mb, field, _), value in zip(entries, values):
                resolved[(mb, field)] = int(value)
        return self.finalize(resolved)


def batch_hash(*batches: Any) -> str | None:
    """The `batch_hash` a step that drew these batches (each a list of indices) records."""
    step = DataStep()
    for values in batches:
        step.add(values, {})
    return step.record().get("batch_hash")


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        return int(value)
    except (OverflowError, ValueError):  # infinity and NaN: no counter (AUDIT A-7)
        return None


def data_fields(
    *, epoch: Any = None, sampler_epoch: Any = None, shuffle: Any = None, data_rank: Any = None,
    shard: Any = None, offset: Any = None,
) -> dict[str, Any]:
    """The optional fields of a `data` record, as JSON values."""
    fields: dict[str, Any] = {
        "epoch": _int_or_none(epoch),
        "sampler_epoch": _int_or_none(sampler_epoch),
        "shuffle": bool(shuffle) if isinstance(shuffle, (bool, int)) else None,
        "data_rank": _int_or_none(data_rank),
        "offset": _int_or_none(offset),
    }
    if shard is not None:
        fields["shard"] = shard if isinstance(shard, (int, str)) and not isinstance(shard, bool) else str(shard)
    return fields


# --- the loader hook -------------------------------------------------------------------------


def _sampler_info(loader: Any) -> tuple[Any, Any, Any]:
    """The sampler holding the epoch, whether it shuffles (None: unknown), and its rank."""
    from torch.utils.data import DistributedSampler, RandomSampler, SequentialSampler

    # A loader built with a batch sampler may expose an unused SequentialSampler.
    # Follow the object that actually chooses indices, through Accelerate's shard and skip wrappers.
    sampler = getattr(loader, "sampler", None)
    batch_sampler = getattr(loader, "batch_sampler", None)
    seen: set[int] = set()
    while batch_sampler is not None and id(batch_sampler) not in seen:
        seen.add(id(batch_sampler))
        sampler = getattr(batch_sampler, "sampler", None)
        if sampler is None:
            sampler = batch_sampler
        batch_sampler = getattr(batch_sampler, "batch_sampler", None)
    if isinstance(sampler, DistributedSampler):
        return sampler, bool(sampler.shuffle), sampler.rank
    if isinstance(sampler, RandomSampler):
        return sampler, True, None
    if isinstance(sampler, SequentialSampler):
        return sampler, False, None
    return sampler, getattr(sampler, "shuffle", None), getattr(sampler, "rank", None)


# Index batches a watched pass may hold before they are noted. A DataLoader draws ahead only as
# far as its workers prefetch; a pass that draws further notes the rest of its batches as
# unknown rather than risk pairing a batch with another batch's indices.
_FIFO_LIMIT = 4096

_claim = threading.local()  # .target, .fifo: the pass being opened on this thread
_swap_lock = threading.Lock()
_swapped: dict[int, list[Any]] = {}  # id(target) -> [target, its own class, open windows]
_recording_classes: dict[type, type] = {}


class _Fifo:
    """One watched pass's index batches, in the order the sampler yielded them."""

    __slots__ = ("items", "lost")

    def __init__(self) -> None:
        self.items: collections.deque = collections.deque()
        self.lost = False


def _recorded(inner: Iterator[Any], fifo: _Fifo) -> Iterator[Any]:
    for item in inner:
        if not fifo.lost:
            if len(fifo.items) >= _FIFO_LIMIT:
                fifo.lost = True
                fifo.items.clear()
            else:
                fifo.items.append(item)
        yield item


def _plain_copy(obj: Any, base: type) -> Any:
    """`obj` as an instance of its own class `base`, for pickling and copying."""
    clone = object.__new__(base)
    if hasattr(obj, "__dict__"):
        clone.__dict__.update(obj.__dict__)
    for name in copyreg._slotnames(base):  # type: ignore[attr-defined]
        if hasattr(obj, name):
            object.__setattr__(clone, name, getattr(obj, name))
    return clone


def _recording_class(base: type) -> type:
    """A subclass of `base` whose `__iter__` records into the pass this thread is opening, if
    it is opening one on this very object, and is `base.__iter__` otherwise. No slots of its
    own, so an instance's class can be swapped to it and back; it pickles and copies as `base`."""
    cls = _recording_classes.get(base)
    if cls is not None:
        return cls

    def __iter__(self: Any) -> Iterator[Any]:
        # A plain function, not a generator: the pass is claimed when the iterator is made.
        inner = base.__iter__(self)
        if getattr(_claim, "target", None) is not self:
            return inner
        return _recorded(iter(inner), _claim.fifo)

    def __reduce_ex__(self: Any, protocol: Any) -> Any:
        reduced = _plain_copy(self, base).__reduce_ex__(protocol)
        # Pickle refuses `copyreg.__newobj__` whose class is not the pickled object's own;
        # `copyreg._reconstructor` makes the same `object.__new__(base)` without that check.
        if isinstance(reduced, tuple) and len(reduced) >= 2 and reduced[0] is copyreg.__newobj__ \
                and len(reduced[1]) == 1:
            reduced = (copyreg._reconstructor, (reduced[1][0], object, None), *reduced[2:])  # type: ignore[attr-defined]
        return reduced

    cls = type(base.__name__, (base,), {
        "__slots__": (), "__iter__": __iter__, "__reduce_ex__": __reduce_ex__, "__qualname__": base.__qualname__,
    })
    _recording_classes[base] = cls
    return cls


def _swap_in(target: Any) -> bool:
    """Give `target` its recording class for one window; False when its class cannot change."""
    with _swap_lock:
        entry = _swapped.get(id(target))
        if entry is not None and entry[0] is target:
            entry[2] += 1
            return True
        base = type(target)
        try:
            target.__class__ = _recording_class(base)
        except (TypeError, AttributeError):
            return False
        _swapped[id(target)] = [target, base, 1]
        return True


def _swap_out(target: Any) -> None:
    """End one window: when it was the last open one, `target` has its own class back."""
    with _swap_lock:
        entry = _swapped.get(id(target))
        if entry is None or entry[0] is not target:
            return
        entry[2] -= 1
        if entry[2] > 0:
            return
        del _swapped[id(target)]
        if type(target) is _recording_classes.get(entry[1]):
            try:
                target.__class__ = entry[1]
            except (TypeError, AttributeError):
                pass


def _report(message: str) -> None:
    """Say what went wrong without raising into training: a RuntimeWarning, and where warnings
    are turned into errors (`python -W error`), a line on stderr instead."""
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    except Exception:  # noqa: BLE001
        try:
            sys.stderr.write(f"{message}\n")
        except Exception:  # noqa: BLE001
            pass


class WatchedLoader:
    """Iterates a DataLoader and notes each batch with `session.data`. Every other attribute
    is the loader's. Made by `session.watch_loader(loader)`.

    The indices are read from the loader's batch sampler (or its sampler, with batching off)
    while one of this wrapper's passes draws them. The sampler's class is swapped for a
    recording subclass only while a pass is opened, from `iter()` to its first batch (Accelerate's
    loaders draw from the sampler only at the first `next()`), and the recording reaches only
    the pass being opened on that thread. At every other moment the sampler is its own class:
    it pickles, a pass over the unwrapped loader records nothing, and two wrappers of one loader,
    or two passes of one wrapper, each have their own queue. Once the session is closed the
    wrapper yields the loader's batches and notes nothing.
    """

    def __init__(
        self,
        session: Any,
        loader: Any,
        *,
        ids: Callable[[Any], Any] | None = None,
        epoch: int = 0,
        batch_stats: bool = False,
        batch_refs: bool = False,
        shift_labels: bool = True,
        ignore_index: int = -100,
        pad_token_id: int | None = None,
        dataset_revision: str | None = None,
        dataset_name: str | None = None,
    ) -> None:
        self._session = session
        self._loader = loader
        self._ids = ids
        self._epoch = epoch - 1  # incremented at the start of each pass
        self._warned = False
        self._batch_stats = bool(batch_stats)
        self._batch_refs = bool(batch_refs)
        self._shift_labels = bool(shift_labels)
        self._ignore_index = int(ignore_index)
        self._pad_token_id = pad_token_id
        self._dataset = (
            dataset_info(getattr(loader, "dataset", None), revision=dataset_revision, name=dataset_name)
            if (batch_stats or batch_refs or dataset_revision is not None or dataset_name is not None)
            else None
        )
        self._sampler, self._shuffle, self._data_rank = _sampler_info(loader)
        self._target: Any = None
        if ids is None and getattr(loader, "in_order", True) is not False:
            batch_sampler = getattr(loader, "batch_sampler", None)
            self._target = batch_sampler if batch_sampler is not None else getattr(loader, "sampler", None)
        self._indices = self._target is not None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)

    def __len__(self) -> int:
        return len(self._loader)

    def _session_closed(self) -> bool:
        return bool(getattr(self._session, "_closed", False))

    def __iter__(self) -> Iterator[Any]:
        self._epoch += 1
        if self._session_closed():
            yield from self._loader
            return
        fifo = _Fifo() if self._indices else None
        iterator, first, done = self._open(fifo)
        if done:
            return
        batch = first
        batch_index = 0
        while True:
            if not self._session_closed():
                try:
                    self._note(batch, fifo, batch_index)
                except Exception as error:  # noqa: BLE001 - bookkeeping never stops training
                    if not self._warned:
                        self._warned = True
                        _report(f"TensorQuill could not note a batch: {error!r}")
            yield batch
            batch_index += 1
            try:
                batch = next(iterator)
            except StopIteration:
                return

    def _open(self, fifo: _Fifo | None) -> tuple[Iterator[Any], Any, bool]:
        """Make the loader's iterator and take its first batch, recording into `fifo` the
        index batches the sampler yields to this pass. Returns (iterator, first batch, empty)."""
        target = self._target
        swapped = fifo is not None and _swap_in(target)
        previous = (getattr(_claim, "target", None), getattr(_claim, "fifo", None))
        if swapped:
            _claim.target, _claim.fifo = target, fifo
        elif fifo is not None:
            self._indices = False  # the sampler's class cannot change: no indices from now on
        try:
            iterator = iter(self._loader)
            try:
                return iterator, next(iterator), False
            except StopIteration:
                return iterator, None, True
        finally:
            if swapped:
                _claim.target, _claim.fifo = previous
                _swap_out(target)

    def _note(self, batch: Any, fifo: _Fifo | None, batch_index: int) -> None:
        if self._ids is not None:
            values = self._ids(batch)
        elif fifo is not None and fifo.items:
            values = fifo.items.popleft()
        else:
            values = None
        sampler = self._sampler
        kwargs: dict[str, Any] = {
            "epoch": self._epoch,
            "sampler_epoch": getattr(sampler, "epoch", None) if sampler is not None else None,
            "shuffle": self._shuffle,
            "data_rank": self._data_rank,
        }
        if self._batch_stats:
            kwargs["batch"] = batch
            kwargs["shift_labels"] = self._shift_labels
            kwargs["ignore_index"] = self._ignore_index
            kwargs["pad_token_id"] = self._pad_token_id
        if self._batch_refs:
            kwargs["batch_ref"] = True
            kwargs["batch_index"] = batch_index
        if self._dataset is not None:
            kwargs["dataset"] = self._dataset
        self._session.data(values, **kwargs)


# --- checkpoint manifests --------------------------------------------------------------------


def _number(value: Any) -> float | int | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    return value if isinstance(value, int) else float(value)


def _keys_hash(keys: Iterable[Any]) -> str:
    digest = hashlib.blake2b(digest_size=8)
    for key in sorted(str(k) for k in keys):
        digest.update(key.encode())
        digest.update(b"\x00")
    return digest.hexdigest()


def _optimizer_step(state: Mapping[Any, Any]) -> float | int | None:
    for entry in state.values():
        if isinstance(entry, Mapping) and "step" in entry:
            return _number(entry["step"])
    return None


RATES_KEPT = 64  # a scheduler's or an optimizer's learning rates kept in a manifest: one per parameter group
SIZES_KEPT = 64  # an optimizer's per-parameter state sizes kept in a manifest


def _state_sizes(state: Mapping[Any, Any]) -> list[int] | None:
    """The number of elements of each parameter's first state tensor, by the parameter's place in the optimizer (its
    own key order), at most `SIZES_KEPT`: the shapes an optimizer that loads this state must have (no value is read)."""
    sizes = []
    for _, entry in sorted(((k, v) for k, v in state.items() if isinstance(k, int)), key=lambda kv: kv[0])[:SIZES_KEPT]:
        tensor = next((v for v in entry.values() if isinstance(v, torch.Tensor) and v.dim() > 0), None) \
            if isinstance(entry, Mapping) else None
        if tensor is None:
            return None
        sizes.append(int(tensor.numel()))
    return sizes or None


def _rates(values: Any) -> list[float] | None:
    """A list of learning rates as plain numbers (a CPU tensor of one element read as its value, never a device
    tensor), or None when it is not one or holds more than `RATES_KEPT`."""
    if not isinstance(values, (list, tuple)) or not values or len(values) > RATES_KEPT:
        return None
    out = []
    for value in values:
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu" or value.numel() != 1:
                return None
            value = value.item()
        number = _number(value)
        if number is None:
            return None
        out.append(float(number))
    return out


def _extra_state_key(key: Any) -> bool:
    """A module's `get_extra_state` entry in its state dict (`<prefix>_extra_state`), any value."""
    return isinstance(key, str) and (key == "_extra_state" or key.endswith("._extra_state"))


def _model_tensors(value: Mapping[Any, Any]) -> int:
    """How many tensors a model state dict holds; 0 when `value` is not one: every entry a
    tensor or a module's extra state, at least one tensor."""
    tensors = 0
    for k, v in value.items():
        if isinstance(v, torch.Tensor):
            tensors += 1
        elif not _extra_state_key(k):
            return 0
    return tensors


# The names a checkpoint gives the entry that holds a model: the last word of its last dotted
# part is one of these (`model`, `ema_model`, `student_model`, `model_ema`, `teacher_net`), once
# a trailing `state`, `states` or `dict` is set aside (`model_state`, `model_state_dict`), or
# it is `state_dict` itself (Lightning's). The last word, since it says what the
# entry is: `model_cache` and `weights_cache` are caches.
_MODEL_WORDS = frozenset(("model", "models", "module", "modules", "net", "network", "ema", "weights"))
_STATE_WORDS = frozenset(("state", "states", "dict"))
# The last words that say an entry is a cache, which no key evidence overrides (lane Z6, L23):
# `kv_cache` with `layers.0.k`, `embedding_cache` with `emb_weight`, `model_cache`.
_CACHE_WORDS = frozenset(("cache", "caches"))
# The names PyTorch's own modules give their parameters and buffers (`Linear`, `Embedding` and
# the norms: `weight`, `bias`; `BatchNorm`: `running_*`, `num_batches_tracked`;
# `MultiheadAttention`: `in_proj_*`, `bias_k`, `bias_v`; pruning and weight norm: `*_orig`,
# `*_mask`, `weight_g`, `weight_v`; a rotary embedding's `inv_freq`). An RNN's are `weight_ih_l0`,
# `bias_hh_l0`, ...: a `weight_` or `bias_` prefix, or a `_weight` or `_bias` suffix, is one too.
_PARAMETER_NAMES = frozenset((
    "weight", "bias", "running_mean", "running_var", "num_batches_tracked", "in_proj_weight", "in_proj_bias",
    "bias_k", "bias_v", "weight_orig", "weight_mask", "bias_orig", "bias_mask", "weight_g", "weight_v", "inv_freq",
))
_WORD_BREAKS = re.compile(r"[^a-z0-9]+")


def _last_word(name: str) -> str | None:
    """The last word of `name` once a trailing `state`, `states` or `dict` is set aside; None
    when nothing is left. `state_dict` itself is "state_dict"."""
    words = [word for word in _WORD_BREAKS.split(name) if word]
    if words == ["state", "dict"]:
        return "state_dict"
    while words and words[-1] in _STATE_WORDS:
        words.pop()
    return words[-1] if words else None


def _names_a_model(name: str) -> bool:
    word = _last_word(name)
    return word == "state_dict" or word in _MODEL_WORDS


def _names_a_cache(name: str) -> bool:
    return _last_word(name) in _CACHE_WORDS


def _parameter_path(key: Any) -> bool:
    """A key a module's `state_dict()` writes: a dotted path (`layer.0.weight`, with DDP's
    `module.` or `torch.compile`'s `_orig_mod.` before it), a module's extra state, or a
    parameter or buffer of PyTorch's own modules."""
    if not isinstance(key, str):
        return False
    if "." in key.strip("."):
        return True
    return _extra_state_key(key) or key in _PARAMETER_NAMES or key.startswith(("weight_", "bias_")) or key.endswith(
        ("_weight", "_bias"))


def _model_state(name: str, value: Mapping[Any, Any]) -> int:
    """How many tensors `value` holds when it is a model's state dict, else 0 (lane Y6, XC9).

    A mapping of tensors is not a model by its shape alone: a cache of `cached_embedding`
    tensors has the same shape, and taken for the model it would say a resume restored a
    model it never held. So it is the model only when its entry's name says so (`name`, the
    last dotted part of its key, lowercased) or one of its keys is a parameter path, and never
    when its name says it is a cache (`kv_cache`, `model_cache`: lane Z6), whatever its keys.

    Known limits (L23): a model whose parameters have none of these names, stored under a key
    that names no model, is passed over: it is listed under `other`, and a resume from it
    reads the model as missing; a model kept under a cache's name is passed over likewise. A
    mapping of non-parameter tensors under any other name with a dotted or `*_weight` key, or
    under a model's name, is still taken for the model.
    """
    tensors = _model_tensors(value)
    if tensors and not _names_a_cache(name) and (_names_a_model(name) or any(_parameter_path(k) for k in value)):
        return tensors
    return 0


def _classify(key: str, value: Any) -> tuple[str, dict[str, Any]] | None:
    """The component a state-dict entry holds, with its identities; None when not known.

    A name is matched by its last dotted part, so a parameter path inside a model's state
    dict (`model.resampler.weight`) is never taken for a sampler or an RNG state."""
    name = key.rsplit(".", 1)[-1].lower()
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, Mapping) for v in value):
        found = [_classify(key, v) for v in value]
        kinds = {f[0] for f in found if f is not None}
        if len(kinds) == 1 and all(f is not None for f in found):
            kind = kinds.pop()
            first = dict(found[0][1])  # type: ignore[index]
            first["count"] = len(value)
            return kind, first
        return None
    if isinstance(value, Mapping):
        if "state" in value and "param_groups" in value:
            state = value["state"] if isinstance(value["state"], Mapping) else {}
            groups = value["param_groups"] if isinstance(value["param_groups"], (list, tuple)) else []
            identity: dict[str, Any] = {"entries": len(state), "param_groups": len(groups)}
            step = _optimizer_step(state)
            if step is not None:
                identity["step"] = step
            # Lane H1, round 3: each group's learning rate, saved at the instant the scheduler's `_last_lr` was, and the
            # number of parameters, by which the optimizer that loads it is told from another (a GAN's two).
            rates = _rates([group.get("lr") if isinstance(group, Mapping) else None for group in groups])
            if rates is not None:
                identity["lr"] = rates
            # Counted only where a group's params is a list or tuple: `len` of anything else may raise (lane H1, round 5).
            identity["params"] = sum(len(group["params"]) for group in groups
                                     if isinstance(group, Mapping) and isinstance(group.get("params"), (list, tuple)))
            sizes = _state_sizes(state)
            if sizes:
                identity["sizes"] = sizes
            return "optimizer", identity
        if "last_epoch" in value or "_last_lr" in value:  # a ChainedScheduler's state holds `_last_lr` alone
            identity = {"last_epoch": _number(value["last_epoch"])} if "last_epoch" in value else {}
            if "_step_count" in value:
                identity["step_count"] = _number(value["_step_count"])
            rates = _rates(value.get("_last_lr"))
            if rates is not None:
                identity["last_lr"] = rates
            return "scheduler", identity
        if "scale" in value and ("growth_factor" in value or "_growth_tracker" in value):
            return "scaler", {"scale": _number(value["scale"]), "growth_tracker": _number(value.get("_growth_tracker"))}
        if "rng" in name or "random" in name:
            return "rng", {}
        if any(word in name for word in _DATA_WORDS) or any(
            k in value for k in ("_num_yielded", "_sampler_iter_yielded", "samples_seen")
        ):
            return "data", {}
        tensors = _model_state(name, value)
        if tensors:
            return "model", {"tensors": tensors, "keys_hash": _keys_hash(value.keys())}
        return None
    if "rng" in name or "random" in name:
        return "rng", {}
    if any(word in name for word in _DATA_WORDS):
        return "data", {}
    return None


def checkpoint_manifest(state: Mapping[str, Any]) -> dict[str, Any]:
    """Which components a checkpoint's state dict holds, and cheap identities of each.

    Each top-level entry is recognised by its shape: an optimizer's `state` and
    `param_groups`, a scheduler's `last_epoch`, a GradScaler's `scale`, a model's mapping
    of tensors (with any module's `_extra_state` entries) when its name or its keys say it is a
    model's (`_model_state`: a cache of tensors is not); RNG states and a data position by
    the last dotted part of their names (`rng`, `random`;
    `dataloader`, `sampler`, `loops`, ...) or a StatefulDataLoader's keys. A mapping that is
    none of these is looked into once, so `{"training": {"optimizer": ...}}` is found too.
    Integer counters such as `step`, `global_step` and `epoch` are listed as `counters`.
    No tensor is read except one-element ones (an optimizer's step, a scaler's scale).
    """
    components: dict[str, dict[str, Any]] = {}
    counters: dict[str, int] = {}
    other: list[str] = []
    optimizers: list[dict[str, Any]] = []

    def visit(key: str, value: Any, depth: int) -> None:
        if key.lower() in _COUNTER_KEYS and _int_or_none(value) is not None:
            counters[key] = int(_int_or_none(value))  # type: ignore[arg-type]
            return
        found = _classify(key, value)
        if found is not None:
            kind, identity = found
            if kind == "optimizer" and isinstance(value, (list, tuple)):  # Lightning's `optimizer_states`
                optimizers.extend({**_classify(key, item)[1], "key": f"{key}.{i}"}  # type: ignore[index]
                                  for i, item in enumerate(value))
            elif kind == "optimizer":
                optimizers.append({**identity, "key": key})
            components.setdefault(kind, identity)
            components[kind].setdefault("keys", [])
            components[kind]["keys"].append(key)
            return
        if depth == 0 and isinstance(value, Mapping) and value:
            for child_key, child in value.items():
                visit(f"{key}.{child_key}", child, depth + 1)
            return
        other.append(key)

    for key, value in state.items():
        visit(str(key), value, 0)
    manifest: dict[str, Any] = {
        "components": {name: components[name] for name in COMPONENTS if name in components},
    }
    if counters:
        manifest["counters"] = counters
    if other:
        manifest["other"] = other[:_MAX_OTHER]
    if len(optimizers) > 1:
        # Each optimizer's identity in the order the checkpoint holds them (lane H1, round 3), where it holds more than
        # one: `components.optimizer` is the first's.
        manifest["optimizers"] = optimizers[:_MAX_OTHER]
    return manifest


TRAINER_STATE_MOST_BYTES = 1 << 20  # a trainer_state.json larger than this is not read


def trainer_global_step(folder: Any, names: Iterable[str]) -> int | None:
    """The `global_step` of a checkpoint folder's `trainer_state.json`, as the Hugging Face `Trainer` writes it (its
    count of optimizer steps done, which is the step a load of the folder resumes at), when it is a whole number of
    0 or more; None for a folder without the file, a file over `TRAINER_STATE_MOST_BYTES` or one that cannot be
    read, or a value that is no such number (a bool, a float, text). At a load only (lane H1, Dec 5, 2026)."""
    if "trainer_state.json" not in names:
        return None
    try:
        path = os.path.join(os.fspath(folder), "trainer_state.json")
        found = os.stat(path)
        if not stat.S_ISREG(found.st_mode) or found.st_size > TRAINER_STATE_MOST_BYTES:
            return None
        with open(path, "rb") as handle:
            state = _json_loads(handle.read(TRAINER_STATE_MOST_BYTES + 1).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return None
    step = state.get("global_step") if isinstance(state, Mapping) else None
    return step if type(step) is int and step >= 0 else None


def files_manifest(names: Iterable[str]) -> dict[str, Any]:
    """A manifest from the file names in a Hugging Face `Trainer` or Accelerate checkpoint folder."""
    components: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        lower = name.lower()
        kind = (
            "optimizer" if lower.startswith("optimizer") else
            "scheduler" if lower.startswith("scheduler") else
            "scaler" if lower.startswith("scaler") else
            "rng" if lower.startswith(("rng_state", "random_states")) else
            # The Trainer resumes its data from the step and epoch in trainer_state.json;
            # Accelerate saves its samplers' and loaders' states.
            "data" if lower == "trainer_state.json" or lower.startswith(("sampler", "dl_state_dict")) else
            "model" if lower.endswith((".safetensors", ".bin")) and ("model" in lower) else
            None
        )
        if kind is not None:
            components.setdefault(kind, {"files": []})["files"].append(name)
    return {"components": {name: components[name] for name in COMPONENTS if name in components}}


# --- a checkpoint's tensors against the model's (CHECKPOINT_TENSOR_CONTRACT.md) ----------------
#
# At a load only. The model is read from each module's own parameter and buffer tables, through
# `torch.nn.Module`'s own functions, never through `state_dict()`: a distributed wrapper's state
# export can gather from other ranks, and a state-dict hook may do anything. Only names, shapes,
# `requires_grad` and which names are one parameter are read; no tensor's values, so nothing waits
# on a device. The checkpoint's side is the names and shapes of the mapping already in memory.

NAMES_LISTED = 50  # a list's names in the manifest, sorted; `count` is the whole number
# A folder load whose tensors are not listed: no `.safetensors` weights, or (with `refused`) their
# headers refused (`safetensors_listing`).
FOLDER_TENSORS = {"state": "unavailable", "why": "folder"}
_WRAPPERS = ("module.", "_orig_mod.")  # DDP's and `torch.compile`'s, removed from every name on both sides
# A key is conventional when its last word (a trailing `state`, `states` or `dict` set aside) is one
# of these, or it is `state_dict`, and none of its words names an averaged copy.
_CONVENTIONAL_WORDS = frozenset(("model", "net", "module", "network", "weights"))
_AVERAGED_WORDS = frozenset(("ema", "swa", "shadow", "avg", "average", "averaged"))
# The functions of `torch.nn.Module` the walk below calls, and the ones the contract names: a module
# that replaces any of them with its own is not read (`model_not_readable`).
_WALK = ("named_parameters", "named_buffers", "named_modules", "named_children")


class _NotReadable(Exception):
    """The model cannot be read by the local path: a module replaces PyTorch's own walk."""


def _strip_wrappers(name: str) -> str:
    while True:
        for wrapper in _WRAPPERS:
            if name.startswith(wrapper):
                name = name[len(wrapper):]
                break
        else:
            return name


def _replaces_walk(module: Any) -> bool:
    own = vars(module)
    cls = type(module)
    return any(name in own or getattr(cls, name, None) is not getattr(torch.nn.Module, name) for name in _WALK)


def _read_model(model: Any) -> list[tuple[str, list[int], str, int | None]]:
    """The model's tensors as `state_dict()` would name them, without calling it: `(name, shape,
    kind, identity)`, kind "p" a trainable parameter, "f" a frozen one, "b" a saved buffer; the
    identity (`id`) of a parameter tells two names that are one parameter.

    Each module is checked before anything of it is called. Its parameters and buffers are read
    with `torch.nn.Module.named_parameters` and `named_buffers`, not recursing, duplicates kept (as
    `state_dict()` writes a tied weight under each name); a buffer named in the module's
    `_non_persistent_buffers_set` is left out. A module that has buffers and not that set is not
    read (`model_not_readable`): which of its buffers are saved cannot be told. Its children are
    read from its own `_modules` table, as `state_dict()` walks them, so a module held twice by one
    parent is named twice (`named_children` would name it once)."""
    if not isinstance(model, torch.nn.Module):
        raise _NotReadable
    out: list[tuple[str, list[int], str, int | None]] = []
    on_path: set[int] = set()

    def walk(prefix: str, module: Any) -> None:
        if _replaces_walk(module):
            raise _NotReadable
        own = vars(module)
        children = own.get("_modules")
        if not isinstance(children, dict):
            raise _NotReadable
        on_path.add(id(module))
        for name, parameter in torch.nn.Module.named_parameters(module, recurse=False, remove_duplicate=False):
            out.append((prefix + name, list(parameter.shape), "p" if parameter.requires_grad else "f", id(parameter)))
        buffers = list(torch.nn.Module.named_buffers(module, recurse=False, remove_duplicate=False))
        not_saved = own.get("_non_persistent_buffers_set")
        if buffers and not isinstance(not_saved, (set, frozenset)):
            raise _NotReadable
        for name, buffer in buffers:
            if name not in not_saved:
                out.append((prefix + name, list(buffer.shape), "b", None))
        for name, child in list(children.items()):
            if child is not None and id(child) not in on_path:  # a module that holds itself: state_dict() would not end
                walk(f"{prefix}{name}.", child)
        on_path.discard(id(module))

    walk("", model)
    return out


def _entry_shapes(value: Any, *, loose: bool = False) -> dict[str, list[int]] | None:
    """`{key: shape}` of a mapping that holds a model's tensors under string keys: every entry a
    tensor or a module's extra state, at least one tensor. None when it is not one. `loose` (the
    entry the loader named) takes the tensors under string keys and passes over the rest."""
    if not isinstance(value, Mapping):
        return None
    shapes: dict[str, list[int]] = {}
    for key, item in value.items():
        if isinstance(item, torch.Tensor) and isinstance(key, str):
            shapes[key] = list(item.shape)
        elif not loose and not _extra_state_key(key):
            return None
    return shapes or (None if not loose else {})


def _not_looked_at(key: str, value: Any) -> bool:
    found = _classify(key, value) if isinstance(value, Mapping) else None
    return found is not None and found[0] in ("optimizer", "scheduler", "scaler")


def _entries(state: Mapping[Any, Any]) -> list[tuple[str | None, Mapping[Any, Any], dict[str, list[int]]]]:
    """Every mapping of tensors in the checkpoint, at the top level or one level down (`outer.inner`),
    or the checkpoint itself when its tensors sit directly in it (key None). An optimizer's, a
    scheduler's or a scaler's state is not looked at."""
    own = _entry_shapes(state)
    if own is not None:
        return [(None, state, own)]
    found: list[tuple[str | None, Mapping[Any, Any], dict[str, list[int]]]] = []
    for key, value in state.items():
        key = str(key)
        if not isinstance(value, Mapping) or _not_looked_at(key, value):
            continue
        shapes = _entry_shapes(value)
        if shapes is not None:
            found.append((key, value, shapes))
            continue
        for child_key, child in value.items():
            inner = f"{key}.{child_key}"
            if isinstance(child, Mapping) and not _not_looked_at(inner, child):
                shapes = _entry_shapes(child)
                if shapes is not None:
                    found.append((inner, child, shapes))
    return found


def _conventional(key: str | None) -> bool:
    """A key that names a model and no averaged copy: `model`, `state_dict`, `net`, `module`,
    `network`, `weights`, by the last word of its last dotted part; not `ema`, `model_ema`,
    `swa_model`, `shadow`, `avg_net`."""
    if key is None:
        return False
    name = key.rsplit(".", 1)[-1].lower()
    if any(word in _AVERAGED_WORDS for word in _WORD_BREAKS.split(name)):
        return False
    word = _last_word(name)
    return word == "state_dict" or word in _CONVENTIONAL_WORDS


def _leading_paths(name: str) -> Iterator[str]:
    start = name.find(".")
    while 0 < start < len(name) - 1:
        yield name[:start + 1]
        start = name.find(".", start + 1)


def _passes(matched: int, entry_names: int, model_names: int) -> bool:
    """The filter: at least half of the entry's names are the model's, or at least half of the
    model's names are in the entry (and at least one name is shared)."""
    return matched > 0 and (2 * matched >= entry_names or 2 * matched >= model_names)


def _stripped(names: Iterable[str], path: str) -> set[str]:
    return {name[len(path):] if name.startswith(path) else name for name in names}


class _Match:
    """One entry set against the model: its names made comparable, and how many both hold."""

    def __init__(self, key: str | None, mapping: Mapping[Any, Any], shapes: dict[str, list[int]],
                 model: dict[str, tuple[list[int], str, int | None]]) -> None:
        self.key, self.mapping, self.shapes = key, mapping, shapes
        # The side on which two names became one when made comparable ("checkpoint" or "model"):
        # such a match is never compared, since which of the two a name stands for cannot be told.
        self.collides: str | None = None
        self.entry = {}  # comparable name -> the entry's own key
        for raw in shapes:
            self.entry.setdefault(_strip_wrappers(raw), raw)
        if len(self.entry) < len(shapes):
            self.collides = "checkpoint"
        self.model = {name: name for name in model}  # comparable name -> the model's name
        self.prefix: dict[str, str] | None = None
        self.matched = sum(name in self.model for name in self.entry)
        if not self.passes():
            self._try_prefix()

    def passes(self) -> bool:
        return _passes(self.matched, len(self.entry), len(self.model))

    def _try_prefix(self) -> None:
        """One leading dotted path removed from one side, the one that leaves the most names in
        common, kept when the entry then passes. Scored in one pass over each name's paths (an
        upper bound: two names can become one), then counted exactly from the best down."""
        entry, model = set(self.entry), set(self.model)
        bound: collections.Counter[tuple[int, int, str]] = collections.Counter()
        for side, names, other in ((0, entry, model), (1, model, entry)):
            for name in names:
                for path in _leading_paths(name):
                    bound[(side, len(path), path)] += (name[len(path):] in other) - (name in other)
        best: tuple[int, tuple[int, int, str]] | None = None
        for (side, length, path), gain in sorted(bound.items(), key=lambda kv: (-kv[1], kv[0])):
            # A removal that adds no name in common cannot make a failing entry pass, and one whose
            # bound is no more than the best counted cannot beat it (ties keep the first in order).
            if gain <= 0 or (best is not None and self.matched + gain <= best[0]):
                break
            exact = len((_stripped(entry, path) & model) if side == 0 else (_stripped(model, path) & entry))
            if best is None or exact > best[0]:
                best = (exact, (side, length, path))
        if best is None or not _passes(best[0], len(self.entry), len(self.model)):
            return
        side, _, path = best[1]
        if side == 0:
            before = len(self.entry)
            self.entry = {}
            for raw in self.shapes:
                name = _strip_wrappers(raw)
                self.entry.setdefault(name[len(path):] if name.startswith(path) else name, raw)
            if len(self.entry) < before:
                self.collides = "checkpoint"
        else:
            self.model = {}
            for name in model:
                self.model.setdefault(name[len(path):] if name.startswith(path) else name, name)
            if len(self.model) < len(model):
                self.collides = "model"
        self.matched = sum(name in self.model for name in self.entry)
        self.prefix = {"side": "checkpoint" if side == 0 else "model", "removed": path}

    def closest(self) -> dict[str, Any]:
        return {"entry": self.key, "checkpoint": len(self.shapes), "matched": self.matched}


def _holds_half(match: _Match, model: dict[str, tuple[list[int], str, int | None]]) -> bool:
    """Whether an inferred entry (rules 2 and 4) holds at least half of the model's names: a share,
    not a count, with a name that is the same parameter as a name the entry holds counted as held."""
    held = {match.model[name] for name in match.entry if name in match.model}
    identities = {model[name][2] for name in held if model[name][1] != "b"}
    tied = sum(1 for name, (_, kind, identity) in model.items()
               if name not in held and kind != "b" and identity in identities)
    return 2 * (len(held) + tied) >= len(model)


def _listed(names: Iterable[str]) -> dict[str, Any]:
    found = sorted(names)
    return {"count": len(found), "names": found[:NAMES_LISTED]}


def _compared(match: _Match, by: str, model: dict[str, tuple[list[int], str, int | None]]) -> dict[str, Any]:
    held = {match.model[name] for name in match.entry if name in match.model}  # the model's names the entry holds
    held_parameters = {model[name][2] for name in held if model[name][1] != "b"}
    lists: dict[str, list[str]] = {key: [] for key in (
        "missing", "missing_frozen", "missing_buffers", "unexpected", "shape_differs", "tied")}
    shapes: dict[str, dict[str, list[int]]] = {}
    by_model_name = {model_name: comparable for comparable, model_name in match.model.items()}
    for name, (shape, kind, identity) in model.items():
        if name in held:
            theirs = match.shapes[match.entry[by_model_name[name]]]
            if theirs != shape:
                lists["shape_differs"].append(name)
                shapes[name] = {"model": shape, "checkpoint": theirs}
        elif kind != "b" and identity in held_parameters:
            lists["tied"].append(name)
        else:
            lists[{"p": "missing", "f": "missing_frozen", "b": "missing_buffers"}[kind]].append(name)
    lists["unexpected"] = [raw for name, raw in match.entry.items() if name not in match.model]
    out: dict[str, Any] = {
        "state": "compared", "entry": match.key, "by": by, "model": len(model),
        "trainable": sum(kind == "p" for _, kind, _ in model.values()),
        "checkpoint": len(match.shapes), "matched": match.matched,
    }
    for key, names in lists.items():
        if names:
            out[key] = _listed(names)
    if "shape_differs" in out:
        out["shape_differs"]["shapes"] = {name: shapes[name] for name in out["shape_differs"]["names"]}
    if match.prefix is not None:
        out["prefix"] = match.prefix
    return out


def _key_of(state: Mapping[Any, Any], mapping: Mapping[Any, Any]) -> str | None:
    """The key under which `state` holds `mapping` itself (by identity), at the top level or one
    level down as `outer.inner`; None for the checkpoint itself, or a mapping it does not hold."""
    for key, value in state.items():
        if value is mapping:
            return str(key)
    for key, value in state.items():
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                if child is mapping:
                    return f"{key}.{child_key}"
    return None


def _unavailable(why: str, **more: Any) -> dict[str, Any]:
    return {"state": "unavailable", "why": why, **more}


def _model_table(model: Any) -> tuple[dict[str, tuple[list[int], str, int | None]], dict[str, Any] | None]:
    """The model's tensors by comparable name (wrappers removed), `{name: (shape, kind, identity)}`,
    and None; or nothing and the `unavailable` object, when the model cannot be read
    (`model_not_readable`) or two of its names become one once a wrapper is removed (`ambiguous`,
    `collides: "model"`)."""
    try:
        rows = _read_model(model)
    except _NotReadable:
        return {}, _unavailable("model_not_readable")
    names: dict[str, tuple[list[int], str, int | None]] = {}
    for name, shape, kind, identity in rows:
        names.setdefault(_strip_wrappers(name), (shape, kind, identity))
    if len(names) < len(rows):  # two of the model's names are one once a wrapper is removed
        return {}, _unavailable("ambiguous", collides="model")
    return names, None


def _peft_model(model: Any) -> Any:
    """The `peft` model inside `DataParallel`, DDP (`module`) or `torch.compile` (`_orig_mod`), or the model itself."""
    for _ in range(4):
        inner = next((vars(model).get("_modules", {}).get(name) for name in ("module", "_orig_mod")
                      if isinstance(vars(model).get("_modules", {}).get(name), torch.nn.Module)), None)
        if inner is None or getattr(model, "peft_config", None) is not None:
            break
        model = inner
    return model


def _peft_adapters(model: Any) -> tuple[str | None, list[str], Mapping[str, Any]]:
    """A `peft` model's active adapter (its `active_adapter` when it is one of its `peft_config`'s names, else the one
    name there is), every adapter's name, and `peft_config`; `(None, [], {})` for another model. Two attributes are
    read, `peft_config` and `active_adapter`; `peft` is never imported, and a read that raises is no adapter."""
    try:
        model = _peft_model(model)
        config = getattr(model, "peft_config", None)
        if not isinstance(config, Mapping) or not config:
            return None, [], {}
        names = [name for name in config if isinstance(name, str)]
        active = getattr(model, "active_adapter", None)
        if isinstance(active, (list, tuple)) and active:
            active = active[0]
        if not (isinstance(active, str) and active in config):
            active = names[0] if len(names) == 1 else None
        return active, names, config
    except Exception:  # noqa: BLE001  an attribute that raises says nothing
        return None, [], {}


def _peft_adapter(model: Any) -> str | None:
    """The active adapter's name of a `peft` model (`_peft_adapters`), or None."""
    return _peft_adapters(model)[0]


def _saved_name(name: str, adapter: str) -> str | None:
    """A model's tensor name as `peft` saves it for `adapter` (`get_peft_model_state_dict`, which `save_pretrained`
    writes), or None for a tensor that is not the adapter's: the adapter's name taken out where peft's own
    `_remove_adapter_name_from_state_dict_key` takes it out (the last part, or the one before it), and a
    `ModulesToSaveWrapper`'s `modules_to_save.<adapter>.` (its `adapter_state_dict_load_map`)."""
    wrapped = f".modules_to_save.{adapter}."
    if wrapped in name:
        return name.replace(wrapped, ".", 1)
    parts = name.split(".")
    if parts[-3:] == ["lora_magnitude_vector", adapter, "weight"]:
        # DoRA's magnitude: peft 0.22.0 saves it as `...lora_magnitude_vector` (`LoraModel._get_adapter_state_dict`
        # takes `.weight` off), lane H1, round 3.
        return ".".join(parts[:-2])
    if len(parts) >= 2 and parts[-1] == adapter:
        return ".".join(parts[:-1])
    if len(parts) >= 3 and parts[-2] == adapter:
        return ".".join(parts[:-2] + parts[-1:])
    return None


def _peft_table(model: Any, names: dict[str, tuple[list[int], str, int | None]], adapter: str | None = None
                ) -> tuple[str, dict[str, tuple[list[int], str, int | None]], dict[str, str]] | None:
    """For a `peft` model: an adapter's name (the active one unless `adapter` names another), its tensors by the names
    peft saves them under, and those names back to the model's (lane H1, round 2, Dec 5, 2026; peft 0.22.0 read). The
    frozen base weights and any other adapter's tensors are left out: an adapter's checkpoint holds its own tensors
    alone, by design, and two adapters' would fold onto one name. None for another model, or one whose names fold."""
    adapter = adapter if adapter is not None else _peft_adapter(model)
    if adapter is None:
        return None
    table: dict[str, tuple[list[int], str, int | None]] = {}
    back: dict[str, str] = {}
    for name, row in names.items():
        saved = _saved_name(name, adapter)
        if saved is None:
            continue
        if saved in table:
            return None
        table[saved], back[saved] = row, name
    return (adapter, table, back) if table else None


def _named_back(tensors: dict[str, Any], back: Mapping[str, str], adapter: str) -> dict[str, Any]:
    """A comparison made against an adapter's saved names, its lists of the model's tensors named by the model's own
    names again (`unexpected` is the checkpoint's), with `adapter` naming the adapter compared."""
    out = {**tensors, "adapter": adapter}
    for key in ("missing", "missing_frozen", "missing_buffers", "shape_differs", "tied"):
        listed = out.get(key)
        if isinstance(listed, Mapping):
            renamed = {**listed, "names": sorted(back.get(name, name) for name in listed.get("names", ()))}
            if isinstance(listed.get("shapes"), Mapping):
                renamed["shapes"] = {back.get(name, name): shape for name, shape in listed["shapes"].items()}
            out[key] = renamed
    return out


def _whole(tensors: Mapping[str, Any]) -> bool:
    return tensors.get("state") == "compared" and "missing" not in tensors and "shape_differs" not in tensors


def _as_adapter(model: Any, names: dict[str, tuple[list[int], str, int | None]], found: dict[str, Any],
                compare: Callable[[dict[str, tuple[list[int], str, int | None]]], tuple[dict[str, Any], Any]]
                ) -> tuple[dict[str, Any], Any] | None:
    """For a comparison of a `peft` model that was not made against its own names: the same, against its active
    adapter's saved names (`_peft_table`), when that one is made; else None, and the first stands. Where the active
    adapter's comparison leaves a tensor missing or of another shape and another adapter of the model holds the
    checkpoint whole, the checkpoint is that adapter's (`adapter`, with `adapters_active` and
    `adapter_not_active`, lane H1 round 3): it was not the adapter being trained. No value is read."""
    if found.get("state") == "compared":
        return None
    active, adapters, _ = _peft_adapters(model)
    tried: tuple[dict[str, Any], Any] | None = None
    for adapter in ([active] if active else []) + [a for a in adapters if a != active]:
        peft = _peft_table(model, names, adapter)
        if peft is None:
            continue
        _, table, back = peft
        tensors, match = compare(table)
        if tensors.get("state") != "compared":
            continue
        named = _named_back(tensors, back, adapter)
        if active:
            named["adapters_active"] = [active]
        if adapter == active and (_whole(named) or len(adapters) == 1):
            other = _storage_adapter(model, match, adapters, active)
            if other is not None:
                return {**named, "adapter": other, "adapter_not_active": True}, match
            return named, match
        if adapter != active and _whole(named):
            return {**named, "adapter_not_active": True}, match
        tried = tried or (named, match)
    return tried


def _storage_adapter(model: Any, match: Any, adapters: list[str], active: str) -> str | None:
    """The adapter whose own parameters a checkpoint dict's tensors are views of, by storage (data pointers; no value
    read), when it is another than the active one: `get_peft_model_state_dict(model, adapter_name=...)` with no copy
    gives such a dict, whose names and shapes are those of any adapter of one configuration (lane H1, round 3). A copy
    has storage of its own and is not told this way. The model's parameters are read through `torch.nn.Module`'s own
    walk, as the comparison reads them."""
    mapping = getattr(match, "mapping", None)
    if not isinstance(mapping, Mapping) or len(adapters) < 2:
        return None
    try:  # a sparse tensor has no data pointer (AUDIT B-18)
        pointers = {t.data_ptr() for t in mapping.values() if isinstance(t, torch.Tensor) and t.numel() > 0}
        if not pointers:
            return None
        rows = torch.nn.Module.named_parameters(_peft_model(model), remove_duplicate=False)
        owners = {p.data_ptr(): name for name, p in rows if p.numel() > 0}
    except Exception:  # noqa: BLE001  a model that cannot be walked says nothing
        return None
    for adapter in adapters:
        if adapter == active:
            continue
        own = {ptr for ptr, name in owners.items() if f".{adapter}." in f".{name}."}
        # Some tensor is this adapter's storage, and none is another parameter's.
        if pointers & own and not pointers & (set(owners) - own):
            return adapter
    return None


ADAPTER_CONFIG_KEYS = ("peft_type", "r", "lora_alpha", "target_modules", "use_dora", "use_rslora", "modules_to_save",
                       "rank_pattern", "alpha_pattern", "bias", "layers_to_transform", "task_type")


def _config_value(value: Any) -> Any:
    """A configuration value as JSON holds it: an enum's value, a set as a sorted list, a list of strings sorted."""
    value = getattr(value, "value", value)
    if isinstance(value, (set, frozenset, tuple, list)):
        items = [getattr(v, "value", v) for v in value]
        return sorted(items, key=str) if all(isinstance(v, str) for v in items) else list(items)
    if isinstance(value, Mapping):
        return {str(k): _config_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    return value


def adapter_config_identity(folder: Any, model: Any, adapter: str) -> dict[str, Any] | None:
    """The folder's `adapter_config.json` (at most 1 MiB) against the live configuration of `adapter` (lane H1, round
    3): `hash`, a SHA-256 of the keys that change what a load gives (`ADAPTER_CONFIG_KEYS`, and the base model's
    name as its own hash, never the name, which can hold a local path), and `differs`, the keys whose values differ
    (not the base model's name, which one base can have two of).
    `inference_mode`, `auto_mapping` and `peft_version` are left out: they differ between a saved and a live
    configuration that load the same (peft 0.22.0 read). None where the file is absent or unreadable."""
    try:
        path = os.path.join(os.fspath(folder), "adapter_config.json")
        found = os.stat(path)
        if not stat.S_ISREG(found.st_mode) or found.st_size > (1 << 20):
            return None
        with open(path, "rb") as handle:
            saved = _json_loads(handle.read((1 << 20) + 1).decode("utf-8"))
        if not isinstance(saved, Mapping):
            return None
        live = _peft_adapters(model)[2].get(adapter)
        if live is None:
            return None
        digest = lambda v: hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:16]  # noqa: E731
        theirs = {k: _config_value(saved.get(k)) for k in ADAPTER_CONFIG_KEYS}
        ours = {k: _config_value(getattr(live, k, None)) for k in ADAPTER_CONFIG_KEYS}
        theirs["base_model"], ours["base_model"] = digest(saved.get("base_model_name_or_path")), digest(
            getattr(live, "base_model_name_or_path", None))
        # The base model's name is kept in the hash and not compared: one base is named by a hub name in one place and a
        # local path in another.
        differs = sorted(k for k in theirs if k != "base_model" and json.dumps(theirs[k], sort_keys=True, default=str)
                         != json.dumps(ours[k], sort_keys=True, default=str))
        return {"hash": digest(json.dumps(theirs, sort_keys=True, default=str)), "differs": differs}
    except Exception:  # noqa: BLE001  nothing here may stop the training
        return None


def _compared_or_collides(match: _Match, by: str, names: dict[str, tuple[list[int], str, int | None]]
                          ) -> tuple[dict[str, Any], _Match | None]:
    """A comparison, unless two names became one on either side: then which name a tensor stands
    for cannot be told, and nothing is said of the model's entry."""
    if match.collides is not None:
        return _unavailable("ambiguous", collides=match.collides, closest=match.closest()), None
    return _compared(match, by, names), match


def _by_rules(matches: list[_Match], names: dict[str, tuple[list[int], str, int | None]],
              conventional: Callable[[str | None], bool] | None = None) -> tuple[dict[str, Any], _Match | None]:
    """Rules 2 to 6 of the contract's section 2 over the entries looked at. `conventional` says
    whether an entry's key names a model (`_conventional` by default; a folder's file names are
    read by their stem)."""
    conventional = conventional or _conventional
    passing = [m for m in matches if m.passes()]
    named = [m for m in passing if conventional(m.key)]
    if len(named) == 1:  # rule 2: the key says which entry is looked at, its names whether it is compared
        match = named[0]
        if _holds_half(match, names):
            return _compared_or_collides(match, "name", names)
        return _unavailable("weak_match", closest=match.closest()), None
    if len(named) > 1:  # rule 3
        return _unavailable("ambiguous", candidates=sorted(str(m.key) for m in named)), None
    if len(passing) == 1:  # rule 4
        match = passing[0]
        if _holds_half(match, names):
            return _compared_or_collides(match, "names", names)
        return _unavailable("weak_match", closest=match.closest()), None
    if len(passing) > 1:  # rule 5
        return _unavailable("ambiguous", candidates=sorted(str(m.key) for m in passing)), None
    # Rule 6: no entry passes. The closest is the one that shares the most names, when one shares any.
    sharing = sorted((m for m in matches if m.matched > 0), key=lambda m: (-m.matched, str(m.key)))
    return (_unavailable("not_identified", closest=sharing[0].closest()) if sharing
            else _unavailable("not_identified")), None


def tensor_coverage(
    state: Mapping[Any, Any], model: Any, *, model_state: Any = None
) -> tuple[dict[str, Any], _Match | None]:
    """The load manifest's `tensors` object (CHECKPOINT_TENSOR_CONTRACT.md, sections 1 to 3), and
    the entry it names as the model's (compared, or the loader's entry whose names differ). May
    raise; `load_manifest` turns a raise into `error`."""
    names, unavailable = _model_table(model)
    if unavailable is not None:
        return unavailable, None

    def compare(table: dict[str, tuple[list[int], str, int | None]]) -> tuple[dict[str, Any], _Match | None]:
        # Rule 1: the loader named the entry (`model_state=`, the Lightning adapter): the very mapping
        # given to `load_state_dict`, found among the entries by identity.
        if isinstance(model_state, Mapping):
            match = _Match(_key_of(state, model_state), model_state, _entry_shapes(model_state, loose=True) or {}, table)
            if match.passes():
                return _compared_or_collides(match, "loader", table)
            return _unavailable("names_differ", closest=match.closest()), match
        return _by_rules([_Match(key, mapping, shapes, table) for key, mapping, shapes in _entries(state)], table)

    found = compare(names)
    # A `peft` adapter's own checkpoint names its tensors without the adapter's name: compared against those.
    return _as_adapter(model, names, found[0], compare) or found


def _with_model_entry(manifest: dict[str, Any], tensors: Mapping[str, Any], match: _Match | None) -> dict[str, Any]:
    """`components.model` at a load (section 2): the entry compared, or the loader's entry whose
    names differ; absent when no entry is the model's; otherwise today's."""
    components = dict(manifest["components"])
    other = list(manifest.get("other", ()))
    today = components.get("model")
    today_keys = list(today.get("keys", ())) if isinstance(today, Mapping) else []
    if match is not None:
        own = set(map(str, match.mapping)) if match.key is None else {match.key}
        components["model"] = {
            "tensors": sum(isinstance(v, torch.Tensor) for v in match.mapping.values()),
            "keys_hash": _keys_hash(match.mapping.keys()),
            "keys": ([] if match.key is None else [match.key]) + [k for k in today_keys if k != match.key],
        }
        other = [k for k in other if k not in own]
    elif tensors.get("why") == "not_identified" and today is not None:
        del components["model"]
        other = (other + [k for k in today_keys if k not in other])[:_MAX_OTHER]
    out = {**manifest, "components": {name: components[name] for name in COMPONENTS if name in components}}
    if other:
        out["other"] = other
    else:
        out.pop("other", None)
    return out


def load_manifest(state: Mapping[str, Any], model: Any, *, model_state: Any = None) -> dict[str, Any]:
    """`checkpoint_manifest(state)` for a load, compared with `model`: with `tensors`, and
    `components.model` as section 2 of CHECKPOINT_TENSOR_CONTRACT.md says. Never raises from the
    comparison: the manifest is then today's with `{"state": "unavailable", "why": "error"}`."""
    manifest = checkpoint_manifest(state)
    try:
        tensors, match = tensor_coverage(state, model, model_state=model_state)
        out = _with_model_entry(manifest, tensors, match)
    except Exception:  # noqa: BLE001  nothing here may stop the training
        return {**manifest, "tensors": _unavailable("error")}
    out["tensors"] = tensors
    return out


# --- a checkpoint folder's tensors, from its `.safetensors` headers ------------------------------
#
# A folder load (`checkpoint_files`, as the Hugging Face `Trainer` and Accelerate's `save_state`
# write) holds the model's weights in `.safetensors` files: `model.safetensors`, Accelerate's
# `model_1.safetensors` for a second prepared model, or `save_pretrained`'s shards
# `model-0000k-of-0000n.safetensors` listed by `model.safetensors.index.json` (its `weight_map`,
# tensor name -> shard file). A `.safetensors` file starts with N, an unsigned little-endian 64-bit
# integer, then N bytes of UTF-8 JSON: `{name: {"dtype", "shape", "data_offsets"}}`, with
# `__metadata__`, which is not a tensor; the tensors' bytes follow. Only those 8 + N bytes are read,
# with plain reads, the `safetensors` package not imported: no tensor byte, so no tensor's data is
# needed or checked (`data_offsets` are not read). Pickled weights (`.bin`, `.pt`) are never opened.
# Anything that cannot be trusted is refused, never raised: the load then reads as a folder always
# has (`why: "folder"`), with `refused`, the reason, and `file`.

SAFETENSORS_HEADER_CAP = 100_000_000  # the format's own cap on N: `safetensors` refuses a larger one
FOLDER_FILES_READ = 1024  # index and weight files read at one load; a folder with more is refused
# Header bytes read at one load, every file's N and each index's size together. The format allows
# 100 MB per file; read on the training thread at a load, a folder's JSON is bounded much lower.
# The largest real headers are a few MB (a model of ~100k tensors).
FOLDER_HEADER_BYTES = 32 * 1024 * 1024
_INDEX_SUFFIX = ".safetensors.index.json"
_WEIGHTS_SUFFIX = ".safetensors"
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


class _Refused(Exception):
    """A folder whose tensors cannot be listed: `reason`, the file it was found in, and more."""

    def __init__(self, reason: str, file: str | None = None, **more: Any) -> None:
        super().__init__(reason)
        self.reason, self.file, self.more = reason, file, more

    def record(self) -> dict[str, Any]:
        return {**FOLDER_TENSORS, "refused": self.reason, **({"file": self.file} if self.file else {}), **self.more}


def _read_file_start(folder: str, name: str, budget: list[int], *, header: bool) -> bytes:
    """A regular file's header (`header`: N, then N bytes) or its whole content (an index), charged
    to `budget`. Checked with `stat` before it is opened, so a named pipe or a device is never
    opened: opening a pipe waits for a writer."""
    path = os.path.join(folder, name)
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise _Refused("unreadable", name)
        fd = os.open(path, _READ_FLAGS)
    except OSError:
        raise _Refused("unreadable", name) from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _Refused("unreadable", name)
        if header:
            start = _read_exactly(fd, 8, name)
            if len(start) < 8:
                raise _Refused("short_file", name)
            length = int.from_bytes(start, "little")
            if length > SAFETENSORS_HEADER_CAP:
                raise _Refused("header_too_large", name)
            if length > info.st_size - 8:
                raise _Refused("header_past_end", name)
        else:
            length = info.st_size
        if length > budget[0]:
            raise _Refused("too_many_header_bytes", name)
        budget[0] -= length
        raw = _read_exactly(fd, length, name)
        if len(raw) < length:  # the file shrank while it was read
            raise _Refused("header_past_end" if header else "unreadable", name)
        return raw
    finally:
        os.close(fd)


def _read_exactly(fd: int, n: int, name: str) -> bytes:
    chunks: list[bytes] = []
    left = n
    try:
        while left > 0:
            chunk = os.read(fd, min(left, 1 << 24))
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
    except OSError:
        raise _Refused("unreadable", name) from None
    return b"".join(chunks)


def _json_object(raw: bytes, name: str) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _Refused("not_utf8", name) from None
    try:
        found = _json_loads(text)
    except (ValueError, RecursionError):
        raise _Refused("not_json", name) from None
    if not isinstance(found, dict):
        raise _Refused("not_an_object", name)
    return found


def _header_shapes(header: Mapping[str, Any], name: str) -> dict[str, list[int]]:
    """`{tensor: shape}` of a header: every entry but `__metadata__` must have a non-empty string
    `dtype` and a `shape` of whole numbers from 0 up."""
    shapes: dict[str, list[int]] = {}
    for tensor, entry in header.items():
        if tensor == "__metadata__":
            continue
        dtype = entry.get("dtype") if isinstance(entry, dict) else None
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if (not isinstance(dtype, str) or not dtype or not isinstance(shape, list)
                or not all(type(n) is int and n >= 0 for n in shape)):
            raise _Refused("bad_entry", name, tensor=tensor)
        shapes[tensor] = list(shape)
    return shapes


def _index_shards(folder: str, name: str, budget: list[int]) -> list[str]:
    """The shard files an index's `weight_map` names: plain `.safetensors` file names in the folder
    itself (a path, or a pickled shard, is refused: neither is opened)."""
    weight_map = _json_object(_read_file_start(folder, name, budget, header=False), name).get("weight_map")
    if not isinstance(weight_map, dict) or not all(isinstance(v, str) for v in weight_map.values()):
        raise _Refused("bad_index", name)
    shards = sorted(set(weight_map.values()))
    for shard in shards:
        if not shard.endswith(_WEIGHTS_SUFFIX) or "/" in shard or "\\" in shard or os.sep in shard:
            raise _Refused("bad_index", name)
    return shards


def _weights_stem(file: str | None) -> str | None:
    """`model` for `model.safetensors` and `model.safetensors.index.json`: the name a folder's
    entry is read by, as an entry of a state dict is read by its key."""
    if file is None:
        return None
    for suffix in (_INDEX_SUFFIX, _WEIGHTS_SUFFIX):
        if file.endswith(suffix):
            return file[:-len(suffix)]
    return file


def safetensors_listing(folder: str | os.PathLike[str], names: Iterable[str] | None = None) -> dict[str, Any]:
    """The tensors a checkpoint folder's `.safetensors` files hold, by name and shape, read from
    their headers only: `{"state": "listed", "entries": {file: {tensor: shape}}}`.

    Each `*.safetensors.index.json` is one entry, the shards its `weight_map` names read together;
    each other `.safetensors` file is an entry of its own (Accelerate's `model.safetensors` and
    `model_1.safetensors` are two models). `names` is the folder's listing when the caller has it.
    A folder with no `.safetensors` file is `{"state": "unavailable", "why": "folder"}`, nothing
    opened. Never raises: what cannot be read gives that object with `refused` (`unreadable`,
    `short_file`, `header_too_large`, `header_past_end`, `not_utf8`, `not_json`, `not_an_object`,
    `bad_entry`, `bad_index`, `shard_absent`, `duplicate_tensor`, `too_many_files`,
    `too_many_header_bytes`, `no_tensors`), `file` where one file is at fault and `tensor` where one
    tensor is."""
    try:
        where = os.fspath(folder)
        present = set(os.listdir(where) if names is None else names)
        indexes = sorted(n for n in present if n.endswith(_INDEX_SUFFIX))
        weights = sorted(n for n in present if n.endswith(_WEIGHTS_SUFFIX))
        if not indexes and not weights:
            return dict(FOLDER_TENSORS)
        if len(indexes) + len(weights) > FOLDER_FILES_READ:  # every one of them is read
            raise _Refused("too_many_files")
        budget = [FOLDER_HEADER_BYTES]
        groups: list[tuple[str, list[str]]] = []
        claimed: set[str] = set()
        for index in indexes:
            shards = _index_shards(where, index, budget)
            for shard in shards:
                if shard not in present:
                    raise _Refused("shard_absent", shard)
            groups.append((index, shards))
            claimed.update(shards)
        groups += [(name, [name]) for name in weights if name not in claimed]
        entries: dict[str, dict[str, list[int]]] = {}
        for entry, files in groups:
            shapes: dict[str, list[int]] = {}
            for file in files:
                for tensor, shape in _header_shapes(
                        _json_object(_read_file_start(where, file, budget, header=True), file), file).items():
                    if tensor in shapes:
                        raise _Refused("duplicate_tensor", file, tensor=tensor)
                    shapes[tensor] = shape
            if shapes:
                entries[entry] = shapes
    except _Refused as refusal:
        return refusal.record()
    except (OSError, TypeError, ValueError):
        return _Refused("unreadable").record()
    if not entries:
        return _Refused("no_tensors").record()
    return {"state": "listed", "entries": entries}


def folder_tensor_coverage(folder: str | os.PathLike[str], model: Any, names: Iterable[str] | None = None
                           ) -> dict[str, Any]:
    """The `tensors` object of a folder load: the folder's entries (`safetensors_listing`) set
    against `model` by the contract's rules 2 to 6, each entry read by its file's stem (`model` is
    conventional, `model_1` is not), with the same wrappers, prefix and tied weights as a state
    dict's. `entry` is the file compared: `model.safetensors` or `model.safetensors.index.json`.
    A folder that cannot be listed gives the listing's `unavailable` object. Never raises: a
    comparison that raises is `{"state": "unavailable", "why": "error"}`."""
    listed = safetensors_listing(folder, names)
    if listed.get("state") != "listed":
        return listed
    try:
        table, unavailable = _model_table(model)
        if unavailable is not None:
            return unavailable
        def compare(names: dict[str, tuple[list[int], str, int | None]]) -> tuple[dict[str, Any], Any]:
            matches = [_Match(file, shapes, shapes, names) for file, shapes in listed["entries"].items()]
            return _by_rules(matches, names, lambda key: _conventional(_weights_stem(key)))

        found = compare(table)
        # `save_pretrained`'s `adapter_model.safetensors` of a `peft` model: compared against the adapter's saved names.
        tensors = (_as_adapter(model, table, found[0], compare) or found)[0]
        adapter = tensors.get("adapter") if isinstance(tensors, dict) else None
        if isinstance(adapter, str):
            tensors = dict(tensors)
            identity = adapter_config_identity(folder, model, adapter)
            if identity is not None:
                tensors["adapter_config"] = identity
            # `save_pretrained` writes a non-default adapter into a folder of its name.
            own = os.path.basename(os.path.normpath(os.fspath(folder)))
            active, adapters, _ = _peft_adapters(model)
            if own in adapters and own != active:
                tensors["adapter_folder"] = own
                tensors.setdefault("adapters_active", [active] if active else [])
        return tensors
    except Exception:  # noqa: BLE001  nothing here may stop the training
        return _unavailable("error")


def optimizer_state_id(state: Mapping[str, Any], serials: Any) -> str | None:
    """Which tensor objects a checkpoint dict's optimizer state holds (lane H1): each tensor is numbered on first sight in
    `serials` (a map the session keeps, each entry dropped by a finalizer when its tensor is freed, and a counter, so the
    numbers are of one attempt, never given twice, and an address used again is a new number), and the digest is of the
    numbers of the first 256 parameters' state, sorted. The same dict given twice gives the same digest, a copy (`copy.deepcopy`, `torch.load`) another. No value
    is read."""
    found: list[int] = []

    numbers, counter = serials

    def number(tensor: Any) -> int:
        # Keyed by the tensor's id while it lives: a finalizer drops the entry when the tensor is freed, so an address
        # used again is a new tensor with a new number. (A WeakKeyDictionary compares its keys with `==`, which a tensor
        # answers element by element.)
        seen = numbers.get(id(tensor))
        if seen is None:
            seen = numbers[id(tensor)] = next(counter)
            weakref.finalize(tensor, numbers.pop, id(tensor), None)
        return seen

    def visit(value: Any, depth: int) -> None:
        if depth > 3 or len(found) >= 1024:
            return
        if isinstance(value, Mapping):
            if "state" in value and "param_groups" in value and isinstance(value["state"], Mapping):
                found.extend(number(t) for entry in itertools.islice(value["state"].values(), 256)
                             if isinstance(entry, Mapping) for t in entry.values() if isinstance(t, torch.Tensor))
                return
            for item in value.values():
                if isinstance(item, (Mapping, list, tuple)):
                    visit(item, depth + 1)
        elif isinstance(value, (list, tuple)):
            for item in value[:64]:
                if isinstance(item, (Mapping, list, tuple)):
                    visit(item, depth + 1)

    visit(state, 0)
    return hashlib.sha256(repr(sorted(found)).encode()).hexdigest()[:16] if found else None


def shares_live(state: Mapping[str, Any], model: Any, optimizers: Iterable[Any]) -> dict[str, int] | None:
    """How many optimizer-state tensors of a checkpoint dict ARE a live optimizer's own (by identity; no value read, no
    sync) (lane H1, round 3). A dict taken with `state_dict()` and no copy is live from the start, and one given to
    `Optimizer.load_state_dict` becomes so (torch keeps the given step tensor, and the moments on the same device and
    dtype), so training moves it on. The model's tensors are not counted: a model state taken with `state_dict()` and
    written to disk at once is the right use, and walking the model at every save cost 70 ms for 5,000 tensors (measured
    on an Apple M1 Pro). `model` is not read; the first 256 parameters' state is read on each side. None when none
    is found."""
    own = {id(t) for optimizer in optimizers for entry in itertools.islice(getattr(optimizer, "state", {}).values(), 256)
           if isinstance(entry, Mapping) for t in entry.values() if isinstance(t, torch.Tensor)}
    if not own:
        return None
    count = 0  # over the first 256 parameters' state on each side: enough to say whether the dict is the live one

    def visit(value: Any, depth: int) -> None:
        nonlocal count
        if depth > 3:
            return
        if isinstance(value, Mapping):
            if "state" in value and "param_groups" in value and isinstance(value["state"], Mapping):
                count += sum(1 for entry in itertools.islice(value["state"].values(), 256) if isinstance(entry, Mapping)
                             for t in entry.values() if isinstance(t, torch.Tensor) and id(t) in own)
                return
            for item in value.values():
                if isinstance(item, (Mapping, list, tuple)):
                    visit(item, depth + 1)
        elif isinstance(value, (list, tuple)):
            for item in value[:64]:
                if isinstance(item, (Mapping, list, tuple)):
                    visit(item, depth + 1)

    visit(state, 0)
    return {"optimizer": count} if count else None


def optimizer_entries(optimizer: Any) -> int:
    state = getattr(optimizer, "state", None)
    return len(state) if isinstance(state, Mapping) else 0


def optimizer_step_value(optimizer: Any) -> Any:
    """The first parameter's `step` in the optimizer's state, as stored (a tensor or a number)."""
    state = getattr(optimizer, "state", None)
    if not isinstance(state, Mapping):
        return None
    for entry in state.values():
        if isinstance(entry, Mapping) and "step" in entry:
            step = entry["step"]
            return step.detach().clone() if isinstance(step, torch.Tensor) else step
    return None
