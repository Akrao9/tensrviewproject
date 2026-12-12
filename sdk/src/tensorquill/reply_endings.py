"""Row 29's batch check: whether each assistant reply's terminator is a loss target in the batches a step trains on.

`ReplyEndings` declares what a reply is and how its terminator is told, and `reply_ending_counts` counts, in one
microbatch, each reply ending by what the loss does with it. It is opt-in: `session.watch_loader(..., reply_endings=)`,
`session.data(batch=..., reply_endings=)` and `TensorQuillCallback(reply_endings=)` take it, and nothing here runs
without it, so the default capture writes the same records as before.

**What a reply is.** Exactly one boundary is declared, and replies are never inferred from every EOS or from the
supervised labels alone:

- `reply_mask="assistant_masks"` (or any key): a per-token mask in the batch, aligned with `input_ids`, that is 1 on
  the reply's tokens (Transformers' `return_assistant_tokens_mask`, TRL's `completion_mask`). A plain PyTorch loop that
  keeps the mask in its batch uses it. Each run of ones is a reply. Its terminator is read at the run's last token
  when that is a declared terminator, else at the token just after the run when that is a real token of the same
  sequence and a declared terminator (a template that leaves its end-of-turn token outside the assistant span).
- `reply_start=[ids]` (or a list of such lists): the template's assistant header. A reply runs from the token after a
  header up to and including the first declared terminator, and is closed without one by a turn start (`turn_start`,
  by default the first id of each header) or the end of its sequence. This reads the batches a Hugging Face
  `Trainer` sees, which hold `input_ids`, `attention_mask` and `labels` only (TRL's collator drops the masks once
  it has built the labels).
- `sequence_end=True`: each sequence is one reply that should end on a terminator (prompt-completion training, one
  completion a sequence, packed or not).

**The target the loss uses.** `shift="model"` (the default, as Hugging Face's causal-LM loss): `labels` are aligned
with `input_ids` and the model shifts them, so a terminator at position p is trained when `labels[p]` is not
`ignore_index`. `shift="caller"`: the caller already shifted them, `labels[i]` is the target of position i, so it is
`labels[p - 1]`. A `shift_labels` tensor in the batch is read as shifted by the caller whatever `shift` says. A
`loss_mask` (non-zero where the loss counts) is read with the same alignment and combined with the labels. A
terminator at position 0 has no target and is unknown.

**Padding.** A 2-D integer or boolean `attention_mask` says which tokens are real; a floating or 4-D one is not read.
Without it, `position_ids` split a row into sequences, and a sequence made of pad ids only is padding; without
either, ids equal to `pad_token_id` are padding when it is not a terminator, and otherwise (pad equal to EOS, or the
pad id not said) the first id of a trailing run of possible pad ids may be the terminator or padding, so an ending
there is unknown. Inside a reply mask the terminator is the reply's own.

**The counts** (`COUNT_FIELDS`), each a number of replies, except `rows_without_reply`: `replies`; `eligible`, a
terminated reply whose content has at least one supervised target, split into `supervised` and `masked` by the
terminator's own target; `excluded`, a terminated reply with no supervised content (a turn left out of the loss on
purpose); `empty_batch`, the would-be eligible and excluded replies of a microbatch with no supervised target at all,
which is `loss_mask_empty`'s to report; `truncated`, a reply that reaches the end of its sequence with no
terminator; `missing`, one closed earlier with none; `pad_only`, one whose only terminator id after it is padding;
`unknown`, a terminator whose target or reality cannot be told; `rows_without_reply`, rows that hold real tokens and
no reply (prompt only). No token id, label or text is kept: the record holds the counts, the declared policy and the
microbatches where a terminator was masked.

**Cost and safety.** The counts are reductions over the batch's tensors on their device (comparisons with the
declared ids as Python numbers, `cumsum`, `cummax`, `gather` and sums; no tensor is copied from the host); under
`defer_device` a device's counts stay 0-d tensors until the flush moves them with the step's other batch counts, and
`test_counting_a_cuda_batch_makes_no_host_wait_and_matches_the_cpu_counts` holds that no host wait is made under
`torch.cuda.set_sync_debug_mode("error")`. That test has not run on a GPU yet, and the cost per batch is not
measured. It runs on the training thread where the
batch is noted, never in a hook. `reply_ending_counts` never raises: what cannot be read comes back as
`{"counts": None, "unavailable": reason}`, and an error inside names its type only, never its message.

Encoder-decoder labels (the decoder's own sequence) are not read. A trailing token after the terminator inside a reply
mask (a newline the template keeps in the span) makes that reply `missing`, never `supervised`.

`check_template` is the pre-flight half (`tensorquill.scan(..., tokenizer=, reply_endings=)`): a user, assistant,
user conversation rendered with the assistant mask, as TRL's `is_chat_template_stop_token_trained` probes it; a template
alone is a risk, an observation, since what the collator gave the loss is the batch check's to say.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

import torch

from .data import _should_defer

COUNT_FIELDS = (
    "replies", "eligible", "supervised", "masked", "excluded", "empty_batch", "truncated", "missing", "pad_only",
    "unknown", "rows_without_reply",
)
SHIFTS = ("model", "caller")
MAX_TERMINATORS = 16
MAX_STARTS = 8
MAX_START_TOKENS = 16
MAX_MASKED_MICROBATCHES = 16
FIELD_PREFIX = "reply_endings."
TEMPLATE_CHECK = "reply_terminator_template"
PROBE = (
    {"role": "user", "content": "dummy"},
    {"role": "assistant", "content": "dummy"},
    {"role": "user", "content": "dummy"},
)


def _id_list(value: Any, what: str, most: int) -> tuple[int, ...]:
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    items = [value] if isinstance(value, int) and not isinstance(value, bool) else value
    try:
        found = tuple(items)
    except TypeError:
        raise ValueError(f"{what} must be a token id or a list of token ids, not {type(value).__name__}") from None
    if not found or len(found) > most:
        raise ValueError(f"{what} must hold from 1 to {most} token ids, not {len(found)}")
    if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in found):
        raise ValueError(f"{what} must hold non-negative integer token ids")
    return found


class ReplyEndings:
    """The declared policy of row 29's batch check (see the module's docstring).

    `terminators`: the ids a reply may end on, one or several (every EOS id of the generation config and the template's
    end-of-turn id). Exactly one of `reply_mask` (a batch key), `reply_start` (one header's ids, or a list of headers)
    and `sequence_end=True`. `turn_start`: the ids that close a `reply_start` reply without a terminator (by default
    each header's first id). `shift`: `"model"` or `"caller"`, who shifts the labels. `require=True` declares that
    every reply's terminator must be a loss target: a masked one is then the invariant `reply_terminator_masked`;
    without it a masked terminator is an observation and the kind reads `unavailable`. `ignore_index` and
    `pad_token_id` as the loss and the collator use them. A spec that cannot be read raises `ValueError` when it is
    made, before training."""

    __slots__ = ("terminators", "reply_mask", "reply_start", "turn_start", "sequence_end", "shift", "require",
                 "ignore_index", "pad_token_id", "boundary")

    def __init__(
        self,
        terminators: Any,
        *,
        reply_mask: str | None = None,
        reply_start: Any = None,
        turn_start: Any = None,
        sequence_end: bool = False,
        shift: str = "model",
        require: bool = False,
        ignore_index: int = -100,
        pad_token_id: int | None = None,
    ) -> None:
        if sum((reply_mask is not None, reply_start is not None, sequence_end is True)) != 1:
            raise ValueError("ReplyEndings takes exactly one boundary: reply_mask=, reply_start= or sequence_end=True")
        self.terminators = _id_list(terminators, "terminators", MAX_TERMINATORS)
        if reply_mask is not None and (not isinstance(reply_mask, str) or not reply_mask):
            raise ValueError("reply_mask must name the batch key that holds the reply mask")
        self.reply_mask = reply_mask
        self.reply_start: tuple[tuple[int, ...], ...] | None = None
        self.turn_start: tuple[int, ...] = ()
        if reply_start is not None:
            raw = reply_start.tolist() if isinstance(reply_start, torch.Tensor) else reply_start
            if isinstance(raw, int) and not isinstance(raw, bool):
                raw = [raw]
            try:
                raw = list(raw)
            except TypeError:
                raise ValueError("reply_start must be a header's token ids or a list of headers") from None
            if raw and all(isinstance(i, int) and not isinstance(i, bool) for i in raw):
                raw = [raw]
            if not raw or len(raw) > MAX_STARTS:
                raise ValueError(f"reply_start must hold from 1 to {MAX_STARTS} headers, each of token ids")
            self.reply_start = tuple(_id_list(h, "reply_start", MAX_START_TOKENS) for h in raw)
            self.turn_start = (_id_list(turn_start, "turn_start", MAX_TERMINATORS) if turn_start is not None
                               else tuple(dict.fromkeys(h[0] for h in self.reply_start)))
        elif turn_start is not None:
            raise ValueError("turn_start is read with reply_start= only")
        self.sequence_end = sequence_end is True
        if shift not in SHIFTS:
            raise ValueError(f"shift must be 'model' (the model shifts the labels) or 'caller', not {shift!r}")
        self.shift = shift
        if not isinstance(require, bool):
            raise ValueError("require must be True or False")
        self.require = require
        if not isinstance(ignore_index, int) or isinstance(ignore_index, bool):
            raise ValueError("ignore_index must be an integer")
        self.ignore_index = ignore_index
        if pad_token_id is not None and (not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool)
                                         or pad_token_id < 0):
            raise ValueError("pad_token_id must be a non-negative integer or None")
        self.pad_token_id = pad_token_id
        self.boundary = "reply_mask" if reply_mask is not None else "reply_start" if reply_start is not None else (
            "sequence_end")

    def __repr__(self) -> str:
        return f"ReplyEndings({self.describe()!r})"

    def describe(self) -> dict[str, Any]:
        """The policy as each step's record states it: no token of the data, only what was declared."""
        out: dict[str, Any] = {"policy": "require" if self.require else "observe", "boundary": self.boundary}
        if self.reply_mask is not None:
            out["mask_key"] = self.reply_mask
        if self.reply_start is not None:
            out["reply_start"] = [list(h) for h in self.reply_start]
        out["shift"] = self.shift
        out["terminators"] = list(self.terminators)
        out["ignore_index"] = self.ignore_index
        return out


class _Unread(Exception):
    """A batch this check cannot read, with the reason it is recorded with."""


def _unread(reason: str) -> dict[str, Any]:
    return {"counts": None, "unavailable": reason}


def _tensor(batch: Mapping[str, Any], key: str) -> torch.Tensor | None:
    value = batch.get(key)
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise _Unread(f"{key} in the batch is a {type(value).__name__}, not a tensor")
    return value


def _rows(value: torch.Tensor, shape: torch.Size | None, key: str) -> torch.Tensor:
    if value.dim() == 1:
        value = value.unsqueeze(0)
    if value.dim() != 2:
        raise _Unread(f"{key} has {value.dim()} dimensions, not one or two")
    if shape is not None and value.shape != shape:
        raise _Unread(f"{key} has shape {tuple(value.shape)}, not input_ids's {tuple(shape)}")
    return value


def _right(x: torch.Tensor, fill: Any) -> torch.Tensor:
    return torch.cat([torch.full_like(x[:, :1], fill), x[:, :-1]], dim=1)


def _left(x: torch.Tensor, fill: Any) -> torch.Tensor:
    return torch.cat([x[:, 1:], torch.full_like(x[:, :1], fill)], dim=1)


def _any_of(ids: torch.Tensor, values: Iterable[int]) -> torch.Tensor:
    """Where `ids` holds any of `values`, by comparison with each value as a Python number: no host-to-device copy,
    so no wait on the device's queue."""
    out = torch.zeros_like(ids, dtype=torch.bool)
    for value in values:
        out |= ids == value
    return out


def _last_at(mark: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """For each position, the index of the last marked position at or before it, or -1."""
    return torch.cummax(torch.where(mark, idx, torch.full_like(idx, -1)), dim=1).values


def reply_ending_counts(
    batch: Any, spec: ReplyEndings, *, pad_token_id: int | None = None, defer_device: bool | str = False
) -> dict[str, Any]:
    """One microbatch's reply-ending counts under `spec`: `{"counts": {field: int or 0-d tensor}, "unavailable":
    None}`, or `{"counts": None, "unavailable": reason}`. `pad_token_id` is used when the spec says none.
    Never raises."""
    try:
        return _count(batch, spec, pad_token_id=pad_token_id, defer_device=defer_device)
    except _Unread as unread:
        return _unread(str(unread))
    except Exception as error:  # noqa: BLE001
        return _unread(f"counting raised {type(error).__name__}")


def _count(batch: Any, spec: ReplyEndings, *, pad_token_id: int | None, defer_device: bool | str) -> dict[str, Any]:
    if not isinstance(batch, Mapping):
        raise _Unread("the batch is not a mapping of tensors")
    ids = _tensor(batch, "input_ids")
    if ids is None:
        ids = _tensor(batch, "tokens")
    if ids is None:
        raise _Unread("no input_ids in the batch")
    if ids.is_floating_point() or ids.is_complex():
        raise _Unread("input_ids is not an integer tensor")
    ids = _rows(ids, None, "input_ids")
    shape = ids.shape
    rows, width = shape
    device = ids.device
    with torch.no_grad():
        if width == 0 or rows == 0:
            zero = torch.zeros((), dtype=torch.int64, device=device)
            return _finish({field: zero for field in COUNT_FIELDS}, defer_device)
        is_term = _any_of(ids, spec.terminators)
        idx = torch.arange(width, device=device).expand(rows, width)

        positions = _tensor(batch, "position_ids")
        if positions is not None:
            positions = _rows(positions, shape, "position_ids")
            seq_start = positions == 0
        else:
            seq_start = torch.zeros_like(ids, dtype=torch.bool)
        seq_start = seq_start | (idx == 0)

        attention = _tensor(batch, "attention_mask")
        if attention is not None and (attention.dim() not in (1, 2) or attention.is_floating_point()):
            attention = None
        pad = spec.pad_token_id if spec.pad_token_id is not None else pad_token_id
        uncertain = torch.zeros_like(ids, dtype=torch.bool)
        if attention is not None:
            real = _rows(attention, shape, "attention_mask") != 0
        else:
            pad_ids = [pad] if pad is not None else list(spec.terminators)
            pad_like = _any_of(ids, pad_ids)
            if positions is not None:
                segment = torch.cumsum(seq_start.to(torch.int64), dim=1)
                content = torch.zeros((rows, width + 1), dtype=torch.int64, device=device)
                content.scatter_add_(1, segment, (~pad_like).to(torch.int64))
                real = content.gather(1, segment) > 0
            elif pad is not None and pad not in spec.terminators:
                real = ~pad_like
            else:
                trailing = torch.flip(torch.cumprod(torch.flip(pad_like.to(torch.int64), [1]), dim=1), [1]).bool()
                uncertain = trailing & ~_right(trailing, False)
                real = ~trailing | uncertain

        ignore = spec.ignore_index
        shifted_labels = _tensor(batch, "shift_labels")
        labels = _tensor(batch, "labels")
        loss_mask = _tensor(batch, "loss_mask")
        ok: torch.Tensor | None = None
        if shifted_labels is not None:
            ok = _rows(shifted_labels, shape, "shift_labels") != ignore
            by_caller = True
        else:
            by_caller = spec.shift == "caller"
            if labels is not None:
                ok = _rows(labels, shape, "labels") != ignore
        if loss_mask is not None:
            loss_mask = _rows(loss_mask, shape, "loss_mask")
            kept = loss_mask > 0 if loss_mask.is_floating_point() else loss_mask != 0
            ok = kept if ok is None else ok & kept
        if ok is None:
            raise _Unread("no labels, shift_labels or loss_mask in the batch")
        target = _right(ok, False) if by_caller else ok & (idx > 0)

        trusted = False
        if spec.reply_mask is not None:
            mask = _tensor(batch, spec.reply_mask)
            if mask is None:
                raise _Unread(f"no '{spec.reply_mask}' in the batch")
            span = _rows(mask, shape, spec.reply_mask) != 0
            if attention is not None:
                span = span & real
            trusted = True
        elif spec.reply_start is not None:
            header_end = torch.zeros_like(ids, dtype=torch.bool)
            for header in spec.reply_start:
                size = len(header)
                if size > width:
                    continue
                windows = ids.unfold(1, size, 1)
                match = torch.ones_like(windows[..., 0], dtype=torch.bool)
                for offset, value in enumerate(header):
                    match &= windows[..., offset] == value
                header_end[:, size - 1:] |= match
            turn = _any_of(ids, spec.turn_start) | seq_start
            opened = _right(_last_at(header_end, idx), -1)
            closed = _right(_last_at(is_term & real, idx), -1)
            span = (opened >= 0) & (opened > closed) & (_last_at(turn, idx) <= opened) & real
        else:
            span = real.clone()

        next_starts = _left(seq_start, False)
        start = span & (~_right(span, False) | seq_start)
        end = span & (~_left(span, False) | next_starts)
        term_real = is_term & real
        inside = end & term_real
        if spec.reply_mask is not None:
            after = end & ~inside & _left(term_real & ~seq_start & ~span, False)
        else:
            after = torch.zeros_like(end)
        ended = inside | after
        at_end = end & ~_left(real & ~seq_start, False)
        pad_only = end & ~ended & _left(is_term & ~real, False)
        truncated = end & ~ended & ~pad_only & at_end
        missing = end & ~ended & ~pad_only & ~at_end

        doubt_inside = torch.zeros_like(uncertain) if trusted else uncertain
        doubtful = torch.where(inside, doubt_inside | (idx == 0), _left(uncertain, False))
        unknown = ended & doubtful
        judged = ended & ~unknown
        trained_end = torch.where(inside, target, _left(target, False))
        content = (target & span & ~inside).to(torch.int64)
        running = torch.cumsum(content, dim=1)
        base = _last_at(start, idx)
        before = torch.cumsum(content, dim=1) - content
        opened_with = torch.gather(before, 1, base.clamp(min=0))
        trained_content = running - opened_with
        excluded = judged & (trained_content == 0)
        eligible = judged & (trained_content > 0)

        any_target = target.any()
        zero = torch.zeros((), dtype=torch.int64, device=device)
        n_eligible = eligible.sum()
        n_excluded = excluded.sum()
        counts = {
            "replies": end.sum(),
            "eligible": torch.where(any_target, n_eligible, zero),
            "supervised": torch.where(any_target, (eligible & trained_end).sum(), zero),
            "masked": torch.where(any_target, (eligible & ~trained_end).sum(), zero),
            "excluded": torch.where(any_target, n_excluded, zero),
            "empty_batch": torch.where(any_target, zero, n_eligible + n_excluded),
            "truncated": truncated.sum(),
            "missing": missing.sum(),
            "pad_only": pad_only.sum(),
            "unknown": unknown.sum(),
            "rows_without_reply": (real.any(dim=1) & ~span.any(dim=1)).sum(),
        }
        return _finish(counts, defer_device)


def _finish(counts: Mapping[str, torch.Tensor], defer_device: bool | str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in COUNT_FIELDS:
        value = counts[field].detach().to(torch.int64).reshape(())
        out[field] = value if _should_defer(value, defer_device) else int(value.item())
    return {"counts": out, "unavailable": None}


def reply_endings_for(
    batch: Any, spec: Any, *, pad_token_id: int | None = None, defer_device: bool | str = True
) -> dict[str, Any]:
    """What a step's data keeps of one microbatch: the counts (`reply_ending_counts`) and the declared policy.
    A missing batch or a `spec` that is not a `ReplyEndings` is unread, never an error."""
    if not isinstance(spec, ReplyEndings):
        return {**_unread(f"reply_endings= is a {type(spec).__name__}, not a ReplyEndings"), "spec": {}}
    if batch is None:
        return {**_unread("no batch was given with reply_endings="), "spec": spec.describe()}
    return {**reply_ending_counts(batch, spec, pad_token_id=pad_token_id, defer_device=defer_device),
            "spec": spec.describe()}


def deferred(entries: Iterable[tuple[int, Mapping[str, Any]]]) -> list[tuple[int, str, torch.Tensor]]:
    """The device counts of a step's microbatches still to be moved, as `DataStep.deferred_tensors` lists them."""
    out: list[tuple[int, str, torch.Tensor]] = []
    for mb, entry in entries:
        counts = entry.get("counts")
        if isinstance(counts, Mapping):
            for field in COUNT_FIELDS:
                value = counts.get(field)
                if isinstance(value, torch.Tensor):
                    out.append((mb, FIELD_PREFIX + field, value))
    return out


def reply_block(entries: list[tuple[int, Mapping[str, Any]]], resolved: Mapping[tuple[int, str], int]) -> dict[str, Any]:
    """A step's `data["reply_endings"]`: the first microbatch's declared policy, how many microbatches were counted
    and unread (with the first reason), each count summed, and the microbatches (up to 16) where a terminator was
    masked. `resolved` holds the device counts moved at the flush, by `(microbatch, field)`."""
    out: dict[str, Any] = copy.deepcopy(dict(entries[0][1].get("spec") or {}))
    totals = dict.fromkeys(COUNT_FIELDS, 0)
    counted = unread = 0
    reason: str | None = None
    masked_at: list[int] = []
    for mb, entry in entries:
        counts = entry.get("counts")
        values: dict[str, int] = {}
        if isinstance(counts, Mapping):
            for field in COUNT_FIELDS:
                value = counts.get(field)
                if isinstance(value, torch.Tensor):
                    value = resolved.get((mb, FIELD_PREFIX + field))
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    values = {}
                    break
                values[field] = value
        if not values:
            unread += 1
            if reason is None:
                said = entry.get("unavailable")
                reason = said if isinstance(said, str) and said else "the counts were not read back"
            continue
        counted += 1
        for field in COUNT_FIELDS:
            totals[field] += values[field]
        if values["masked"] > 0 and len(masked_at) < MAX_MASKED_MICROBATCHES:
            masked_at.append(mb)
    out["counted"] = counted
    out["unread"] = unread
    if reason is not None:
        out["unread_reason"] = reason
    out.update(totals)
    if masked_at:
        out["first_masked_mb"] = masked_at[0]
        out["masked_mbs"] = masked_at
    return out


def _finding(status: str, why: str, names: Iterable[str] = ()) -> dict[str, Any]:
    return {"check": TEMPLATE_CHECK, "class": "observation", "status": status, "why": why, "names": list(names)}


def _token(tokenizer: Any, token_id: int) -> str:
    try:
        name = tokenizer.convert_ids_to_tokens(int(token_id))
        return name if isinstance(name, str) else str(token_id)
    except Exception:  # noqa: BLE001
        return str(token_id)


def _blank(tokenizer: Any, token_id: int) -> bool:
    try:
        text = tokenizer.decode([int(token_id)])
    except Exception:  # noqa: BLE001
        return False
    return isinstance(text, str) and text.strip() == ""


def _flat(value: Any) -> list[Any]:
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    value = list(value)
    if value and isinstance(value[0], (list, tuple)):
        value = list(value[0])
    return value


def check_template(tokenizer: Any, spec: Any, *, chat_template: str | None = None) -> dict[str, Any]:
    """The pre-flight finding `reply_terminator_template` (an observation): renders a user, assistant, user
    conversation with `return_assistant_tokens_mask=True` and reads where the assistant span ends, skipping tokens
    that decode to whitespace. `ok` when its last token is a declared terminator; `found` when it ends on content and
    a declared terminator is the next token, outside the span (a collator that builds labels from this mask leaves
    it out of the loss); `not_checked`, with the reason, when the render raises, the mask is empty (no generation
    markers), or no declared terminator ends or follows the span. `chat_template` is probed in place of the
    tokenizer's own. Imports nothing and never raises."""
    if not isinstance(spec, ReplyEndings):
        return _finding("not_checked", "no reply_endings= was given, so no terminator is declared to look for")
    render = getattr(tokenizer, "apply_chat_template", None)
    if not callable(render):
        return _finding("not_checked", f"a {type(tokenizer).__name__} has no apply_chat_template to render the probe")
    kwargs: dict[str, Any] = {"tokenize": True, "return_dict": True, "return_assistant_tokens_mask": True}
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    try:
        rendered = render([dict(m) for m in PROBE], **kwargs)
        ids = [int(i) for i in _flat(rendered["input_ids"])]
        mask = [int(m) for m in _flat(rendered["assistant_masks"])]
    except Exception as error:  # noqa: BLE001
        return _finding("not_checked", f"rendering the probe raised {type(error).__name__}, so the template was not "
                                       "read")
    if len(mask) != len(ids) or not any(mask):
        return _finding("not_checked", "the probe's assistant mask is empty: the template has no {% generation %} "
                                       "markers, so it cannot say which tokens the assistant's turn holds")
    first = mask.index(1)
    last = first
    while last + 1 < len(mask) and mask[last + 1]:
        last += 1
    terms = set(spec.terminators)
    at = last
    while at > first and _blank(tokenizer, ids[at]):
        at -= 1
    if ids[at] in terms:
        return _finding("ok", "the assistant's span in the probe ends on a declared terminator, so labels built from "
                              "this template's assistant mask train it", [_token(tokenizer, ids[at])])
    after = last + 1
    while after < len(ids) and _blank(tokenizer, ids[after]):
        after += 1
    if after < len(ids) and ids[after] in terms:
        name = _token(tokenizer, ids[after])
        return _finding("found", f"the chat template ends the assistant's span on content and puts the declared "
                                 f"terminator {name} just after it, outside the span: labels built from this "
                                 "template's assistant mask leave it out of the loss, and the model may not learn to "
                                 "stop. A template risk only: whether the labels a step trained on masked it is the "
                                 "batch check's to say (reply_endings=)", [name])
    return _finding("not_checked", "the assistant's span in the probe ends on content and no declared terminator "
                                   f"follows it (declared: {', '.join(map(str, spec.terminators))}), so the template "
                                   "does not close the turn with one of them; declare the template's own end-of-turn id")
