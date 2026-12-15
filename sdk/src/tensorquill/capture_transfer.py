"""Moving a flushed block's device values to the host, below `Session`: the blocking copies, and the
pinned-memory path of `init(pinned_flush=True)` (one staging tensor, one copy on a copy stream into a pinned
host buffer, its values taken out on the writer thread). Moved out of `capture.py` as it stood, which
re-exports every name here, so `tensorquill.capture.<name>` still resolves.

- The blocking copies: `_cpu_copy`, `_scalars_to_cpu`, `_checkpoints_to_cpu`, `_data_to_cpu`.
- The pinned path: its buffers and limits (`PINNED_BUFFERS`, `_PinnedPool`), the copier of a CUDA device
  (`_CudaCopies`, `_record_stream`, `_pinned_backend`), one flush's transfer (`_Moves`, `_Transfer`,
  `_Pending`), and each kind of value's two halves, gathered on the device and settled on the host
  (`_scalars_gather` and `_scalars_settle`, `_checkpoints_gather` and `_checkpoints_settle`,
  `_data_gather` and `_data_settle`).

`Session` looks `_pinned_backend` up in `capture.py`'s namespace, where tests replace it; `_CudaCopies`
looks `_record_stream` up here, where its test replaces it.

Imports torch and the standard library only. It must not import `capture.py` or any other module of the
package: `capture.py` imports it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import threading
from typing import Any, Callable, Mapping, Sequence

import torch


@dataclass(slots=True)
class _Block:
    """One flushed block of step records (and optional trailing scalar-only records) ready for `Session._decode`."""

    steps: list[int]
    lrs: list[list[float] | None] | None = None
    floats: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    spreads: torch.Tensor | None = None
    clips: torch.Tensor | None = None
    clip_seen: list[bool] | None = None
    grad_seen: list[bool] | None = None
    weight_seen: list[Any] | None = None
    spread_seen: list[bool] | None = None
    scalars: list[dict[str, Any]] | None = None
    probes: list[dict[str, Any] | None] | None = None
    stamps: list[float] | None = None
    amps: list[dict[str, Any]] | None = None
    data_rows: list[dict[str, Any] | None] | None = None
    checkpoints: list[dict[str, Any] | None] | None = None
    waits: list[tuple[float, float | None] | None] | None = None
    system: dict[str, Any] | None = None
    refused: Mapping[str, str] | None = None
    announce: Mapping[str, str] | None = None
    updates: torch.Tensor | None = None
    update_seen: list[bool] | None = None
    update_why: Mapping[str, str] | None = None
    grad_why: Mapping[str, str] | None = None
    obs: torch.Tensor | None = None
    obs_sig: torch.Tensor | None = None
    obs_seen: list[Any] | None = None
    scopes: list[list[int] | None] | None = None
    param_names: Sequence[str] | None = None
    moe_source: Mapping[str, Mapping[str, str]] | None = None
    layers_not_read: Mapping[str, str] | None = None
    entropy: torch.Tensor | None = None
    scalar_records: list[dict[str, Any]] | None = None

    @classmethod
    def empty(cls, scalar_records: list[dict[str, Any]] | None = None) -> "_Block":
        return cls(steps=[], scalar_records=scalar_records)

    def to_args(self) -> tuple[Any, ...]:
        head = tuple(getattr(self, name) for name in _BLOCK_FIELDS)
        return head if self.scalar_records is None else head + (self.scalar_records,)


_BLOCK_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(_Block) if f.name != "scalar_records")


def _cpu_copy(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone() if tensor.device.type == "cpu" else tensor.detach().cpu()


def _checkpoints_to_cpu(rows: list[dict[str, Any] | None]) -> list[dict[str, Any] | None]:
    """The resumed optimizer's `step` as a number. A tensor on the device is read here, once
    per load (the snapshot is taken at the step after every load), with the rest of the block."""
    moves = _Moves()
    gathered = _checkpoints_gather(rows, moves)
    return _checkpoints_settle(gathered, [_cpu_copy(part) for part in moves.parts])


PINNED_BUFFERS = 2
_PINNED_ALIGN = 16
_PINNED_MIN_BYTES = 4096


def _record_stream(tensor: torch.Tensor, stream: Any) -> None:
    tensor.record_stream(stream)


class _CudaCopies:
    """The copy stream of one CUDA device and the pinned buffers it copies into. `cuda` is `torch.cuda`
    (a stand-in in the tests). Nothing here waits: `copy` returns the event the writer waits for."""

    def __init__(self, device: torch.device, cuda: Any = None) -> None:
        self.cuda = torch.cuda if cuda is None else cuda
        self.device = device
        self.stream = self.cuda.Stream(device=device)

    def buffer(self, nbytes: int) -> torch.Tensor:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)

    def copy(self, staging: torch.Tensor, host: torch.Tensor) -> Any:
        ready = self.cuda.Event()
        ready.record(self.cuda.current_stream(self.device))
        self.stream.wait_event(ready)
        with self.cuda.stream(self.stream):
            host[: staging.numel()].copy_(staging, non_blocking=True)
        _record_stream(staging, self.stream)
        done = self.cuda.Event(blocking=True)
        done.record(self.stream)
        return done

    def read(self, staging: torch.Tensor) -> torch.Tensor:
        """A blocking read of `staging` on the writer thread, ordered after the pack (the copy stream
        waits for it), for a copy whose event could not be waited for."""
        with self.cuda.stream(self.stream):
            return staging.cpu()


def _pinned_backend(device: torch.device) -> Any:
    """The copier for `device`; raises, saying why, where there is none."""
    if device.type != "cuda":
        raise RuntimeError(f"it needs a CUDA device, and this session's device is {device.type}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this process")
    return _CudaCopies(device)


class _PinnedPool:
    """The host buffers: `PINNED_BUFFERS` kept and reused, more taken while the writer holds those.
    Taken on the training thread, given back by the writer once it has taken a block's values out."""

    def __init__(self, copier: Any) -> None:
        self.copier = copier
        self.lock = threading.Lock()
        self.free: list[torch.Tensor] = []
        self.kept = 0

    def take(self, nbytes: int) -> tuple[torch.Tensor, bool]:
        with self.lock:
            for i, buffer in enumerate(self.free):
                if buffer.numel() >= nbytes:
                    return self.free.pop(i), True
            if self.free:
                self.free.pop()
                self.kept -= 1
            keep = self.kept < PINNED_BUFFERS
            if keep:
                self.kept += 1
        size = max(_PINNED_MIN_BYTES, 1 << (max(nbytes, 1) - 1).bit_length()) if keep else nbytes
        try:
            return self.copier.buffer(size), keep
        except BaseException:
            if keep:
                with self.lock:
                    self.kept -= 1
            raise

    def give(self, buffer: torch.Tensor, kept: bool) -> None:
        if kept:
            with self.lock:
                self.free.append(buffer)


class _Moves:
    """The tensors one flush hands to the writer, by index."""

    def __init__(self) -> None:
        self.parts: list[torch.Tensor] = []

    def add(self, tensor: torch.Tensor) -> int:
        self.parts.append(tensor)
        return len(self.parts) - 1


class _Transfer:
    """One flush's values on the host: ready at once, or packed (`layout` holds `(offset, nbytes,
    dtype, shape)` for a packed part and the host tensor itself for one already there)."""

    def __init__(self, layout: list[Any], event: Any = None, buffer: torch.Tensor | None = None,
                 kept: bool = False, staging: torch.Tensor | None = None, pool: _PinnedPool | None = None) -> None:
        self.layout, self.event, self.buffer, self.kept, self.staging, self.pool = layout, event, buffer, kept, staging, pool

    def take(self, failed: Callable[[BaseException], Any]) -> list[torch.Tensor]:
        """On the writer: wait for the copy, take the values out, give the buffer back. A wait that raises
        reads the kept staging tensor instead (`failed` returns the reader) and turns the path off."""
        if self.event is None:
            return self.layout
        try:
            source = self.buffer
            try:
                self.event.synchronize()
            except Exception as error:  # noqa: BLE001
                reader = failed(error)
                source = reader(self.staging)
            return [part if isinstance(part, torch.Tensor)
                    else source[part[0] : part[0] + part[1]].view(part[2]).reshape(part[3]).clone()
                    for part in self.layout]
        finally:
            self.drop()

    def drop(self) -> None:
        """Give the buffer back unread (a block passed over). A copy still in flight into it is on the one
        copy stream, so the next copy into it comes after; the next read waits for its own event."""
        if self.buffer is not None and self.pool is not None:
            self.pool.give(self.buffer, self.kept)
        self.buffer = self.staging = self.event = None


class _Pending:
    """A queued item of the pinned path: what the training thread gathered, and its transfer. `held` is
    the newest step's half, kept by the writer for the release that follows (`kind="release"`)."""

    def __init__(self, kind: str, data: dict[str, Any], transfer: _Transfer, source: "_Pending | None" = None) -> None:
        self.kind, self.data, self.transfer, self.source = kind, data, transfer, source
        self.held: _Block | None = None
        self.queued = False
        self.settled = False


def _scalars_gather(rows: list[dict[str, Any]], moves: _Moves) -> tuple[list[dict[str, Any]], list[tuple[int, list[tuple[int, str]]]]]:
    """`_scalars_to_cpu`'s first half, on the device: each device's tensors stacked (to the dtype of its
    first, as there) and added to `moves`. Returns copies of the rows and where each value goes."""
    by_device: dict[torch.device, list[tuple[int, str, torch.Tensor]]] = {}
    for i, row in enumerate(rows):
        for name, value in row.items():
            if isinstance(value, torch.Tensor):
                by_device.setdefault(value.device, []).append((i, name, value))
    plan = [
        (moves.add(torch.stack([t.to(entries[0][2].dtype) for _, _, t in entries])), [(i, name) for i, name, _ in entries])
        for entries in by_device.values()
    ]
    return [dict(row) for row in rows], plan


def _scalars_settle(gathered: tuple[list[dict[str, Any]], list[Any]], values: list[torch.Tensor]) -> list[dict[str, Any]]:
    rows, plan = gathered
    for index, keys in plan:
        for (i, name), value in zip(keys, values[index].tolist()):
            rows[i][name] = value
    return rows


def _checkpoints_gather(rows: list[dict[str, Any] | None], moves: _Moves) -> tuple[list[dict[str, Any] | None], list[tuple[int, Any, int]]]:
    """`_checkpoints_to_cpu`'s first half: a resumed optimizer's `step` tensor added to `moves`, on a copy
    of its row (the training thread may still change the row of a held step)."""
    out: list[dict[str, Any] | None] = []
    plan: list[tuple[int, Any, int]] = []
    for row in rows:
        snapshot = row.get("optimizer") if row else None
        if snapshot is not None and isinstance(snapshot.get("step_after"), torch.Tensor):
            value = snapshot["step_after"]
            row = {**row, "optimizer": {**snapshot}}
            if value.numel() == 1:
                plan.append((len(out), "optimizer", moves.add(value.detach().reshape(1))))
            else:
                row["optimizer"]["step_after"] = None
        each = row.get("optimizers") if row else None
        if isinstance(each, list) and any(isinstance(s, dict) and isinstance(s.get("step_after"), torch.Tensor)
                                          for s in each):
            row = {**row, "optimizers": [dict(s) if isinstance(s, dict) else s for s in each]}
            for j, snapshot in enumerate(row["optimizers"]):
                value = snapshot.get("step_after") if isinstance(snapshot, dict) else None
                if isinstance(value, torch.Tensor):
                    if value.numel() == 1:
                        plan.append((len(out), ("optimizers", j), moves.add(value.detach().reshape(1))))
                    else:
                        snapshot["step_after"] = None
        out.append(row)
    return out, plan


def _checkpoints_settle(gathered: tuple[list[dict[str, Any] | None], list[tuple[int, Any, int]]], values: list[torch.Tensor]) -> list[dict[str, Any] | None]:
    rows, plan = gathered
    for i, where, index in plan:
        snapshot = rows[i]["optimizer"] if where == "optimizer" else rows[i]["optimizers"][where[1]]  # type: ignore[index]
        snapshot["step_after"] = values[index].reshape(()).item()
    return rows


def _scalars_to_cpu(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace logged tensors with Python floats: one transfer per device for the block."""
    moves = _Moves()
    gathered = _scalars_gather(rows, moves)
    return _scalars_settle(gathered, [_cpu_copy(part) for part in moves.parts])


def _data_to_cpu(rows: list[Any]) -> list[dict[str, Any] | None]:
    """Finalize any deferred per-step batch/loss-mask token counts: one transfer per device
    for the whole block (duck-typed via `deferred_tensors` / `finalize`)."""
    moves = _Moves()
    gathered = _data_gather(rows, moves)
    return _data_settle(gathered, [_cpu_copy(part) for part in moves.parts])


def _data_gather(
    rows: list[Any], moves: _Moves
) -> tuple[list[Any], list[int], list[tuple[int, list[tuple[int, int, str]]]]]:
    """`_data_to_cpu`'s first half, on the device: each device's deferred token-count scalars
    stacked into one `int64` tensor and added to `moves`."""
    by_device: dict[torch.device, list[tuple[int, int, str, torch.Tensor]]] = {}
    deferred_rows: list[int] = []
    for i, row in enumerate(rows):
        if row is not None and hasattr(row, "deferred_tensors") and hasattr(row, "finalize"):
            deferred_rows.append(i)
            for mb, field, tensor in row.deferred_tensors():
                by_device.setdefault(tensor.device, []).append((i, mb, field, tensor))
    plan = [
        (
            moves.add(torch.stack([t.to(torch.int64).reshape(()) for _, _, _, t in entries])),
            [(i, mb, field) for i, mb, field, _ in entries],
        )
        for entries in by_device.values()
    ]
    return list(rows), deferred_rows, plan


def _data_settle(
    gathered: tuple[list[Any], list[int], list[tuple[int, list[tuple[int, int, str]]]]],
    values: list[torch.Tensor],
) -> list[dict[str, Any] | None]:
    rows, deferred_rows, plan = gathered
    if not deferred_rows:
        return rows
    resolved: dict[int, dict[tuple[int, str], int]] = {}
    for index, keys in plan:
        for (i, mb, field), value in zip(keys, values[index].tolist()):
            resolved.setdefault(i, {})[(mb, field)] = int(value)
    out: list[dict[str, Any] | None] = list(rows)
    for i in deferred_rows:
        out[i] = rows[i].finalize(resolved.get(i, {}))
    return out
