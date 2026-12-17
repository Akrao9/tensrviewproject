"""The session `tensorquill.init` returns when capture is off: `init(model, enabled=False)`, or
`TENSORQUILL_DISABLED` set to a true value (`environment.flag`) with `enabled=` not given.

`DisabledSession` has every public method and attribute of `Session`, with the same arguments, and each
does nothing: no hook is put on the model or the optimizers, no file or folder is made, no thread is
started and nothing is sent. So a training script, a CI job or a quick run can call `init`, `step`,
`log`, `watch_loader`, `phase` and `close` without an `if` around them. What a method of `Session`
returns that a caller uses, it returns in a form that works the same: `watch_loader` and `time_data`
give back what they were given, `phase` is a context manager, `with session:` gives the session.

Its attributes say that nothing is recorded: `attempt`, `launch`, `manifest` and `writer_error` are None,
the name lists are empty, `grad_every` and `weight_every` are 0 and `weights` is False. `run` has no run
ID (`run_id` None, `source` "disabled") and this process's rank as the process group or the launcher's
variables give it. `every`, `probe_every`, `replica_every`, `auto_step`, `pinned_flush` and `updates` are
as given to `init`, which checks none of its options when capture is off.

Under a process group of several ranks, `init` with capture off still takes its part in the run-ID exchange
and does nothing else: on rank 0 it resolves the run ID and sets it in the group's store
(`tracker.resolve_run`); on another rank it only counts the exchange (`tracker.pass_exchange`), reading
nothing and waiting for nothing, so the keys of its next enabled `init` match rank 0's. A rank that
captures beside a disabled rank 0 so gets the run ID at once, as beside one that captures. Rank 0's store
entries are all a disabled `init` writes; no file is made.

`record_replica_spread(group)` is a collective on a capturing session and does nothing here, so a rank that
calls it on a capturing session waits for a disabled one in the same group: turn capture off on every rank of
a replica group or on none of them.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from .tracker import RunInfo


class _NoMarker:
    """What `DisabledSession.not_a_step()` returns: `end()` and `with` do nothing."""

    def end(self) -> None:
        return None

    def __enter__(self) -> "_NoMarker":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


class DisabledSession:
    """A session that records nothing. Made by `tensorquill.init` when capture is off; see the module."""

    def __init__(self, *, run: RunInfo, every: Any = 50, auto_step: Any = True, probe_every: Any = None,
                 replica_every: Any = None, device: Any = None, pinned_flush: Any = False, updates: Any = False) -> None:
        self.run = run
        self.attempt: int | None = None
        self.every = every
        self.grad_every = 0
        self.weight_every = 0
        self.weights = False
        self.replica_every = replica_every
        self.probe_every = probe_every
        self.auto_step = auto_step
        self.device = device
        self.launch: str | None = None
        self.launch_read_seconds: float | None = None
        self.layer_names: list[str] = []
        self.param_names: list[str] = []
        self.replica_names: list[str] = []
        self.pinned_flush = pinned_flush
        self.updates = updates
        self.writer_error: BaseException | None = None
        self.manifest: dict[str, Any] | None = None

    def __repr__(self) -> str:
        return f"DisabledSession(rank={self.run.rank})"

    def record_grads(self) -> None:
        return None

    def record_updates(self, optimizer: Any) -> None:
        return None

    def record_grad_norm(self, norm: Any, *, whole: bool = False) -> None:
        return None

    def log(self, values: Mapping[str, Any] | None = None, *, step: Any = None, whole: bool = False,
            **named: Any) -> None:
        return None

    def data(
        self,
        indices: Any = None,
        *,
        epoch: int | None = None,
        sampler_epoch: int | None = None,
        shuffle: bool | None = None,
        data_rank: int | None = None,
        shard: Any = None,
        offset: int | None = None,
        batch: Any = None,
        input_tokens: int | None = None,
        pad_tokens: int | None = None,
        loss_tokens: int | None = None,
        shift_labels: bool = True,
        ignore_index: int = -100,
        pad_token_id: int | None = None,
        batch_ref: bool | Mapping[str, Any] = False,
        batch_index: int | None = None,
        dataset_revision: str | None = None,
        dataset_name: str | None = None,
        dataset: Mapping[str, str] | None = None,
        token_stats: Mapping[str, Any] | None = None,
        reply_endings: Any = None,
        reply_counts: Mapping[str, Any] | None = None,
    ) -> None:
        return None

    def watch_loader(
        self,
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
        reply_endings: Any = None,
    ) -> Any:
        """`loader` itself: iterating it is iterating the loader."""
        return loader

    def checkpoint(self, state: Mapping[str, Any], *, event: str = "save", model_state: Any = None,
                   path: str | Path | None = None, resume_config: Any = None, resume_allowed: Any = ()) -> None:
        return None

    def checkpoint_files(self, folder: str | Path, *, event: str = "save", after_step: int | None = None,
                         record_folder: bool = False, resume_config: Any = None, resume_allowed: Any = ()) -> None:
        return None

    def record_replica_spread(self, group_or_spread: Any = None) -> None:
        """Nothing, and no collective: turn capture off on every rank of a replica group or none (see the
        module)."""
        return None

    def step(self, step: int | None = None, lr: float | Sequence[float] | None = None,
             skipped: Any = None, microbatches: int | None = None, skip_flag_not_read: str | None = None) -> None:
        return None

    def record_step(
        self,
        *,
        step: int | None = None,
        loss: Any = None,
        grad_norm: Any = None,
        lr: float | Sequence[float] | None = None,
        update_successful: bool | None = None,
        skipped: Any = None,
        loss_name: str = "train/loss",
        scalars: Mapping[str, Any] | None = None,
        microbatches: int | None = None,
    ) -> None:
        return None

    def flush(self) -> None:
        return None

    def rebaseline_frozen(self, reason: str = "rebaselined") -> None:
        return None

    @contextlib.contextmanager
    def frozen_change(self, reason: str) -> Iterator[None]:
        yield

    def set_phase(self, phase: str = "train") -> None:
        return None

    def tick(self) -> None:
        return None

    def watch_loaders(self) -> None:
        return None

    def time_data(self, iterable: Any) -> Any:
        """`iterable` itself."""
        return iterable

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        yield

    def not_a_step(self) -> "_NoMarker":
        """A marker that marks nothing: `with` it, or call its `end()`."""
        return _NoMarker()

    def stop(self, error: BaseException) -> None:
        return None

    def close(self, *, _exception: BaseException | None = None, _seconds: float | None = None) -> None:
        return None

    def __enter__(self) -> "DisabledSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None
