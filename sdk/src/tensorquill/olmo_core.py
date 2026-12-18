"""OLMo-core callback: `trainer.add_callback("tensorquill", TensorQuillCallback(...))` on a built trainer.

OLMo-core is imported only by this module, so the core SDK keeps no dependency on it. It was read and tested
against OLMo-core 2.6.0 (`READ_AGAINST`) on Dec 16, 2026, on the CPU of an arm64 Mac (macOS) with Python 3.12 and
PyTorch 2.11.0; not on a GPU.
"""

from __future__ import annotations

import functools
import inspect
import re
import threading
from typing import Any, Callable, ClassVar, NamedTuple, Sequence

import torch
import torch.nn.functional as F
from olmo_core.train.callbacks import Callback, EvaluatorCallback

try:
    from olmo_core.utils import cuda_sync_debug_mode
except ImportError:  # an OLMo-core without it: CUDA's sync-debug mode is left as it is
    from contextlib import nullcontext as cuda_sync_debug_mode  # type: ignore[assignment]
try:
    from olmo_core.optim import SkipStepAdamW
except ImportError:  # an OLMo-core without it: no reader is registered for it
    SkipStepAdamW = None
try:
    from olmo_core.train.checkpoint import Checkpointer
except ImportError:  # an OLMo-core without it: a save's step is the newest step ended when it is recorded
    Checkpointer = None
try:
    from olmo_core.nn.attention import backend as _olmo_backend
    from olmo_core.nn.attention.backend import AttentionBackend, TorchAttentionBackend
except ImportError:  # an OLMo-core without them: OlmoCoreAttentionReader finds no module, and the probe reads as today
    _olmo_backend = AttentionBackend = TorchAttentionBackend = None
_READ_BACKENDS = tuple(cls for cls in (getattr(_olmo_backend, name, None) for name in (
    "FlashAttention2Backend", "FlashAttention3Backend", "FlashAttention4Backend", "TEAttentionBackend"))
    if isinstance(cls, type))

from .capture import init
from .capture_updates import SkipStepAdamWReader
from .probe import AttentionReader
from .tracker import _brief, _say

READ_AGAINST = "2.6.0"
LEFT_OUT = ("throughput/device/TPS", "throughput/device/TPS (actual avg)", "throughput/device/MFU",
            "throughput/device/MFU (actual avg)")

_METHODS = ("pre_train", "pre_epoch", "pre_step", "pre_optim_step", "post_train_batch", "on_error", "close")
_INIT_OPTIONS = frozenset(name for name in inspect.signature(init).parameters if name != "model")
_SET_BY_THE_CALLBACK = {"auto_step": ("False", "the callback ends each update itself, numbered with OLMo-core's global_step"),
         "mirror_scalars": ("False", "the callback forwards OLMo-core's metrics on the steps they belong to, and the "
                                     "mirror would record W&B's copy of them again on the step in progress")}
_TOTAL_NORM = "optim/total grad norm"
_REDUCED_UNMARKED = (_TOTAL_NORM, "optim/step skipped", "train/CE loss", "train/PPL")


def _saved_step(trainer: Any, path: Any) -> int | None:
    """The step in a checkpoint folder's name as OLMo-core's checkpointer names it (`step<N>` in 2.6.0), or None."""
    pattern = getattr(type(getattr(trainer, "checkpointer", None)), "CHECKPOINT_DIR", None) or (
        Checkpointer.CHECKPOINT_DIR if Checkpointer is not None else None)
    if not isinstance(pattern, str) or "{step}" not in pattern:
        return None
    name = str(path).rstrip("/").rsplit("/", 1)[-1]
    found = re.fullmatch(re.escape(pattern).replace(re.escape("{step}"), r"(\d+)"), name)
    return int(found.group(1)) if found else None


class TensorQuillCallback(Callback):
    """Record an OLMo-core training run with TensorQuill, through the same calls a plain PyTorch loop makes.

    Add it to the trainer once it is built, `trainer.add_callback("tensorquill", TensorQuillCallback())`, not to the
    `TrainerConfig`: a callback in the config enters the config that OLMo-core saves with the run, which an
    experiment that compares configs at a resume would then refuse. `metrics=` is the callback's own; every other
    keyword argument is one of `tensorquill.init`'s (`run_id=`, `every=`, `capture=`, ...), passed on unchanged,
    and a name `init` does not take raises `TypeError`. The callback sets `auto_step=False` and
    `mirror_scalars=False` itself and refuses either given as anything else, by name, and turns system readings
    on (`system=True`) unless `system=False` is given.

    - **Start.** Capture starts in `pre_train`, after OLMo-core has loaded any checkpoint and before its dry-run
      batch, the model's first call; `start_step` defaults to the trainer's `global_step` there. The priority (100)
      is above every OLMo-core callback's (evaluators 0, the checkpointer 1, the model merger 2), so the hooks are
      on before an evaluator's `eval_on_startup` forward. A fit that fails while it loads its checkpoint, before
      `pre_train`, opens no session.
    - **Dry run.** OLMo-core's dry-run batch, a forward and backward on random token ids between `pre_train` and
      the first epoch, is the model's first call, so on a compiled model the hooks are traced in it; it is no step.
      `pre_train` opens `session.not_a_step()` after `init` and the first `pre_epoch` ends it, so nothing of the
      dry run (an `eval_on_startup` evaluation's forwards included) reaches the first record. A fit that ends before
      any epoch (an error in the dry run, or nothing left to train) ends it when the session closes. Its metrics are
      not forwarded either: each metric recorded on the training thread inside the train module's
      `train_batch(..., dry_run=True)` (OLMo-core 2.6.0's "train/masked labels (%)", or any name a train module or
      model records there) is left out on the step it was recorded on, 0 or a resumed attempt's loaded step. Every
      other value of that step is forwarded: the duration of the save before training or of the load, an
      `eval_on_startup` evaluation, another callback's values, one recorded on another thread meanwhile (an
      asynchronous save completing). OLMo-core and the other callbacks are still handed them. A value recorded on
      that step under one of those names before or after the dry run is left out with it. Each name is read from the
      call as OLMo-core's `Trainer.record_metric(name, value, reduce_type, namespace, ...)` takes it, the name first or
      `name=` and the namespace fourth or `namespace=`, whatever is in that method's place (a subclass's, another
      tool's `(*args, **kwargs)` pass-through); a value whose name is given otherwise cannot be told apart, is
      forwarded, and is said once.
    - **Steps.** One record per optimizer update (`auto_step=False`), numbered with OLMo-core's `global_step`, which
      counts from 1, with the learning rate of every parameter group as the group holds it after OLMo-core's
      scheduler set it. A step OLMo-core skips on purpose (`steps_to_skip`), which runs no batch and no update,
      has no record. Each record says how many microbatches its update covered (`microbatches`), worked out in
      `pre_step` from the batch's shape and `rank_microbatch_size` as OLMo-core's `split_batch` splits it.
    - **Gradients.** Each parameter's gradient norm is read in `pre_optim_step`, where OLMo-core's gradients are
      accumulated over the update's microbatches and not yet clipped. The total norm before clipping is the one
      OLMo-core computed for its clipping, read in `post_train_batch` from the trainer's metric
      "optim/total grad norm" and given to `record_grad_norm` as the device tensor it is, for any optimizer; the
      callback runs before the checkpointer, which clears the step's metrics when it saves. With no
      `max_grad_norm` OLMo-core computes no total, and the records have no `clip_grad_norm`. Under FSDP2 the
      per-parameter norms are each rank's slice and the total is the whole model's, as OLMo-core reduces it: it is
      given with `whole=True`, so each rank's record marks it the job's value (`clip_grad_norm_whole`).
    - **Skip flag.** An optimizer whose `step_skipped` is a tensor (SkipStepAdamW's, `1 - factor` on the device)
      gives it to `session.step(skipped=...)` at each update, so an update it skipped reads skipped by the optimizer
      (`step_skipped_by: "optimizer"`) and every other one applied, as OLMo-core's own "optim/step skipped" says.
      It is read at the flush, never here. An optimizer without such an attribute gives nothing. A `step_skipped`
      tensor that is not 0-d is not given: the step call is told why instead (`skip_flag_not_read`), so each update
      reads skipped by the optimizer with that reason and the evidence lists it as not checked; capture goes on.
    - **Update sizes.** With `updates=True`, the sizes of each update (`update_rms`) are read after the optimizer's step,
      before OLMo-core clears the gradients, by an optimizer step post-hook that calls `session.record_updates`.
      SkipStepAdamW is read by `capture_updates.SkipStepAdamWReader`, registered for it under any `update_adapters`
      given (a reader given for SkipStepAdamW wins); an update it skipped has no size. Another optimizer on OLMo-core's
      skip-step base (SkipStepLion) is named as not read.
    - **No host read.** Device values are passed on as tensors; the callback makes no `.item()`, `.cpu()` or
      `bool()` of one.
    - **Sync-debug mode.** After its first metrics collection OLMo-core sets CUDA's sync-debug mode to "warn" for
      the process. TensorQuill's flush is a known blocking copy every `every` steps (unless `pinned_flush=True`),
      so the calls that can flush (`step`, and the closing calls) run inside OLMo-core's own
      `cuda_sync_debug_mode(0)`, as OLMo-core runs its own known syncs, and warn of nothing, also under
      `python -W error`. Not run on a GPU yet.
    - **End.** A clean fit closes the session in `close`, which writes the end file; a fit that raises closes it in
      `on_error` with the exception, so the end file says it raised.
    - **Never raises.** Every method keeps its own errors from training, also under `python -W error`: an error
      before capture starts (or a method this callback needs that OLMo-core's `Callback` lacks, in a version other
      than the one read) leaves capture off with one warning; one after stops capture (`Session.stop`) with one
      warning, and the session is still closed at the end of the fit, which leaves a stop notice beside the
      records file in place of the end file. After a stop each update is still ended with `session.step`, the
      one in which the error came too, so the stopped session goes on counting its steps, as a plain loop that
      goes on calling `step()` after `stop()` does. Training goes on unchanged either way.
    - **Once per trainer.** The first TensorQuill callback in the trainer's order records; another one, or the
      same one added under a second name, records nothing, said once.
    - **Metrics.** The metrics OLMo-core hands its callbacks' `log_metrics(step, metrics)` (every
      `metrics_collect_interval` updates, at a checkpoint save and at the end; on OLMo-core's bookkeeping thread
      when it runs one) are logged with `session.log(values, step=step)`: scalar rows on the step OLMo-core names,
      never a step, the losses, evaluators' values and other callbacks' metrics alike; the dry run's are left out
      (above). A metric OLMo-core reduced across ranks before handing it over is logged with `whole=True`, so its
      row says it is the job's value: one recorded with a reduce type, and those 2.6.0 reduces before it records
      them with none (read in its source):
      the total norm (`optim/total grad norm`), the loss under a skip-step optimizer (`train/CE loss`, all-reduced
      first), the perplexity worked out from the reduced loss (`train/PPL`), the skip flag worked out from both
      (`optim/step skipped`), and the values OLMo-core's own `EvaluatorCallback.perform_eval` records for each
      evaluator (`<prefix>/<evaluator name>/...`), which its `Evaluator` base asks `compute_metrics()` to return
      reduced (`LMEvaluator`'s mean is all-reduced). Any other row is unmarked, which says nothing of where its
      value came from: a callback's own metric, the evaluation time, the learning rates, and what a subclass that
      overrides `perform_eval` records.
      `metrics=` narrows forwarding to a list of exact names and of prefixes ending with "/" (`["train/CE loss",
      "eval/"]`); `metrics=False` forwards nothing. OLMo-core's tokens per second and MFU (`LEFT_OUT`, the
      speed monitor's names in 2.6.0) are never forwarded, so that the throughput and MFU on TensorQuill's
      records are computed from its own. A value `log` refuses (text, None, an integer past its digit limit) is
      left out alone and said once by name; NaN and the infinities are kept, as `log` keeps them, and `log` sets
      no limit on a name's length or on how many names there are. The tracker mirror is off, since it would record
      OLMo-core's W&B values again on the step in progress. Any other error turns forwarding off for the rest of
      the run with one warning; capture goes on. Tested Dec 17, 2026 on the CPU of an arm64 Mac with Python 3.12
      and PyTorch 2.11.0, and on two CPU ranks with OLMo-core's bookkeeping on its own thread.
    - **Evaluations.** Each evaluator on OLMo-core's `EvaluatorCallback` base runs its `perform_eval` (at start-up,
      every `eval_interval` updates, at the finish) inside `session.phase("eval")`, back to the phase it
      interrupted after it, also when it raises; the train module's `eval_batch` ticks the session once a batch (`session.tick()`). An
      evaluation run by another callback is not marked.
    - **Checkpoints.** Each save and load OLMo-core reports (`post_checkpoint_saved`, `post_checkpoint_loaded`) is
      recorded with `session.checkpoint_files(folder, event=..., after_step=n, record_folder=True)`, a save on the
      step in its folder's name, also one completed on another thread; a load made before capture started is
      recorded when it starts. TensorQuill reads nothing in an OLMo-core folder and claims no component of it.
      Tested Dec 17, 2026 on the CPU of an arm64 Mac with Python 3.12 and PyTorch 2.11.0, saves synchronous and
      asynchronous.
    """

    priority: ClassVar[int] = 100

    def __init__(self, *, metrics: bool | Sequence[str] = True, **init_kwargs: Any) -> None:
        if not isinstance(metrics, bool):
            metrics = [metrics] if isinstance(metrics, str) else list(metrics)
            if not all(isinstance(entry, str) and entry for entry in metrics):
                raise TypeError("metrics= takes True, False or a list of metric names and prefixes (each ending with /)")
        unknown = sorted(set(init_kwargs) - _INIT_OPTIONS)
        if unknown:
            raise TypeError(f"TensorQuillCallback takes metrics= and tensorquill.init's options; {', '.join(unknown)} "
                            "is none of them")
        for name, (value, why) in _SET_BY_THE_CALLBACK.items():
            if name in init_kwargs and init_kwargs[name] is not False:
                raise ValueError(f"TensorQuillCallback sets {name}={value} itself ({why}); "
                                 f"{name}={init_kwargs[name]!r} is refused")
        self.metrics = metrics
        self._refused: set[str] = set()
        self.init_kwargs = init_kwargs
        self.session: Any = None
        self._loaded: list[str] = []
        self._said_checkpoint = False
        self._last_metrics: Any = None
        self._copies = 1
        self._reported: dict[tuple[int, str], int] = {}
        self._off = False
        self._started = False
        self._grads_at: int | None = None
        self._stepped_at: int | None = None
        self._dry_run: Any = None
        self._dry_run_metrics: _DryRunMetrics | None = None
        self._microbatches: tuple[int, int] | None = None
        self._evaluated: tuple[str, ...] = ()

    def pre_train(self) -> None:
        if self._started or self._off:
            return
        self._started = True
        self._guarded("pre_train", self._start)

    def _start(self) -> None:
        missing = [name for name in _METHODS if not callable(getattr(Callback, name, None))]
        if missing:
            self._off = True
            _say(f"TensorQuill's OLMo-core callback was read against OLMo-core {READ_AGAINST}, and the Callback class "
                 f"(running {_version()}) has no {', '.join(missing)}, so capture is off for this run; training "
                 "goes on unchanged.", stacklevel=4)
            return
        ours = [cb for cb in self.trainer.callbacks.values() if isinstance(cb, TensorQuillCallback)]
        if ours[0] is not self:
            self._off = True
            _say("TensorQuill: this trainer has more than one TensorQuill callback; the first in its order "
                 "records and this one records nothing.", stacklevel=4)
            return
        self._copies = sum(cb is self for cb in ours)
        if self._copies > 1:
            _say("TensorQuill: the same TensorQuill callback was added to this trainer under more than one name; "
                 "it records once.", stacklevel=4)
        kwargs = {**self.init_kwargs, "auto_step": False, "mirror_scalars": False}
        kwargs.setdefault("system", True)
        kwargs.setdefault("start_step", self.trainer.global_step)
        if kwargs.get("updates") and SkipStepAdamW is not None:
            kwargs["update_adapters"] = {SkipStepAdamW: SkipStepAdamWReader(), **dict(kwargs.get("update_adapters") or {})}
        self.session = init(self.trainer.train_module.model, **kwargs)
        if self.session.updates:
            self.trainer.train_module.optim.register_step_post_hook(self._read_updates)
        for folder in self._loaded:
            self._checkpoint(folder, "load")
        self._loaded = []
        for callback in self.trainer.callbacks.values():
            if isinstance(callback, EvaluatorCallback) and "perform_eval" not in vars(callback):
                callback.perform_eval = self._evaluating(callback.perform_eval)
        module = self.trainer.train_module
        if "eval_batch" not in vars(module):
            module.eval_batch = self._ticking(module.eval_batch)
        module.train_batch = self._leaving_out_the_dry_run(module.train_batch)

        self._dry_run = self.session.not_a_step()

    def pre_epoch(self) -> None:
        """End the marker `pre_train` opened around OLMo-core's dry-run batch: the first epoch starts after it."""
        if self._dry_run is not None:
            dry_run, self._dry_run = self._dry_run, None
            self._guarded("pre_epoch", dry_run.end)

    def pre_step(self, batch: Any) -> None:
        """How many microbatches the train module will split `batch` into, worked out from shapes alone as OLMo-core
        2.6.0's `split_batch` splits it: one when the batch's sequences fit in `rank_microbatch_size` tokens, else
        the ceiling of sequences over sequences a microbatch. Kept with the step's number for `post_train_batch`."""
        self._microbatches = None
        if self.session is not None and not self._off:
            self._guarded("pre_step", lambda: self._count(batch))

    def _count(self, batch: Any) -> None:
        shape = getattr(batch.get("input_ids") if isinstance(batch, dict) else None, "shape", None)
        tokens = getattr(self.trainer.train_module, "rank_microbatch_size", None)
        if shape is None or len(shape) != 2 or not isinstance(tokens, int) or not 0 < shape[1] <= tokens:
            return
        each = tokens // shape[1]
        self._microbatches = (self.trainer.global_step, 1 if shape[0] <= each else -(-shape[0] // each))

    def _evaluating(self, perform: Callable[..., Any]) -> Callable[..., Any]:
        """An evaluator's `perform_eval`, run inside `session.phase("eval")`, which goes back to the phase it
        interrupted after it, also when it raises: "train", or "not_a_step" for an evaluation at start-up, which
        OLMo-core runs before its dry-run batch. What it raises goes on to OLMo-core unchanged."""

        callback = getattr(perform, "__self__", None)
        own = type(callback).perform_eval is EvaluatorCallback.perform_eval

        @functools.wraps(perform)
        def perform_eval(*args: Any, **kwargs: Any) -> Any:
            if own:
                self._evaluating_names(callback, args[0] if args else kwargs.get("prefix", "eval"))
            marked = self._marked("eval")
            try:
                return perform(*args, **kwargs)
            finally:
                if marked is not None:
                    self._guarded("perform_eval", lambda: marked.__exit__(None, None, None))

        return perform_eval

    def _evaluating_names(self, callback: Any, prefix: Any) -> None:
        """Keep the names OLMo-core's own `perform_eval` records its evaluators' values under,
        `<prefix>/<evaluator>/`, which `log_metrics` marks the job's."""
        try:
            names = tuple(f"{prefix}/{evaluator.name}/" for evaluator in callback.evaluators)
        except Exception:  # noqa: BLE001  a name not worked out is a value left unmarked
            return
        self._evaluated = tuple(dict.fromkeys(self._evaluated + names))

    def _ticking(self, evaluate: Callable[..., Any]) -> Callable[..., Any]:
        """The train module's `eval_batch`, which ticks the session before each batch (`Session.tick`, a count)."""

        @functools.wraps(evaluate)
        def eval_batch(*args: Any, **kwargs: Any) -> Any:
            if self.session is not None and not self._off:
                self._guarded("eval_batch", self.session.tick)
            return evaluate(*args, **kwargs)

        return eval_batch

    def _leaving_out_the_dry_run(self, train_batch: Callable[..., Any]) -> Callable[..., Any]:
        """The train module's `train_batch`, which, called with `dry_run=True` (OLMo-core's dry-run batch), notes the
        metrics recorded while it runs (`_noting`). What `train_batch` raises goes on to OLMo-core unchanged."""

        @functools.wraps(train_batch)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            dry_run = kwargs["dry_run"] if "dry_run" in kwargs else len(args) > 1 and args[1]
            done = self._noting() if dry_run and self.session is not None else None
            try:
                return train_batch(*args, **kwargs)
            finally:
                if done is not None:
                    done()

        return wrapped

    def _noting(self) -> Callable[[], None] | None:
        """Put a pass-through on the trainer's `record_metric` that notes the name of each metric recorded on this
        thread, and return what takes it off again and keeps the names, with the step they were recorded on, for
        `log_metrics` to leave out. Values recorded on another thread meanwhile (an asynchronous save completing)
        are not noted. A name `_recorded_name` cannot read is not noted and is said once when the dry run ends. Any
        error here turns forwarding off, said once, and never reaches OLMo-core."""
        what = "tell the metrics of OLMo-core's dry-run batch apart"
        try:
            trainer, names, unread, thread = self.trainer, set(), [0], threading.get_ident()
            recorded = trainer.record_metric
            own = vars(trainer).get("record_metric")

            def record_metric(*given: Any, **named: Any) -> Any:
                result = recorded(*given, **named)
                if threading.get_ident() == thread:
                    try:
                        name = _recorded_name(given, named)
                        if name is None:
                            unread[0] += 1
                        else:
                            names.add(name)
                    except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
                        self._forward_none(error, what)
                return result

            trainer.record_metric = record_metric
        except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
            self._forward_none(error, what)
            return None

        def done() -> None:
            try:
                if own is None:
                    vars(trainer).pop("record_metric", None)
                else:
                    trainer.record_metric = own
                self._dry_run_metrics = _DryRunMetrics(trainer.global_step, frozenset(names))
                if unread[0] and self.metrics is not False:
                    _say(f"TensorQuill's OLMo-core callback could not read the name of {unread[0]} metric(s) recorded "
                         "in OLMo-core's dry-run batch (given neither first nor as name= to the trainer's "
                         "record_metric), so they are not left out of the forwarded values of step "
                         f"{trainer.global_step}; forwarding goes on.", stacklevel=4)
            except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
                self._forward_none(error, what)

        return done

    def _marked(self, phase: str) -> Any:
        """`session.phase(phase)` entered, or None while capture is off or when entering it raised, which stops
        capture."""
        if self.session is None or self._off:
            return None
        marked = self.session.phase(phase)
        try:
            marked.__enter__()
        except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
            self._stop(error)
            return None
        return marked

    def post_checkpoint_saved(self, path: Any) -> None:
        """Record the save OLMo-core made at `path`, on the step in its folder's name (`step<N>`): on the training
        thread for a synchronous save, on the thread that completed it for an asynchronous one, whose record the
        session places on that step. Never raises and never stops capture, on either thread."""
        if self.session is not None:
            self._checkpoint(path, "save")

    def post_checkpoint_loaded(self, path: Any) -> None:
        """Record the load of `path`. OLMo-core loads before `pre_train`, when no session exists yet: the load is then
        recorded once capture starts, on the first step after it."""
        if self.session is None:
            if not self._off:
                self._loaded.append(path)
            return
        self._checkpoint(path, "load")

    def _checkpoint(self, path: Any, event: str) -> None:
        """Record a save or a load of `path` with the step in its folder's name (none when the name holds none, as a
        `CHECKPOINT_DIR` without "{step}" names it): a save on that step, a load with it as `saved_after_step`. Nothing it raises reaches OLMo-core, on any thread: said once.

        OLMo-core reports a save or load to each of its callbacks in turn, on one thread; added under `n` names, this
        callback hears each report `n` times in a row there, and records the first of each `n` on that thread. Added
        once, it records every report, the same folder loaded again included."""
        if self._copies > 1:
            key = (threading.get_ident(), event)
            heard = self._reported.get(key, 0)
            self._reported[key] = heard + 1
            if heard % self._copies:
                return
        try:
            step = _saved_step(self.trainer, path)
            self.session.checkpoint_files(path, event=event, after_step=step, record_folder=True)
        except Exception as error:  # noqa: BLE001  nothing here may reach OLMo-core, on any thread
            if not self._said_checkpoint:
                self._said_checkpoint = True
                _say(f"TensorQuill's OLMo-core callback could not record a checkpoint {event} ({_brief(error)}); "
                     "capture goes on.", stacklevel=3)

    def _read_updates(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        """After each step of the trainer's optimizer, before OLMo-core clears the gradients, read the sizes of the
        update just applied (`record_updates`), as a plain loop calls it right after `optimizer.step()`."""
        if self.session is not None:
            self._guarded("record_updates", lambda: self.session.record_updates(optimizer))

    def pre_optim_step(self) -> None:
        if self.session is None:
            return
        step = self.trainer.global_step
        if self._grads_at != step:
            self._grads_at = step
            if not self._off:
                self._guarded("pre_optim_step", self.session.record_grads)

    def post_train_batch(self) -> None:
        if self.session is None:
            return
        step = self.trainer.global_step
        if self._grads_at == step and self._stepped_at != step:
            self._stepped_at = step
            self._guarded("post_train_batch", lambda: self._step(step))

    def _step(self, step: int) -> None:
        """End the update `step` on the session, with its total norm and rates while capture is on. After capture
        stopped, or when reading them raises (which stops it), the update is still ended: a stopped session goes on
        counting its step ends, which keep its probe at its peers' steps on a model sharded across ranks."""
        rates = skipped = unread = microbatches = None
        if self._microbatches is not None and self._microbatches[0] == step:
            microbatches = self._microbatches[1]
        if not self._off:
            try:
                norm = self.trainer.get_metric(_TOTAL_NORM)
                if norm is not None:
                    self.session.record_grad_norm(norm, whole=True)
                optim = self.trainer.train_module.optim
                rates = [group["lr"] for group in optim.param_groups]
                flag = getattr(optim, "step_skipped", None)
                if isinstance(flag, torch.Tensor):
                    if flag.dim() == 0:
                        skipped = flag
                    else:
                        unread = (f"the optimizer's step_skipped is a tensor of shape {tuple(flag.shape)}, not 0-d, so "
                                  "whether its update was applied is not known; it is read as skipped")
            except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
                self._stop(error)
        with cuda_sync_debug_mode(0):
            self.session.step(step=step, lr=rates, skipped=skipped, microbatches=microbatches, skip_flag_not_read=unread)

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        """Forward the metrics OLMo-core hands over for `step` as scalar rows on that step (`session.log(values,
        step=step)`), those it reduced across ranks marked the job's (`whole=True`). Runs on OLMo-core's bookkeeping
        thread under a process group with a CPU backend; never raises there and never stops capture. The same
        dictionary handed again at once, as OLMo-core does to a callback added under two names, is forwarded once."""
        if self.session is None or metrics is self._last_metrics:
            return
        self._last_metrics = metrics
        try:
            reduced = getattr(self.trainer, "_metrics_reduce_type", None) or {}
            dry_run = self._dry_run_metrics
            left_out = dry_run.names if dry_run is not None and dry_run.step == step else ()
            kept = {name: value for name, value in metrics.items() if self._forwards(name) and name not in left_out}
            whole = {name: value for name, value in kept.items() if reduced.get(name) is not None
                     or name in _REDUCED_UNMARKED or name.startswith(self._evaluated)}
            own = {name: value for name, value in kept.items() if name not in whole}
            for values, mark in ((whole, True), (own, False)):
                if values:
                    self._log(step, values, mark)
        except Exception as error:  # noqa: BLE001  nothing here may reach OLMo-core's thread
            self._forward_none(error, f"forward the metrics of step {step}")

    def _forward_none(self, error: BaseException, what: str) -> None:
        """Turn forwarding off for the rest of the run, said once; capture goes on."""
        if self.metrics is not False:
            self.metrics = False
            _say(f"TensorQuill's OLMo-core callback could not {what} ({_brief(error)}), so it forwards none from here "
                 "on; capture goes on.", stacklevel=4)

    def _log(self, step: int, values: dict[str, Any], whole: bool) -> None:
        """One `log` call for the values; when `log` refuses one of them (it refuses the whole call), one call a value,
        each refused value left out and said once by name."""
        try:
            self.session.log(values, step=step, whole=whole)
            return
        except (TypeError, ValueError):
            pass
        for name, value in values.items():
            try:
                self.session.log({name: value}, step=step, whole=whole)
            except (TypeError, ValueError) as error:
                if name not in self._refused:
                    self._refused.add(name)
                    _say(f"TensorQuill: OLMo-core's metric {name[:200]!r} is not forwarded: {_brief(error)}.",
                         stacklevel=4)

    def _forwards(self, name: str) -> bool:
        if name in LEFT_OUT or self.metrics is False:
            return False
        return self.metrics is True or any(name == entry or (entry.endswith("/") and name.startswith(entry))
                                           for entry in self.metrics)

    def on_error(self, exc: BaseException) -> None:
        self._close("on_error", lambda: self.session.__exit__(type(exc), exc, exc.__traceback__))

    def close(self) -> None:
        self._close("close", lambda: self.session.close())

    def _close(self, where: str, call: Callable[[], Any]) -> None:
        if self.session is not None:
            def run() -> None:
                with cuda_sync_debug_mode(0):
                    call()

            self._guarded(where, run)

    def _guarded(self, where: str, call: Callable[[], Any]) -> None:
        """Run `call`; an `Exception` it raises never reaches training. Before capture starts it leaves capture off
        with one warning; after, it stops capture (`_stop`)."""
        try:
            call()
        except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
            if self.session is None:
                self._off = True
                _say(f"TensorQuill's OLMo-core callback could not start capture in {where} ({_brief(error)}; read "
                     f"against OLMo-core {READ_AGAINST}, running {_version()}), so capture is off for this run; "
                     "training goes on unchanged.", stacklevel=4)
                return
            self._stop(error)

    def _stop(self, error: BaseException) -> None:
        """Stop capture (`Session.stop`, which says so once); the session stays, to be stepped and closed."""
        self._off = True
        try:
            self.session.stop(error)
        except Exception:  # noqa: BLE001
            pass


class _DryRunMetrics(NamedTuple):
    """The names of the metrics OLMo-core's dry-run batch recorded, and the step it recorded them on."""

    step: int
    names: frozenset[str]


def _recorded_name(args: Any, kwargs: Any) -> str | None:
    """The name a call of the trainer's `record_metric` records a value under, read from the call's arguments as
    OLMo-core 2.6.0's `Trainer.record_metric(name, value, reduce_type, namespace, ...)` takes them, whatever is in
    its place (a subclass's method, another tool's `(*args, **kwargs)` pass-through): the name first or `name=`,
    the namespace fourth or `namespace=`, joined as OLMo-core joins them, `<namespace>/<name>` with one slash
    between. None when the name is not text there or the namespace is neither None nor text."""
    name = kwargs["name"] if "name" in kwargs else args[0] if args else None
    namespace = kwargs["namespace"] if "namespace" in kwargs else args[3] if len(args) > 3 else None
    if not isinstance(name, str) or not (namespace is None or isinstance(namespace, str)):
        return None
    return name if namespace is None else f"{namespace.rstrip('/')}/{name.lstrip('/')}"


class OlmoCoreAttentionReader(AttentionReader):
    """The probe's attention reader for OLMo-core's attention modules (`init(..., attention_readers=[...])`, also through
    `TensorQuillCallback`). Each module holding one of OLMo-core's FlashAttention 2, 3 or 4 or Transformer Engine
    backends (`self.backend`), each called causal by OLMo-core 2.6.0, has it replaced for the probe's pass by a PyTorch
    backend that calls `scaled_dot_product_attention` with the same heads, scale and window, and gets its very backend
    object back after the pass. A module holding a backend of another class, which may compute another attention, or
    a window other than `(left, 0)` or none (`(-1, -1)`), the only ones OLMo-core's attention builds, is not switched
    and is named under the probe record's `attention_not_read` with why.

    The PyTorch backend computes the attention the flash backends compute in OLMo-core 2.6.0: causal, the sliding
    window as `(left, 0)` keys around each query, the key and value heads repeated for grouped queries, packed
    QKV split, and document lengths given as `cu_doc_lens` with `max_doc_len` as a mask that keeps each query to its
    own document, with the output flattened over the batch as the flash kernels' variable-length call gives it. What
    it does not compute that way is computed by the module's own backend, and the module is named under the probe
    record's `attention_not_read` with why: a KV cache, `local_k_slice`, document lengths given apart for queries
    and keys, and documents that do not start at each row of the batch or do not cover it. A backend with context
    parallelism on, or with a dropout above 0 (which OLMo-core's FlashAttention 2 backend applies also in eval mode;
    its FlashAttention 3 and 4 backends refuse one when built), is not switched and is named there too. A forward
    another thread makes while the probe runs uses the module's own backend. Read against OLMo-core 2.6.0's
    `olmo_core.nn.attention` and tested on the CPU only, with a backend of the tests' own, of FlashAttention 2's class,
    that makes no `scaled_dot_product_attention` call, since OLMo-core builds only PyTorch's backend without CUDA;
    packed QKV is tested on the backend itself, since OLMo-core builds its fused attention module only with flash_2.
    What FlashAttention 2, 3 and 4 and Transformer Engine compute is read from OLMo-core's calls to them, not run."""

    note = "OLMo-core attention backend switched to PyTorch's scaled_dot_product_attention for the probe"

    def modules(self, model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
        if AttentionBackend is None:
            return []
        found = []
        for name, module in model.named_modules():
            backend = module._modules.get("backend")
            if isinstance(backend, AttentionBackend) and not isinstance(backend, TorchAttentionBackend):
                found.append((name, module))
        return found

    def switch(self, module: torch.nn.Module, unread: Callable[[str], None]) -> Callable[[], None]:
        own = module._modules["backend"]
        if not isinstance(own, _READ_BACKENDS):
            raise RuntimeError(f"its backend is of the class {type(own).__name__}, not one of OLMo-core's FlashAttention 2, 3 or 4 "
                               "or Transformer Engine backends, whose causal calls the probe's PyTorch backend was "
                               "written from")
        window = tuple(own.window_size)
        if window != (-1, -1) and (window[0] < 0 or window[1] != 0):
            raise RuntimeError(f"its backend's window is {window}, which OLMo-core's attention does not build: the "
                               "probe's PyTorch backend computes a window of (left, 0) keys around each query, or none")
        if getattr(own, "cp_enabled", False):
            raise RuntimeError("its backend runs context parallelism, which the probe's PyTorch backend does not")
        if getattr(own, "dropout_p", 0.0):
            raise RuntimeError(f"its backend's dropout_p is {own.dropout_p}, which OLMo-core's FlashAttention 2 backend "
                               "passes to its kernel also in eval mode, and the probe's PyTorch backend applies no "
                               "dropout")
        stand_in = _ProbeTorchBackend(own, unread)
        module.backend = stand_in

        def restore() -> None:
            stand_in.live = False
            module.backend = own

        return restore


class _ProbeTorchBackend(TorchAttentionBackend if TorchAttentionBackend is not None else torch.nn.Module):  # type: ignore[misc]
    """The PyTorch backend `OlmoCoreAttentionReader` puts in a module's place for the probe's pass: its calls on the
    probe's thread while `live` go through `scaled_dot_product_attention`; any other goes to the module's own
    backend, which is held as a plain attribute, not a submodule."""

    def __init__(self, own: Any, unread: Callable[[str], None]) -> None:
        super().__init__(head_dim=own.head_dim, n_heads=own.n_heads, n_kv_heads=own.n_kv_heads, scale=own.scale,
                         window_size=tuple(own.window_size))
        self.__dict__["_own"] = own
        self._unread = unread
        self._thread = threading.get_ident()
        self.live = True

    def forward(self, qkv: Any, cu_doc_lens: Any = None, cu_doc_lens_q: Any = None, cu_doc_lens_k: Any = None,
                max_doc_len: Any = None, max_doc_len_q: Any = None, max_doc_len_k: Any = None,
                local_k_slice: Any = None, kv_cache_manager: Any = None) -> torch.Tensor:
        given = dict(cu_doc_lens=cu_doc_lens, cu_doc_lens_q=cu_doc_lens_q, cu_doc_lens_k=cu_doc_lens_k,
                     max_doc_len=max_doc_len, max_doc_len_q=max_doc_len_q, max_doc_len_k=max_doc_len_k,
                     local_k_slice=local_k_slice, kv_cache_manager=kv_cache_manager)
        own = self.__dict__["_own"]
        if not self.live or threading.get_ident() != self._thread:
            return own(qkv, **given)
        q, k, v = qkv.unbind(2) if isinstance(qkv, torch.Tensor) else qkv
        batch, tokens = q.shape[0], q.shape[1]
        varlen = cu_doc_lens is not None and max_doc_len is not None
        why = _not_reproduced(given, batch, tokens) if varlen or any(
            given[key] is not None for key in ("cu_doc_lens_q", "cu_doc_lens_k", "max_doc_len_q", "max_doc_len_k",
                                               "local_k_slice", "kv_cache_manager")) else None
        if why is not None:
            self._unread(why)
            return own(qkv, **given)
        mask = None
        if varlen or self.window_size != (-1, -1):
            mask = self._build_sliding_window_mask(seq_len_q=tokens, seq_len_kv=tokens, device=q.device,
                                                   window_size=self.window_size)
            if varlen:
                place = torch.arange(batch * tokens, device=q.device)
                doc = (torch.searchsorted(cu_doc_lens.to(q.device, torch.int64), place, right=True) - 1).view(
                    batch, tokens)
                mask = mask & (doc[:, :, None] == doc[:, None, :])
                mask = mask.unsqueeze(1)
        repeat = q.shape[2] // k.shape[2]
        k, v = k.repeat_interleave(repeat, dim=2), v.repeat_interleave(repeat, dim=2)
        att = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                             is_causal=mask is None, scale=self.scale)
        att = att.transpose(1, 2).contiguous()
        return att.view(batch * tokens, *att.shape[2:]) if varlen else att


def _not_reproduced(given: dict[str, Any], batch: int, tokens: int) -> str | None:
    """Why the probe's PyTorch backend would not compute a call as the flash backends do, or None."""
    if given["kv_cache_manager"] is not None:
        return "its backend was called with a KV cache, which the probe's PyTorch backend does not keep"
    if given["local_k_slice"] is not None:
        return "its backend was called with a local_k_slice, which the probe's PyTorch backend does not take"
    if any(given[key] is not None for key in ("cu_doc_lens_q", "cu_doc_lens_k", "max_doc_len_q", "max_doc_len_k")):
        return ("its backend was called with document lengths given apart for queries and keys, which the probe's "
                "PyTorch backend does not take")
    bounds = [int(b) for b in given["cu_doc_lens"].tolist()]
    rows = set(range(0, batch * tokens + 1, tokens))
    if bounds[:1] != [0] or bounds[-1] != batch * tokens or not rows <= set(bounds):
        return (f"its backend was called with document lengths ({len(bounds) - 1} documents) that do not start at each "
                f"of the batch's {batch} rows of {tokens} tokens or do not cover them, which the probe's PyTorch "
                "backend does not take")
    return None


def _version() -> str:
    try:
        from olmo_core.version import VERSION

        return f"OLMo-core {VERSION}"
    except Exception:  # noqa: BLE001
        return "an OLMo-core whose version could not be read"
