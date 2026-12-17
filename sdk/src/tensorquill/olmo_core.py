"""OLMo-core callback: `trainer.add_callback("tensorquill", TensorQuillCallback(...))` on a built trainer.

OLMo-core is imported only by this module, so the core SDK keeps no dependency on it. It was read and tested
against OLMo-core 2.6.0 (`READ_AGAINST`) on Dec 16, 2026, on the CPU of an arm64 Mac (macOS) with Python 3.12 and
PyTorch 2.11.0; not on a GPU.
"""

from __future__ import annotations

from typing import Any, Callable, ClassVar

import torch
from olmo_core.train.callbacks import Callback

try:
    from olmo_core.utils import cuda_sync_debug_mode
except ImportError:  # an OLMo-core without it: CUDA's sync-debug mode is left as it is
    from contextlib import nullcontext as cuda_sync_debug_mode  # type: ignore[assignment]
try:
    from olmo_core.optim import SkipStepAdamW
except ImportError:  # an OLMo-core without it: no reader is registered for it
    SkipStepAdamW = None

from .capture import init
from .capture_updates import SkipStepAdamWReader
from .tracker import _brief, _say

READ_AGAINST = "2.6.0"

_METHODS = ("pre_train", "pre_epoch", "pre_step", "pre_optim_step", "post_train_batch", "on_error", "close")
_TOTAL_NORM = "optim/total grad norm"


class TensorQuillCallback(Callback):
    """Record an OLMo-core training run with TensorQuill, through the same calls a plain PyTorch loop makes.

    Add it to the trainer once it is built, `trainer.add_callback("tensorquill", TensorQuillCallback())`, not to the
    `TrainerConfig`: a callback in the config enters the config that OLMo-core saves with the run, which an
    experiment that compares configs at a resume would then refuse. Keyword arguments go to `tensorquill.init`
    (`run_id=`, `every=`, `capture=`, ...), except `auto_step`, which is this callback's own.

    - **Start.** Capture starts in `pre_train`, after OLMo-core has loaded any checkpoint and before its dry-run
      batch, the model's first call; `start_step` defaults to the trainer's `global_step` there. The priority (100)
      is above every OLMo-core callback's (evaluators 0, the checkpointer 1, the model merger 2), so the hooks are
      on before an evaluator's `eval_on_startup` forward. A fit that fails while it loads its checkpoint, before
      `pre_train`, opens no session.
    - **Dry run.** OLMo-core's dry-run batch, a forward and backward on random token ids between `pre_train` and
      the first epoch, is the model's first call, so on a compiled model the hooks are traced in it; it is no step.
      `pre_train` opens `session.not_a_step()` after `init` and the first `pre_epoch` ends it, so nothing of the
      dry run (an `eval_on_startup` evaluation's forwards included) reaches the first record. A fit that ends before
      any epoch (an error in the dry run, or nothing left to train) ends it when the session closes.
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
      It is read at the flush, never here. An optimizer without such an attribute gives nothing.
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

    Not yet carried: the trainer's metrics, evaluation phases, and checkpoint saves and loads.
    """

    priority: ClassVar[int] = 100

    def __init__(self, **init_kwargs: Any) -> None:
        self.init_kwargs = init_kwargs
        self.session: Any = None
        self._off = False
        self._started = False
        self._grads_at: int | None = None
        self._stepped_at: int | None = None
        self._dry_run: Any = None
        self._microbatches: tuple[int, int] | None = None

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
        if sum(cb is self for cb in ours) > 1:
            _say("TensorQuill: the same TensorQuill callback was added to this trainer under more than one name; "
                 "it records once.", stacklevel=4)
        kwargs = dict(self.init_kwargs)
        kwargs.setdefault("start_step", self.trainer.global_step)
        if kwargs.get("updates") and SkipStepAdamW is not None:
            kwargs["update_adapters"] = {SkipStepAdamW: SkipStepAdamWReader(), **dict(kwargs.get("update_adapters") or {})}
        self.session = init(self.trainer.train_module.model, auto_step=False, **kwargs)
        if self.session.updates:
            self.trainer.train_module.optim.register_step_post_hook(self._read_updates)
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
        rates = skipped = microbatches = None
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
                skipped = flag if isinstance(flag, torch.Tensor) else None
            except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
                self._stop(error)
        with cuda_sync_debug_mode(0):
            self.session.step(step=step, lr=rates, skipped=skipped, microbatches=microbatches)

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


def _version() -> str:
    try:
        from olmo_core.version import VERSION

        return f"OLMo-core {VERSION}"
    except Exception:  # noqa: BLE001
        return "an OLMo-core whose version could not be read"
