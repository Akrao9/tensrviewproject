"""Hugging Face `Trainer` callback: `Trainer(..., callbacks=[TensorQuillCallback(...)])`.

Transformers and Accelerate are imported only by this module, so the core SDK keeps no
dependency on them. `SFTTrainer` and the other TRL trainers subclass `Trainer` and take
the same callback.
"""

from __future__ import annotations

import atexit
import collections
import inspect
import math
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from transformers import TrainerCallback
from transformers.trainer_callback import CallbackHandler

from .. import router_registry as _router_registry
from .accelerator import Watch, watch_accelerator
from ..capture import Session, init
from ..data import (
    _FIFO_LIMIT,
    _Fifo,
    _plain_copy,
    _sampler_info,
    batch_token_stats,
    dataset_info,
)
from ..disabled import DisabledSession
from ..resume_config import build_config
from ..reply_endings import reply_endings_for


class TensorQuillCallback(TrainerCallback):
    """Start TensorQuill when training starts and stop it when training ends.

    - **Model.** `Trainer` compiles the model (`torch_compile=True`) before any callback
      runs, but the compiled forward is traced on its first call, so hooks added in
      `on_train_begin` are part of it.
    - **Run ID.** `Trainer` starts the W&B or MLflow run on the main process only. `init`
      reads it there and shares it, with where it came from, with every rank through the
      process group's store (no collective, nothing on a GPU), so every rank writes under one
      run. A `run_id=` given to the callback goes to `init` as it is: with several ranks,
      rank 0's wins.
    - **Steps** start at `state.global_step`, so a resumed run continues the numbering,
      and are counted from optimizer steps, as `global_step` is.
    - **Mixed precision.** Accelerate's `GradScaler`, when it has one, is passed as
      `scaler=`, so steps the scaler skips are counted and marked.
    - **Clipping and loss.** `Trainer` clips and back-propagates through its
      `Accelerator`, and gives callbacks neither value. While a session is open the
      callback watches the `Accelerator`
      (`tensorquill.integrations.accelerator.watch_accelerator`) to
      record the gradient norm before clipping and the loss, as `loss_name`, for each
      optimizer step (the sum over gradient-accumulation microbatches of the loss
      `Trainer` back-propagates, which is their mean). Both stay tensors on the device,
      with no sync. `loss_name=None` turns the loss off.
    - **Data wait.** The host time spent fetching each step's batches from the `DataLoader`
      under Accelerate's `DataLoaderShard`, before the batch is moved to the device, is
      recorded as `data_wait` (`tensorquill.datawait`). `data_wait=False` turns it off.
    - **Evaluations** are a pause (the "eval" phase): their loader time is not training's
      `data_wait`, and what is logged during them is on the step they followed. With several
      evaluation datasets (`eval_dataset={"a": ..., "b": ...}`) that holds for all of them: the
      pause ends at the last one's `on_evaluate`. `eval_on_start`'s evaluation, before any step,
      is the pause `"baseline"`: its loader time is not step 0's either.
    - **Resumes.** The checkpoint folder a resumed `train()` loaded is recorded (`checkpoint_files`,
      with the model's tensors compared): the one given to `train(resume_from_checkpoint=...)`,
      else `TrainingArguments.resume_from_checkpoint`, else `<output_dir>/checkpoint-<global_step>`.
      With `resume_config=True` (off by default) each save writes the effective configuration
      (`trainer_config`) to a sidecar in its folder and a resume compares the folder's with the one
      in force after the Trainer loaded the optimizer and scheduler (`resume_config_mismatch`).

    - **A `train()` that raises.** `Trainer` has no event for it (it calls `on_train_end`
      only at the end of a finished loop), so the session stays open after the raise: the
      newest step is still held and the file has no end marker. It is closed by the first of
      `callback.close()`, the next `train()` and the end of the process (an `atexit` hook that
      is there only while a session is open). Each of these closes it as raised, since
      `on_train_end` was not reached: the end marker's `outcome` is `"raised"`, with the
      exception's type when it can be told for this `train()` (one being handled where
      `close()` is called, as in `except:` or `finally:`, or the uncaught one the process ends
      with) and `TrainEndNotReached` otherwise. Nothing is raised into the program and the
      exception is not touched; in a process that goes on (a notebook, a caught
      `KeyboardInterrupt`), call `callback.close()` to close it at once.
    - **A `close()` made on purpose while training runs** (from another callback, from
      `compute_loss`, or from another thread while `train()` is under way) is a clean close:
      the end marker's `outcome` is `"closed"`, and the steps after it are not recorded. A
      `close()` is taken as made during training when the `train()` that opened the session is
      still running on one of the process's threads; when that cannot be read, it is closed
      as raised, as above.

    - **Reply terminators.** `reply_endings=` (a `tensorquill.reply_endings.ReplyEndings`, opt-in) counts, in each
      microbatch the `Trainer` trains on, the assistant replies whose terminator is or is not a loss target
      (`reply_terminator_masked`). The batches hold `input_ids`, `attention_mask` and `labels` (TRL's collator drops
      its masks), so the replies are found by `reply_start=` (the template's assistant header) or `sequence_end=True`.

    Other keyword arguments go to `tensorquill.init`, for example `routers=`, `capture=`
    or `probe=`.
    """

    def __init__(
        self,
        *,
        loss_name: str | None = "train/loss",
        batch_stats: bool = False,
        batch_refs: bool = False,
        shift_labels: bool | None = None,
        ignore_index: int = -100,
        pad_token_id: int | None = None,
        dataset_revision: str | None = None,
        dataset_name: str | None = None,
        ids: Callable[[Any], Any] | None = None,
        resume_config: bool = False,
        reply_endings: Any = None,
        **init_kwargs: Any,
    ) -> None:
        self.loss_name = loss_name
        self.reply_endings = reply_endings
        self.batch_stats = bool(batch_stats)
        self.batch_refs = bool(batch_refs)
        self.shift_labels = shift_labels
        self.ignore_index = int(ignore_index)
        self.pad_token_id = pad_token_id
        self.dataset_revision = dataset_revision
        self.dataset_name = dataset_name
        self.ids = ids
        self.init_kwargs = init_kwargs
        self.resume_config = resume_config is True
        self.session: Session | None = None
        self._watch: Watch | None = None
        self._batch_watch: _TrainerBatchWatch | None = None
        self._training: tuple[int, Any] | None = None
        self._trainer: Any = None
        self._pid: int | None = None

    def on_train_begin(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        optimizer: Any = None,
        train_dataloader: Any = None,
        **_: Any,
    ) -> None:
        self._close()
        kwargs = dict(self.init_kwargs)
        scaler = getattr(optimizer, "scaler", None)
        if scaler is not None:
            kwargs.setdefault("scaler", scaler)
        kwargs.setdefault("start_step", state.global_step)
        kwargs.setdefault("data_wait", True)
        if "routers" not in kwargs and model is not None and _router_registry.is_registered(model):
            kwargs["routers"] = "auto"
        self.session = init(model, **kwargs)
        if isinstance(self.session, DisabledSession):
            return
        self._watch = watch_accelerator(self.session, loss_name=self.loss_name, checkpoints=False, data_wait=False)
        self._training, self._trainer, given, resume_state = _training_frame(self)
        if (self.batch_stats or self.batch_refs or self.reply_endings is not None) and self._trainer is not None:
            start_epoch, skip_batches = _resume_position(args, state, given, resume_state)
            self._batch_watch = _TrainerBatchWatch(
                self.session,
                self._trainer,
                train_dataloader=train_dataloader,
                model=model,
                batch_stats=self.batch_stats,
                batch_refs=self.batch_refs,
                shift_labels=self.shift_labels,
                ignore_index=self.ignore_index,
                pad_token_id=self.pad_token_id,
                dataset_revision=self.dataset_revision,
                dataset_name=self.dataset_name,
                ids=self.ids,
                start_epoch=start_epoch,
                skip_batches=skip_batches,
                reply_endings=self.reply_endings,
            )
        self._pid = os.getpid()
        atexit.register(self._at_exit)
        if state.global_step > 0:
            if given is None:
                given = getattr(args, "resume_from_checkpoint", None)
            folder = _checkpoint_folder(args, state, given)
            if folder is not None:
                self.session.checkpoint_files(folder, event="load", **_config_given(
                    self.resume_config, args, state, optimizer, _.get("lr_scheduler"), model))
        if getattr(args, "eval_on_start", False) is True:
            self.session.set_phase(_BASELINE)

    def _expect_pause(self, control: Any) -> None:
        if self.session is None:
            return
        if getattr(control, "should_evaluate", False):
            self.session.set_phase("eval")
        elif getattr(control, "should_save", False):
            self.session.set_phase("checkpoint")

    def on_epoch_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if self._batch_watch is not None:
            self._batch_watch.on_epoch_begin()

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        self._expect_pause(control)

    def on_epoch_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        self._expect_pause(control)

    def on_prediction_step(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if self.session is not None:
            self.session.tick()

    def on_step_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if (self.session is not None and not isinstance(self.session, DisabledSession)
                and self.session._phase in ("eval", _BASELINE)):
            self.session.set_phase("train")

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: Any = None, **_: Any) -> None:
        if self.session is None or isinstance(self.session, DisabledSession):
            return
        paused = self.session._phase
        try:
            values = _evaluation_scalars(metrics)
            if values:
                if self.session._phase != "eval":
                    self.session.set_phase("eval")
                if self.session._newest_scalars() is None:
                    self.session.log(values, step=self.session._suggested_step())
                else:
                    self.session.log(values)
        except Exception:  # noqa: BLE001  nothing here may stop the Trainer
            pass
        if _more_datasets_follow(self._trainer, metrics):
            self.session.set_phase(paused if paused != "train" else "eval")
            return
        self.session.set_phase("checkpoint" if getattr(control, "should_save", False) else "train")

    def on_save(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if self.session is not None:
            self.session.set_phase("train")
            folder = _checkpoint_folder(args, state)
            if folder is not None:
                self.session.checkpoint_files(folder, event="save", **_config_given(
                    self.resume_config, args, state, _.get("optimizer"), _.get("lr_scheduler"), _.get("model")))

    def on_train_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        self._training = None
        best = getattr(state, "best_model_checkpoint", None)
        if (self.session is not None and not isinstance(self.session, DisabledSession)
                and getattr(args, "load_best_model_at_end", False) is True and isinstance(best, str)):
            self.session.checkpoint_files(best, event="load")
        self._close()

    def close(self) -> None:
        """Write what was captured and stop. Safe to call twice; never raises.

        Called while the `train()` that opened the session is still running (on any thread), it
        is a close made on purpose: a clean close, `outcome: "closed"`. Called after that
        `train()` stopped without reaching `on_train_end` (so it raised), it closes the session
        as raised: the end marker names the exception being handled where `close()` is called,
        or the uncaught one the process ends with, when that exception came out of this
        `train()`, and `TrainEndNotReached` otherwise."""
        self._close(on_purpose=self.session is not None and self._train_running())

    def _close(self, on_purpose: bool = False) -> None:
        """`close()`, from the callback's own events and the exit hook too, which are never a close
        made on purpose during training (`on_purpose`): the next `train()`'s `on_train_begin`
        closes the one before, and at exit no `train()` is left running."""
        raised = self.session is not None and self._training is not None and not on_purpose
        exception = self._stopped_by() if raised else None
        self._training = self._trainer = None
        if self._pid is not None:
            self._pid = None
            try:
                atexit.unregister(self._at_exit)
            except Exception:  # noqa: BLE001  nothing here may stop the program
                pass
        if self._batch_watch is not None:
            batch_watch, self._batch_watch = self._batch_watch, None
            batch_watch.close()
        if self._watch is not None:
            watch, self._watch = self._watch, None
            watch.close()
        if self.session is not None:
            session, self.session = self.session, None
            session.close(_exception=exception)

    def _at_exit(self) -> None:
        """The process ends with a session open: its `train()` raised and nothing closed it."""
        if self._pid != os.getpid():
            return
        try:
            self._close()
        except BaseException:  # noqa: BLE001  a second Ctrl-C during the close: the exit goes on
            pass

    def _train_running(self) -> bool:
        """Whether the `train()` that opened the session is still running, on this thread or
        another: its frame (`_training`) is on a thread's stack, with the same `self`. False when
        the frame could not be read, or on any error."""
        training = self._training
        if training is None or training[1] is None:
            return False
        frame = None
        try:
            frames = [inspect.currentframe(), *sys._current_frames().values()]
            for frame in frames:
                while frame is not None:
                    if (id(frame) == training[0] and frame.f_code is training[1]
                            and (self._trainer is None or frame.f_locals.get("self") is self._trainer)):
                        return True
                    frame = frame.f_back
        except Exception:  # noqa: BLE001  not known: closed as raised, never stops the program
            return False
        finally:
            del frame
            frames = None
        return False

    def _stopped_by(self) -> BaseException:
        """The exception that ended this `train()`, if one can be told, else `TrainEndNotReached`.

        One is named only if its traceback passes through the frame that called
        `on_train_begin` (`_training`): the one being handled where `close()` is called
        (`sys.exc_info()`, set in `except:` and `finally:`), then the last uncaught one
        (`sys.last_exc`, `sys.last_value` before Python 3.12: set by the interpreter for the
        exception a script ends with, and by IPython for the last one it showed). With each, the
        exceptions it was raised from or during are looked at too. A `train()` called again
        after a caught raise has a frame of its own, so an older exception is not named."""
        try:
            seen: set[int] = set()
            for candidate in (sys.exc_info()[1], getattr(sys, "last_exc", None), getattr(sys, "last_value", None)):
                while isinstance(candidate, BaseException) and id(candidate) not in seen:
                    seen.add(id(candidate))
                    if _passed_through(candidate, self._training):
                        return candidate
                    candidate = candidate.__cause__ or candidate.__context__
        except Exception:  # noqa: BLE001  nothing here may stop the program
            pass
        return TrainEndNotReached("train() did not reach on_train_end, and what stopped it is not known here")


class TrainEndNotReached(Exception):
    """The type an end marker names when a `TensorQuillCallback` session was closed after its
    `train()` stopped before `on_train_end`, and the exception that stopped it could not be
    told (it was caught and is no longer being handled, or the process ended by `sys.exit()`).
    It is never raised: it says the run ended by a raise of an unknown type, not a clean end."""


_BASELINE = "baseline"

_UNKNOWN_FRAME: tuple[int, Any] = (0, None)


def _training_frame(callback: TensorQuillCallback) -> tuple[tuple[int, Any], Any, Any, dict[str, Any]]:
    """The frame that called `on_train_begin` through the `Trainer`'s `CallbackHandler`
    (`Trainer._inner_training_loop`, or what called the callback directly), as (id, code),
    or `_UNKNOWN_FRAME`; that frame's `self` (the `Trainer`), or None; its
    `resume_from_checkpoint`, or None; and its resume position (`epochs_trained`,
    `steps_trained_in_current_epoch`) when present.

    The last two come from `Trainer._inner_training_loop`: `train()` resolves
    `resume_from_checkpoint=True` to the newest checkpoint under `output_dir` and computes
    `(epochs_trained, steps_trained_in_current_epoch)` before `on_train_begin`, and nothing the
    callbacks are given holds them directly. A loop with no such locals gives None / `{}`. The
    frame itself is not kept, so its other locals are not held after a raise."""
    handler = CallbackHandler.call_event.__code__.co_filename
    frame = inspect.currentframe()
    try:
        while frame is not None and (
            frame.f_code.co_filename == handler or frame.f_locals.get("self") is callback
            or frame.f_code is _training_frame.__code__
        ):
            frame = frame.f_back
        if frame is None:
            return _UNKNOWN_FRAME, None, None, {}
        local = frame.f_locals
        resume_state = {
            "epochs_trained": local.get("epochs_trained"),
            "steps_trained_in_current_epoch": local.get("steps_trained_in_current_epoch"),
        }
        return (id(frame), frame.f_code), local.get("self"), local.get("resume_from_checkpoint"), resume_state
    except Exception:  # noqa: BLE001  without it, an exception is not named: TrainEndNotReached
        return _UNKNOWN_FRAME, None, None, {}
    finally:
        del frame


def _pos_int(value: Any) -> int:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _resume_position(args: Any, state: Any, given: Any, resume_state: Mapping[str, Any]) -> tuple[int, int]:
    """`(start_epoch, skip_batches)` for the first epoch of this `train()` call, matching
    `Trainer._init_training_state` and `Trainer._run_epoch` on checkpoint resume."""
    epochs_trained = resume_state.get("epochs_trained")
    if isinstance(epochs_trained, int) and not isinstance(epochs_trained, bool) and epochs_trained >= 0:
        start_epoch = epochs_trained
    else:
        resumed = given is not None or _pos_int(getattr(state, "global_step", None)) > 0
        raw_epoch = getattr(state, "epoch", None) if resumed else None
        if (
            isinstance(raw_epoch, (int, float))
            and not isinstance(raw_epoch, bool)
            and math.isfinite(raw_epoch)
            and raw_epoch >= 0
        ):
            start_epoch = int(math.floor(raw_epoch))
        else:
            start_epoch = 0
    ignore_skip = bool(getattr(args, "ignore_data_skip", False))
    steps_trained = _pos_int(resume_state.get("steps_trained_in_current_epoch"))
    skip_batches = steps_trained if (given is not None and not ignore_skip and steps_trained > 0) else 0
    return start_epoch, skip_batches


def _passed_through(exception: BaseException, training: tuple[int, Any] | None) -> bool:
    """Whether `exception`'s traceback passes through the frame `training` names."""
    if training is None or training[1] is None:
        return False
    tb = exception.__traceback__
    while tb is not None:
        if id(tb.tb_frame) == training[0] and tb.tb_frame.f_code is training[1]:
            return True
        tb = tb.tb_next
    return False


_BOOKKEEPING = ("_runtime", "_samples_per_second", "_steps_per_second", "_tokens_per_second",
                "_model_preparation_time")


def _evaluation_scalars(metrics: Any) -> dict[str, int | float]:
    """The numbers among the metrics `Trainer.evaluate` gives `on_evaluate`, under the names the
    `Trainer`'s own loggers use (`rewrite_logs` in `transformers/integrations/integration_utils.py`:
    `eval_x` as `eval/x`, `test_x` as `test/x`, anything else as `train/x`), so a value a W&B logger
    also logs is the same key. Left out: the bookkeeping (`epoch`, run times, rates), `bool`, and
    anything that is not an `int` or a `float` (the `Trainer` has already turned tensors and NumPy
    values into Python numbers)."""
    if not isinstance(metrics, Mapping):
        return {}
    out: dict[str, int | float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key or key == "epoch" or key.endswith(_BOOKKEEPING):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if isinstance(value, int) and not -(2**63) <= value < 2**63:
            continue
        if key.startswith("eval_"):
            name = "eval/" + key[len("eval_"):]
        elif key.startswith("test_"):
            name = "test/" + key[len("test_"):]
        else:
            name = "train/" + key
        out[name] = value
    return out


def _more_datasets_follow(trainer: Any, metrics: Any) -> bool:
    """Whether the evaluation `metrics` (what `on_evaluate` was given) end is one of several datasets
    of `trainer.eval_dataset` with another still to be evaluated. `Trainer.evaluate` loops over a
    dictionary in its order, naming each one's metrics `eval_<name>_...`, and always with
    `eval_<name>_runtime` (`speed_metrics`). The `Trainer` is the one the callback holds from
    `on_train_begin`; with none, or anything not so, False: the evaluation is taken to be over."""
    try:
        datasets = getattr(trainer, "eval_dataset", None)
        if not isinstance(datasets, Mapping) or len(datasets) < 2 or not isinstance(metrics, Mapping):
            return False
        names = [str(name) for name in datasets]
        for key in metrics:
            if isinstance(key, str) and key.startswith("eval_") and key.endswith("_runtime"):
                name = key[len("eval_"):-len("_runtime")]
                if name in names:
                    return names.index(name) < len(names) - 1
        return False
    except Exception:  # noqa: BLE001  nothing here may stop the Trainer
        return False


def _checkpoint_folder(args: Any, state: Any, given: Any = None) -> Path | None:
    """The folder the `Trainer` saved to or resumed from: `given`, else `<output_dir>/checkpoint-<global_step>`."""
    if isinstance(given, (str, os.PathLike)) and Path(given).is_dir():
        return Path(given)
    output = getattr(args, "output_dir", None)
    step = getattr(state, "global_step", None)
    if output is None or step is None:
        return None
    folder = Path(output) / f"checkpoint-{step}"
    return folder if folder.is_dir() else None


def _trainer_shift_labels(trainer: Any, model: Any, explicit: bool | None) -> bool:
    """Match the model / Hugging Face `Trainer`'s actual loss target alignment.

    Checks `is_encoder_decoder` (unshifted), `trainer._loss_shifts_labels`, and the model's
    resolved `loss_function` (`ForCausalLMLoss`, which catches causal LMs like `GPT2LMHeadModel`
    whose `loss_type` is `None` so `Trainer._loss_shifts_labels` reads False even though
    `forward()` falls back to `ForCausalLMLoss`)."""
    if explicit is not None:
        return bool(explicit)
    target = model
    if hasattr(target, "module"):
        target = target.module
    if hasattr(target, "_orig_mod"):
        target = target._orig_mod
    if hasattr(target, "get_base_model") and hasattr(target, "peft_config"):
        try:
            target = target.get_base_model()
        except Exception:  # noqa: BLE001
            pass
    config = getattr(target, "config", None)
    if getattr(config, "is_encoder_decoder", False):
        return False
    if getattr(trainer, "_loss_shifts_labels", None) is True:
        return True
    loss_fn = getattr(target, "loss_function", None)
    loss_fn_name = getattr(loss_fn, "__name__", None)
    if isinstance(loss_fn_name, str):
        return loss_fn_name == "ForCausalLMLoss"
    loss_type = getattr(target, "loss_type", None)
    if isinstance(loss_type, str):
        return "CausalLM" in loss_type
    name = type(target).__name__
    return "CausalLM" in name or "LMHead" in name


def _trainer_pad_token_id(trainer: Any, model: Any, explicit: int | None) -> int | None:
    if explicit is not None:
        return explicit
    for holder in (
        getattr(trainer, "processing_class", None),
        getattr(trainer, "tokenizer", None),
        getattr(model, "config", None),
    ):
        pad = getattr(holder, "pad_token_id", None)
        if isinstance(pad, int) and not isinstance(pad, bool):
            return pad
    return None


def _unwrap_batch_sampler(loader: Any) -> Any:
    """Find the batch sampler (or sampler) that yields per-batch sample indices for a plain
    `DataLoader` or an Accelerate `DataLoaderShard`."""
    if loader is None:
        return None
    base = getattr(loader, "base_dataloader", None)
    target_loader = base if base is not None else loader
    if getattr(target_loader, "in_order", True) is False:
        return None
    bs = getattr(target_loader, "batch_sampler", None)
    return bs if bs is not None else getattr(target_loader, "sampler", None)


class _TrainerBatchWatch:
    """Opt-in batch and loss-mask attribution for Hugging Face `Trainer` / TRL `SFTTrainer`.

    Hooks `trainer.get_batch_samples` (pairing prefetched/accumulated microbatches with their
    sampler indices in exact yield order, accounting for `DataLoaderShard.skip_batches`) and
    `trainer.training_step` (noting each microbatch into `session.data(...)` at the exact
    optimizer step that executes it). Everything is restored on `close()`, and errors never
    propagate into training.
    """

    def __init__(
        self,
        session: Session,
        trainer: Any,
        *,
        train_dataloader: Any,
        model: Any,
        batch_stats: bool,
        batch_refs: bool,
        shift_labels: bool | None,
        ignore_index: int,
        pad_token_id: int | None,
        dataset_revision: str | None,
        dataset_name: str | None,
        ids: Callable[[Any], Any] | None,
        start_epoch: int = 0,
        skip_batches: int = 0,
        reply_endings: Any = None,
    ) -> None:
        self._session = session
        self._trainer = trainer
        self._reply_endings = reply_endings
        self._loader = train_dataloader
        self._batch_stats = batch_stats
        self._batch_refs = batch_refs
        self._shift_labels = _trainer_shift_labels(trainer, model, shift_labels)
        self._ignore_index = ignore_index
        self._pad_token_id = _trainer_pad_token_id(trainer, model, pad_token_id)
        self._ids = ids
        ds = getattr(trainer, "train_dataset", None)
        if ds is None and train_dataloader is not None:
            ds = getattr(train_dataloader, "dataset", None)
        self._dataset = dataset_info(ds, revision=dataset_revision, name=dataset_name)
        base_loader = getattr(train_dataloader, "base_dataloader", None) or train_dataloader
        self._sampler, self._shuffle, self._data_rank = (
            _sampler_info(base_loader) if base_loader is not None else (None, None, None)
        )
        self._start_epoch = start_epoch if isinstance(start_epoch, int) and not isinstance(start_epoch, bool) and start_epoch >= 0 else 0
        self._first_epoch = True
        self._resume_skip = _pos_int(skip_batches)
        self._epoch = -1
        self._batch_index = 0
        self._fifo: _Fifo | None = None
        self._skip_pending = 0
        self._pending: dict[int, dict[str, Any]] = {}
        self._pending_order: collections.deque[int] = collections.deque()

        self._sampler_target: Any = None
        self._sampler_orig_cls: type | None = None
        if ids is None and train_dataloader is not None:
            target = _unwrap_batch_sampler(train_dataloader)
            if target is not None:
                self._install_sampler_tap(target)

        self._had_gbs = "get_batch_samples" in trainer.__dict__
        self._orig_gbs = trainer.__dict__.get("get_batch_samples")
        self._bound_gbs = getattr(trainer, "get_batch_samples", None)
        if callable(self._bound_gbs):
            orig_gbs = self._bound_gbs

            def wrapped_get_batch_samples(epoch_iterator: Any, num_batches: Any, *a: Any, **kw: Any) -> Any:
                result = orig_gbs(epoch_iterator, num_batches, *a, **kw)
                try:
                    if isinstance(result, tuple) and len(result) >= 1 and isinstance(result[0], list):
                        self._on_batch_samples(result[0])
                except Exception:  # noqa: BLE001
                    pass
                return result

            trainer.get_batch_samples = wrapped_get_batch_samples

        self._had_ts = "training_step" in trainer.__dict__
        self._orig_ts = trainer.__dict__.get("training_step")
        self._bound_ts = getattr(trainer, "training_step", None)
        if callable(self._bound_ts):
            orig_ts = self._bound_ts

            def wrapped_training_step(m: Any, inputs: Any, *a: Any, **kw: Any) -> Any:
                try:
                    self._on_training_step(inputs)
                except Exception:  # noqa: BLE001
                    pass
                return orig_ts(m, inputs, *a, **kw)

            trainer.training_step = wrapped_training_step

    def _install_sampler_tap(self, target: Any) -> None:
        base = type(target)
        watch = self

        def __iter__(self_sampler: Any) -> Any:
            fifo = _Fifo()
            watch._fifo = fifo
            skip_left = watch._skip_pending
            watch._skip_pending = 0
            for item in base.__iter__(self_sampler):
                if skip_left > 0:
                    skip_left -= 1
                    yield item
                    continue
                if not fifo.lost:
                    if len(fifo.items) >= _FIFO_LIMIT:
                        fifo.lost = True
                        fifo.items.clear()
                    else:
                        fifo.items.append(item)
                yield item

        def __reduce_ex__(self_sampler: Any, protocol: Any) -> Any:
            return _plain_copy(self_sampler, base).__reduce_ex__(protocol)

        tap_cls = type(
            base.__name__,
            (base,),
            {"__slots__": (), "__iter__": __iter__, "__reduce_ex__": __reduce_ex__, "__qualname__": base.__qualname__},
        )
        try:
            target.__class__ = tap_cls
        except (TypeError, AttributeError):
            return
        self._sampler_target = target
        self._sampler_orig_cls = base

    def on_epoch_begin(self) -> None:
        if self._first_epoch:
            self._first_epoch = False
            self._epoch = self._start_epoch
            resume_skip = self._resume_skip
            self._resume_skip = 0
        else:
            self._epoch += 1
            resume_skip = 0
        self._pending.clear()
        self._pending_order.clear()
        loader_skip = _pos_int(getattr(self._loader, "skip_batches", 0))
        sampler_skip = _pos_int(getattr(self._sampler_target, "skip_batches", 0))
        effective_skip = resume_skip if resume_skip > 0 else max(loader_skip, sampler_skip)
        self._batch_index = effective_skip
        self._skip_pending = resume_skip if resume_skip > 0 else (loader_skip if sampler_skip == 0 else 0)

    def _pop_indices(self, batch: Any) -> Any:
        if self._ids is not None:
            return self._ids(batch)
        fifo = self._fifo
        if fifo is None or fifo.lost:
            return None
        while self._skip_pending > 0 and fifo.items:
            fifo.items.popleft()
            self._skip_pending -= 1
        return fifo.items.popleft() if fifo.items else None

    def _on_batch_samples(self, batch_samples: list[Any]) -> None:
        if self._epoch < 0:
            self.on_epoch_begin()
        while len(self._pending_order) > 512:
            old = self._pending_order.popleft()
            self._pending.pop(old, None)
        for batch in batch_samples:
            indices = self._pop_indices(batch)
            bidx = self._batch_index
            self._batch_index += 1
            stats = None
            if self._batch_stats and isinstance(batch, Mapping):
                stats = batch_token_stats(
                    batch,
                    shift_labels=self._shift_labels,
                    ignore_index=self._ignore_index,
                    pad_token_id=self._pad_token_id,
                    defer_device=True,
                )
            reply = (reply_endings_for(batch, self._reply_endings, pad_token_id=self._pad_token_id)
                     if self._reply_endings is not None else None)
            key = id(batch)
            self._pending[key] = {
                "indices": indices,
                "batch_index": bidx,
                "epoch": self._epoch,
                "sampler_epoch": getattr(self._sampler, "epoch", None) if self._sampler is not None else None,
                "stats": stats,
                "reply": reply,
            }
            self._pending_order.append(key)

    def _on_training_step(self, inputs: Any) -> None:
        meta = self._pending.pop(id(inputs), None)
        if meta is None and self._pending_order:
            while self._pending_order:
                cand = self._pending_order.popleft()
                meta = self._pending.pop(cand, None)
                if meta is not None:
                    break
        indices = meta["indices"] if meta is not None else (self._ids(inputs) if self._ids is not None else None)
        bidx = meta["batch_index"] if meta is not None else None
        epoch = meta["epoch"] if meta is not None else (self._epoch if self._epoch >= 0 else 0)
        sampler_epoch = (
            meta["sampler_epoch"] if meta is not None
            else (getattr(self._sampler, "epoch", None) if self._sampler is not None else None)
        )
        stats = meta["stats"] if (meta is not None and meta["stats"] is not None) else None
        if self._batch_stats and stats is None:
            stats = batch_token_stats(
                inputs,
                shift_labels=self._shift_labels,
                ignore_index=self._ignore_index,
                pad_token_id=self._pad_token_id,
                defer_device=True,
            )
        reply = meta.get("reply") if meta is not None else None
        if reply is None and self._reply_endings is not None:
            reply = reply_endings_for(inputs, self._reply_endings, pad_token_id=self._pad_token_id)
        self._session.data(
            indices,
            epoch=epoch,
            sampler_epoch=sampler_epoch,
            shuffle=self._shuffle,
            data_rank=self._data_rank,
            token_stats=stats,
            batch_ref=self._batch_refs,
            batch_index=bidx,
            dataset=self._dataset,
            reply_counts=reply,
        )

    def close(self) -> None:
        trainer = self._trainer
        if trainer is not None:
            if callable(self._bound_gbs):
                if self._had_gbs:
                    trainer.get_batch_samples = self._orig_gbs
                else:
                    trainer.__dict__.pop("get_batch_samples", None)
            if callable(self._bound_ts):
                if self._had_ts:
                    trainer.training_step = self._orig_ts
                else:
                    trainer.__dict__.pop("training_step", None)
            self._trainer = None
        if self._sampler_target is not None and self._sampler_orig_cls is not None:
            try:
                self._sampler_target.__class__ = self._sampler_orig_cls
            except (TypeError, AttributeError):
                pass
            self._sampler_target = self._sampler_orig_cls = None
        self._pending.clear()
        self._pending_order.clear()


_TRAINER_DEFAULTS = {"grad_accum": "gradient_accumulation_steps", "micro_batch_size": "per_device_train_batch_size",
                     "max_grad_norm": "max_grad_norm", "scheduler": "lr_scheduler_type", "warmup_steps": "warmup_steps"}


def trainer_config(args: Any, state: Any, *, optimizer: Any = None, lr_scheduler: Any = None,
                   model: Any = None) -> dict[str, Any]:
    """The effective configuration of a `Trainer` for `resume_config=` (`resume_config.build_config`): the
    optimizer's family and each group's hyperparameters, its configured learning rate (`initial_lr`, restored by
    `load_state_dict` at a resume) and the model's dtype, read from the live objects; the scheduler policy
    (`lr_scheduler_type`, since the Trainer's schedules are all `LambdaLR`), its warm-up steps
    (`get_warmup_steps`) and total steps (`state.max_steps`), the accumulation, the batch per device and per
    process (`train_batch_size`, which counts the GPUs of a `DataParallel` process), the number of processes, the
    clipping norm, the mixed precision (`bf16`, `fp16`) and, for a TRL config, `max_length` (or `max_seq_length`)
    and `packing`, from the arguments. `learning_rate` of the arguments is the requested rate: one the effective rate
    does not match is listed under `overridden`. Fields set to the arguments' own defaults are listed under
    `defaults`. Logging, saving and evaluation intervals, paths, hub and tracker settings, seeds and trial IDs are
    not read: they change no step of the training, or are private."""
    settings: dict[str, Any] = {}

    def put(field: str, read: Callable[[], Any]) -> None:
        try:
            value = read()
        except Exception:  # noqa: BLE001
            return
        if value is not None:
            settings[field] = value

    put("scheduler", lambda: getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type))
    steps = _pos_int(getattr(state, "max_steps", None))
    if steps > 0:
        settings["total_steps"] = steps
        put("warmup_steps", lambda: args.get_warmup_steps(steps))
    put("grad_accum", lambda: args.gradient_accumulation_steps)
    put("micro_batch_size", lambda: args.per_device_train_batch_size)
    put("process_batch_size", lambda: args.train_batch_size)
    put("data_parallel_size", lambda: args.world_size)
    put("max_grad_norm", lambda: args.max_grad_norm)
    put("precision", lambda: "bf16-mixed" if args.bf16 is True else "fp16-mixed" if args.fp16 is True else "fp32")
    for name in ("max_length", "max_seq_length"):
        length = getattr(args, name, None)
        if isinstance(length, int) and not isinstance(length, bool):
            settings["seq_length"] = length
            break
    if isinstance(getattr(args, "packing", None), bool):
        settings["packing"] = args.packing
    snapshot = build_config(optimizer, lr_scheduler, model, {"learning_rate": getattr(args, "learning_rate", None)},
                            settings)
    for field in settings:
        if snapshot["sources"].get(field) == "given":
            snapshot["sources"][field] = "trainer"
    try:
        import dataclasses

        defaults = {f.name: f.default for f in dataclasses.fields(args)}
        same = [field for field, name in _TRAINER_DEFAULTS.items() if field in snapshot["fields"]
                and name in defaults and getattr(args, name, None) == defaults[name]]
    except Exception:  # noqa: BLE001
        same = []
    if same:
        snapshot["defaults"] = same
    return snapshot


def _config_given(enabled: bool, args: Any, state: Any, optimizer: Any, lr_scheduler: Any,
                  model: Any) -> dict[str, Any]:
    """`checkpoint_files`' `resume_config=` keyword for `TensorQuillCallback`: `trainer_config` when enabled, else
    nothing. Never raises: a configuration that cannot be read is an empty one."""
    if not enabled:
        return {}
    try:
        return {"resume_config": trainer_config(args, state, optimizer=optimizer, lr_scheduler=lr_scheduler,
                                                model=model)}
    except Exception:  # noqa: BLE001
        return {"resume_config": {}}
