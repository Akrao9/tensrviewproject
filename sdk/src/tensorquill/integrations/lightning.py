"""PyTorch Lightning callback: `Trainer(callbacks=[TensorQuillCallback(...)])`.

Lightning is imported only by this module, so the core SDK keeps no dependency on it.
"""

from __future__ import annotations

from typing import Any

import lightning.pytorch as L
import torch

from .. import router_registry as _router_registry
from ..capture import Session, init
from ..disabled import DisabledSession
from ..tracker import _brief, _say


class TensorQuillCallback(L.Callback):
    """Start TensorQuill when fitting starts and stop it when fitting ends.

    - **Run ID.** `MLFlowLogger` creates its run through `MlflowClient` on rank 0 only, so
      `mlflow.active_run()` is empty and the other ranks know nothing of it. The callback
      reads the run ID from the trainer's logger (`MLFlowLogger.run_id`, `WandbLogger`'s run)
      on rank 0 and passes it to `init`, which shares rank 0's run ID with every rank through
      the process group's store, so every rank writes under the tracker's run. A `run_id=`
      given to the callback wins over the logger's; with several ranks, rank 0's wins.
    - **Steps** start at the restored global step unless you pass `start_step=`.
      Strategies that restore after setup (FSDP, DeepSpeed and model parallel) start
      capture at `on_train_start`, after checkpoint restoration and sanity validation.
      They are counted from optimizer steps, as Lightning's `global_step` is.
    - **Mixed precision.** With `precision="16-mixed"`, the plugin's `GradScaler` is passed
      as `scaler=`, so steps the scaler skips are counted and marked. Lightning gives
      `on_before_backward` the loss after the scaler multiplied it; the loss recorded is
      divided by that scale again, so it is the loss, as without a scaler.
    - **Loss.** The loss Lightning back-propagates is logged as `loss_name` for each
      optimizer step, summed over gradient-accumulation microbatches (Lightning has
      already divided each by `accumulate_grad_batches`, so the sum is their mean). It
      stays a tensor on the device, with no sync. `loss_name=None` turns this off. A fit
      that raises after a backward and before its optimizer step leaves that loss out; the
      next fit through the same callback starts with none. With
      several optimizers (manual optimization; Lightning allows no other), TensorQuill
      counts one step per batch, ended by the first optimizer, and the losses
      back-propagated for the others in the same batch are added to that step's.
    - **Data wait.** The host time spent in `next()` on the training `DataLoader`, which
      Lightning calls before it moves the batch to the device, is recorded as `data_wait`
      (`tensorquill.datawait`). `data_wait=False` turns it off.

    Other keyword arguments go to `tensorquill.init`, for example `routers=`, `capture=`
    or `probe=`.
    """

    def __init__(self, *, loss_name: str | None = "train/loss", **init_kwargs: Any) -> None:
        self.loss_name = loss_name
        self.init_kwargs = init_kwargs
        self.session: Session | None = None
        self._loss: Any = None
        self._loaded: dict[str, Any] | None = None
        self._loaded_step = 0

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Starts capture here unless the strategy restores the checkpoint after setup (FSDP, DeepSpeed, model
        parallel: `restore_checkpoint_after_setup`). Those have yet to call `on_load_checkpoint`, so starting now
        would number a resume from zero and miss the load even with an explicit `start_step`; `on_train_start`
        starts them."""
        strategy = getattr(trainer, "strategy", None)
        if not getattr(strategy, "restore_checkpoint_after_setup", False):
            self._start(trainer, pl_module)

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.session is None:
            self._start(trainer, pl_module)

    def _start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        kwargs = dict(self.init_kwargs)
        if kwargs.get("run_id") is None and trainer.is_global_zero:
            kwargs["run_id"] = _logger_run_id(trainer)
        scaler = getattr(trainer.precision_plugin, "scaler", None)
        if scaler is not None:
            kwargs.setdefault("scaler", scaler)
        kwargs.setdefault("start_step", max(trainer.global_step, self._loaded_step))
        kwargs.setdefault("data_wait", True)
        target: Any = pl_module
        if "routers" not in kwargs:
            matched = _find_registered_module(pl_module)
            if matched is not None:
                target = matched
                kwargs["routers"] = "auto"
        elif kwargs.get("routers") == "auto":
            matched = _find_registered_module(pl_module)
            if matched is not None:
                target = matched
        self._loss = None
        self.session = init(target, **kwargs)
        if isinstance(self.session, DisabledSession):
            self._loaded, self._loaded_step = None, 0
            return
        if self._loaded is not None:
            loaded, self._loaded, self._loaded_step = self._loaded, None, 0
            self.session._record_manifest(loaded, "load")

    def on_before_backward(self, trainer: L.Trainer, pl_module: L.LightningModule, loss: Any) -> None:
        if self.session is not None and self.loss_name is not None and not isinstance(self.session, DisabledSession):
            loss = _unscaled(trainer, loss.detach())
            loss = loss.reshape(()) if loss.numel() == 1 else loss
            self._loss = loss if self._loss is None else self._loss + loss

    def on_before_optimizer_step(self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any) -> None:
        if self.session is not None and self._loss is not None:
            if self.session._follows(optimizer):
                self.session._add_to_newest(self.loss_name, self._loss)
            else:
                self.session.log({self.loss_name: self._loss})
            self._loss = None

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.session is not None and not isinstance(self.session, DisabledSession):
            self._outer_phase = self.session._phase
            self.session.set_phase("eval")

    def on_validation_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, *args: Any, **kwargs: Any) -> None:
        if self.session is not None:
            self.session.tick()

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.session is not None:
            self.session.set_phase(getattr(self, "_outer_phase", "train"))

    def on_save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        """What the checkpoint holds (`session.checkpoint`): Lightning's `state_dict`,
        `optimizer_states`, `lr_schedulers`, the precision plugin's scaler state and `loops`
        (where the data stands)."""
        if self.session is not None:
            self.session.checkpoint(checkpoint, event="save")

    def on_load_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        from ..data import load_manifest

        self._loaded = load_manifest(checkpoint, pl_module, model_state=checkpoint.get("state_dict"))
        step = checkpoint.get("global_step")
        self._loaded_step = step if isinstance(step, int) and not isinstance(step, bool) else 0

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._close()

    def on_exception(self, trainer: L.Trainer, pl_module: L.LightningModule, exception: BaseException) -> None:
        self._close(exception)

    def _close(self, exception: BaseException | None = None) -> None:
        """Closes the session and lets go of a checkpoint load still pending: a checkpoint already complete or a
        restore that failed can end the fit before `on_train_start`, and the load must not reach a later fit."""
        self._loss = None
        self._loaded, self._loaded_step = None, 0
        if self.session is not None:
            session, self.session = self.session, None
            session.close(_exception=exception)


def _find_registered_module(root: Any) -> Any | None:
    """Find the unique top-level module in `root` (or `root` itself) whose class is in
    TensorQuill's router registry. A `LightningModule` is always a user subclass storing the
    model as a child (usually `pl_module.model`), so walking `named_children()` finds that
    child without descending past a matched parent (e.g. `MixtralModel` inside
    `MixtralForCausalLM`), and returns None when zero or more than one distinct registered
    model is present."""
    if _router_registry.is_registered(root):
        return root
    found: list[Any] = []
    seen: set[int] = {id(root)}

    def walk(module: Any) -> None:
        children = getattr(module, "named_children", None)
        if not callable(children):
            return
        for _, child in children():
            if child is None or id(child) in seen:
                continue
            seen.add(id(child))
            if _router_registry.is_registered(child):
                found.append(child)
                continue
            walk(child)

    walk(root)
    if len(found) > 1:
        descendants: set[int] = set()
        for candidate in found:
            mods = getattr(candidate, "modules", None)
            if callable(mods):
                for m in mods():
                    if m is not candidate:
                        descendants.add(id(m))
        found = [candidate for candidate in found if id(candidate) not in descendants]
    return found[0] if len(found) == 1 else None


def _unscaled(trainer: L.Trainer, loss: Any) -> Any:
    """The loss before the precision plugin's `GradScaler` multiplied it.

    Under `precision="16-mixed"` Lightning's `MixedPrecision.pre_backward` scales the loss and then
    calls `on_before_backward` with the scaled one. The scaler's scale changes only in its `update()`,
    after the optimizer step, so the scale this loss was multiplied by is the scaler's now. It is
    read as `scaler.scale(1.0)`, a tensor on the loss's device, so nothing is synced; a disabled
    scaler returns the 1.0 itself. The default scale is a power of two, so the division is exact.
    With no scaler (full precision, `"bf16-mixed"`, a plugin that scales inside its own backward)
    the loss is as given."""
    scaler = getattr(trainer.precision_plugin, "scaler", None)
    if scaler is None or not isinstance(loss, torch.Tensor):
        return loss
    try:
        scale = scaler.scale(torch.ones((), dtype=torch.float32, device=loss.device))
        return (loss / scale).reshape(loss.shape)
    except Exception:  # noqa: BLE001  nothing here may stop the fit: the loss as given
        return loss


def _logger_run_id(trainer: L.Trainer) -> str | None:
    """The tracker run of the trainer's first logger that has one: MLflow or W&B.

    Never raises. It runs on rank 0 before `init` shares rank 0's run ID, so a raise here would
    leave the other ranks without it: a logger whose `run_id` or `version` raises (`MLFlowLogger`
    creates its run on first use, `WandbLogger.version` may start W&B) is passed over with one
    warning, and the next logger is read. With none left, `init` resolves the ID by its order
    (a tracker's run, the launcher's job ID or a generated one) and shares it."""
    try:
        loggers = list(trainer.loggers)
    except Exception as error:  # noqa: BLE001  nothing here may stop the fit
        _say(
            f"TensorQuillCallback could not list the trainer's loggers ({_brief(error)}), {_PASSED_OVER}",
            stacklevel=3,
        )
        return None
    for logger in loggers:
        try:
            run_id = getattr(logger, "run_id", None)
            if run_id:
                return str(run_id)
            if type(logger).__name__ == "WandbLogger" and logger.version:
                return str(logger.version)
        except Exception as error:  # noqa: BLE001  nothing here may stop the fit
            _say(
                f"TensorQuillCallback could not read the run ID of the trainer's logger {type(logger).__name__} "
                f"({_brief(error)}), {_PASSED_OVER}",
                stacklevel=3,
            )
    return None


_PASSED_OVER = (
    "so it is passed over: the run ID is the next logger's, or else what tensorquill.init resolves (a tracker's "
    "run, the launcher's job ID or a generated one), shared with every rank. Pass run_id= to name the run."
)
