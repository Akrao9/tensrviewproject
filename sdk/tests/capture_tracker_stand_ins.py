"""Stand-ins for the `wandb` and `mlflow` modules, for the capture tests of the scalar mirror and of
the Hugging Face callback (moved out of the mirror's test file, which the others imported them from).

They are shaped from the reference sources, as the mirror's tests describe: a `wandb` module whose
`log` is a pre-init stub until `wandb.init()` rebinds it to the run's bound `log`, a `Run.step` that
raises if read, and `mlflow.log_metric` / `log_metrics` defined in `mlflow.tracking.fluent` and
re-exported from `mlflow`. Installing one in `sys.modules` is the caller's choice (`put`).
"""

from __future__ import annotations

import sys
import types
from collections.abc import Mapping


class WandbError(Exception):
    """`wandb.Error` / `wandb.errors.UsageError` in the stand-in."""


class _StandInWandb:
    """A `wandb` module, its `Run` class and what the tracker was called with."""

    def __init__(self, *, module_log_delegates: bool = False, run_class: type | None = None) -> None:
        self.calls: list[tuple[object, object, object]] = []
        self.returned = object()
        self.raise_next: BaseException | None = None
        stand_in = self
        module = types.ModuleType("wandb")

        class Run:
            def __init__(self, run_id: str) -> None:
                self.id = run_id
                self.project = "ak1-project"
                self.name = "ak1-name"
                self.group = None
                self._is_finished = False

            @property
            def step(self) -> int:
                raise AssertionError("wandb.run.step must never be read")

            def log(self, data, step=None, commit=None):
                if stand_in.raise_next is not None:
                    error, stand_in.raise_next = stand_in.raise_next, None
                    raise error
                if self._is_finished:
                    raise WandbError(f"Run ({self.id}) is finished. The call to `log` will be ignored.")
                if not isinstance(data, Mapping):
                    raise TypeError("wandb.log must be passed a dictionary")
                stand_in.calls.append((data, step, commit))
                return stand_in.returned

        class NoopRun(Run):
            """`wandb/sdk/lib/noop_run.py`: what `wandb.init(mode="disabled")` makes, a subclass of
            `Run` whose own `log` does not call `Run.log`."""

            def log(self, data, *args, **kwargs):
                stand_in.calls.append((data, "disabled", None))
                return None

        self.Run = run_class if run_class is not None else Run
        self.NoopRun = NoopRun
        self.module = module
        self.module_log_delegates = module_log_delegates
        module.Run = self.Run
        module.Error = WandbError
        module.run = None
        module.log = self._preinit()

        class Image:
            """`wandb.Image`: media, never mirrored."""

        class Histogram:
            pass

        module.Image = Image
        module.Histogram = Histogram
        module.init = self.init
        module.finish = self.finish

    @staticmethod
    def _preinit():
        def preinit_wrapper(*args, **kwargs):
            raise WandbError("You must call wandb.init() before wandb.log()")

        preinit_wrapper.__name__ = "wandb.log"
        return preinit_wrapper

    def init(self, run_id: str = "w-ak1", mode: str = "online"):
        run = (self.NoopRun if mode == "disabled" else self.Run)(run_id)
        self.module.run = run
        if self.module_log_delegates:
            # An older wandb shape: a module function that calls the current run's `log`.
            module = self.module

            def log(data, step=None, commit=None):
                return module.run.log(data, step=step, commit=commit)

            self.module.log = log
        else:
            self.module.log = run.log  # `module.set_global(log=run.log)`
        return run

    def finish(self) -> None:
        run = self.module.run
        if run is not None:
            run._is_finished = True
        self.module.run = None
        self.module.log = self._preinit()  # `module.unset_globals()`

    def values(self) -> list[dict]:
        return [dict(data) for data, _, _ in self.calls]


def wandb_stand_in(put=None, **kwargs) -> _StandInWandb:
    stand_in = _StandInWandb(**kwargs)
    (put or sys.modules.__setitem__)("wandb", stand_in.module)
    return stand_in


class _StandInMlflow:
    def __init__(self, *, metric_via_metrics: bool = False) -> None:
        self.calls: list[tuple] = []
        self.returned = object()
        self.raise_next: BaseException | None = None
        stand_in = self
        mlflow = types.ModuleType("mlflow")
        tracking = types.ModuleType("mlflow.tracking")
        fluent = types.ModuleType("mlflow.tracking.fluent")

        def log_metrics(metrics, step=None, synchronous=None, run_id=None, timestamp=None, model_id=None,
                        dataset=None):
            if stand_in.raise_next is not None:
                error, stand_in.raise_next = stand_in.raise_next, None
                raise error
            stand_in.calls.append(("log_metrics", metrics, step))
            return stand_in.returned

        def log_metric(key, value, step=None, synchronous=None, timestamp=None, run_id=None, model_id=None,
                       dataset=None):
            if metric_via_metrics:
                # A shape where one fluent function calls the other through the module.
                return mlflow.log_metrics({key: value}, step=step)
            if stand_in.raise_next is not None:
                error, stand_in.raise_next = stand_in.raise_next, None
                raise error
            stand_in.calls.append(("log_metric", key, value, step))
            return stand_in.returned

        fluent.log_metric, fluent.log_metrics = log_metric, log_metrics
        mlflow.log_metric, mlflow.log_metrics = log_metric, log_metrics
        mlflow.active_run = lambda: None
        mlflow.tracking = tracking
        tracking.fluent = fluent
        self.module, self.tracking, self.fluent = mlflow, tracking, fluent
        self.log_metric, self.log_metrics = log_metric, log_metrics


def mlflow_stand_in(put=None, **kwargs) -> _StandInMlflow:
    stand_in = _StandInMlflow(**kwargs)
    put = put or sys.modules.__setitem__
    put("mlflow", stand_in.module)
    put("mlflow.tracking", stand_in.tracking)
    put("mlflow.tracking.fluent", stand_in.fluent)
    return stand_in
