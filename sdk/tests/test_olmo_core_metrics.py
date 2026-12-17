"""The trainer's metrics forwarded by TensorQuill's OLMo-core callback as scalar rows, on the tiny OLMo-core trainer of
`test_olmo_core_callback.py` (CPU, nothing downloaded, nothing compiled).

OLMo-core hands its callbacks' `log_metrics(step, metrics)` the metrics of each step it recorded them at, every
`metrics_collect_interval` updates, at a checkpoint save and at the end; the callback forwards them with
`session.log(values, step=step)`, the call a plain loop makes for values of a past step.

Deliberate breaks, made in `olmo_core.py` and taken out again (Dec 17, 2026, macOS, Python 3.12, PyTorch 2.11.0,
OLMo-core 2.6.0): the metrics logged on the step in progress (`global_step`) fail 5 tests here; the tracker mirror
left on fails 2 (the W&B case and the options case); the left-out names forwarded fail 5.
"""

from __future__ import annotations

import json
import threading
import types

import pytest

pytest.importorskip("olmo_core", reason="needs OLMo-core (pip install ai2-olmo-core)")

import torch  # noqa: E402
from olmo_core.data.utils import get_labels  # noqa: E402
from olmo_core.train.callbacks import Callback, EvaluatorCallback  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.olmo_core import LEFT_OUT, TensorQuillCallback  # noqa: E402
from test_olmo_core_callback import RUN, STEPS, _build, _configs, _records, _rows, out  # noqa: E402,F401

INTERVAL = 5


class _Metrics(Callback):
    """Below every other callback: what OLMo-core hands each callback's `log_metrics`, merged by step, and the threads
    it was handed on; from `post_train_batch`, a metric of its own each update (`experiment/own`) and, planted
    where the tiny trainer on the CPU has none, OLMo-core's MFU names."""

    priority = -10

    def __init__(self) -> None:
        self.given: dict[int, dict[str, float]] = {}
        self.handed: dict[int, int] = {}
        self.threads: set[str] = set()

    def post_train_batch(self) -> None:
        self.trainer.record_metric("experiment/own", float(self.trainer.global_step))
        for name in ("throughput/device/MFU", "throughput/device/MFU (actual avg)"):
            self.trainer.record_metric(name, 0.5)

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        self.given.setdefault(step, {}).update(metrics)
        self.handed.setdefault(step, self.trainer.global_step)
        self.threads.add(threading.current_thread().name)


class _Evaluation(EvaluatorCallback):
    """An evaluator on OLMo-core's evaluator base: at its steps, one batch through the train module's `eval_batch`,
    its mean loss recorded as `eval/tiny/CE loss`."""

    def perform_eval(self, prefix: str = "eval") -> None:
        batch = self.trainer.data_loader.get_mock_batch()
        with torch.no_grad():
            output = self.trainer.train_module.eval_batch(batch, labels=get_labels(batch))
        self.trainer.record_metric(f"{prefix}/tiny/CE loss", output.ce_loss.float().mean())


def _forwarded(folder) -> dict[int, dict[str, float]]:
    got: dict[int, dict[str, float]] = {}
    for row in _rows(folder):
        if row.get("seq") is not None:
            got.setdefault(row["step"], {}).update(row["scalars"])
    return got


def _fit(tmp_path, *callbacks, interval=INTERVAL, save_interval=1000, **options):
    configs = _configs(tmp_path)
    configs["trainer"].metrics_collect_interval = interval
    trainer = _build(configs, save_interval=save_interval)
    for name, callback in callbacks:
        trainer.add_callback(name, callback)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, **options))
    trainer.fit()
    return trainer


def test_by_default_every_metric_is_a_scalar_row_on_the_step_olmo_core_recorded_it_at(tmp_path, out):
    """With a collection interval of 5, OLMo-core hands each step's metrics over up to 4 updates late; each is a row
    on its own step, the evaluator's and another callback's too, and only OLMo-core's tokens-per-second and MFU
    metrics are left out."""
    spy = _Metrics()
    named = types.SimpleNamespace(name="tiny")  # an evaluator under the name the override records its values with
    _fit(tmp_path, ("spy", spy), ("eval", _Evaluation(evaluators=[named], eval_interval=6)))
    assert set(range(1, STEPS + 1)) <= set(spy.given)
    assert {"experiment/own", "train/CE loss"} <= set(spy.given[7]) and "eval/tiny/CE loss" in spy.given[6]
    assert set(LEFT_OUT) <= set(spy.given[7])
    assert _forwarded(out) == {step: {k: v for k, v in given.items() if k not in LEFT_OUT}
                               for step, given in spy.given.items()}
    whole = {(r["step"], name): r.get("whole") for r in _rows(out) if r.get("seq") is not None for name in r["scalars"]}
    # Reduced across ranks by OLMo-core, with a reduce type on record_metric or before it records them with none (its
    # total norm, and the perplexity it works out from the reduced loss): the job's. The rest are said nothing of: a
    # callback's own value, and an evaluation another perform_eval records, here a rank's own mean.
    assert whole[7, "train/CE loss"] is True and whole[7, "throughput/device/data loading (s)"] is True
    assert whole[7, "train/PPL"] is True and whole[7, "optim/total grad norm"] is True
    assert whole[7, "experiment/own"] is None and whole[6, "eval/tiny/CE loss"] is None


class _Batches:
    """Batches for OLMo-core's `LMEvaluator`: the same two token batches on each pass, each a fresh dict (the train
    module's `eval_batch` pops `input_ids`), every sequence labelled "tiny"."""

    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(3)
        self.ids = [torch.randint(2, 32, (4, 16), generator=generator) for _ in range(2)]

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self):
        for ids in self.ids:
            yield {"input_ids": ids.clone(), "metadata": [{"label": "tiny"}] * len(ids)}


def test_an_olmo_core_evaluators_values_are_marked_the_jobs_and_its_eval_time_is_not(tmp_path, out):
    """OLMo-core's own `EvaluatorCallback.perform_eval` records each evaluator's `compute_metrics()`, which its
    `Evaluator` base asks to be reduced already (`LMEvaluator`'s mean is all-reduced over the process group): those
    rows are marked the job's. The evaluation time it records beside them is the rank's own and is not."""
    from olmo_core.eval.lm_evaluator import LMEvaluator

    evaluator = LMEvaluator(name="lm", batches=_Batches(), labels=["tiny"], device=torch.device("cpu"))
    spy = _Metrics()
    _fit(tmp_path, ("spy", spy), ("lm", EvaluatorCallback(evaluators=[evaluator], eval_interval=6)))
    assert {"eval/lm/tiny/CE loss", "eval/lm/tiny/PPL", "throughput/in-loop eval time (s)"} <= set(spy.given[6])
    whole = {(r["step"], name): r.get("whole") for r in _rows(out) if r.get("seq") is not None for name in r["scalars"]}
    for step in (6, 12, 18, 24):
        assert whole[step, "eval/lm/tiny/CE loss"] is True and whole[step, "eval/lm/tiny/PPL"] is True
        assert whole[step, "throughput/in-loop eval time (s)"] is None


def test_forwarded_rows_are_never_steps_and_leave_the_evidence_as_it_is_without_them(tmp_path, monkeypatch):
    evidence = {}
    for metrics in (True, False):
        folder = tmp_path / f"records-{metrics}"
        monkeypatch.setenv("TENSORQUILL_DIR", str(folder))
        monkeypatch.setenv("TENSORQUILL_QUIET", "1")
        _fit(tmp_path / str(metrics), metrics=metrics, every=1)
        assert [r["step"] for r in _records(folder)] == list(range(1, STEPS + 1))
        assert any(r.get("seq") is not None for r in _rows(folder)) is metrics
        evidence[metrics] = tensorquill.build_evidence(_rows(folder))
    assert evidence[True] == evidence[False]


def test_the_metrics_handed_over_at_a_checkpoint_save_and_at_the_end_are_in_the_file(tmp_path, out):
    """With a collection interval of 5 and a save at update 7, OLMo-core hands over updates 6 and 7 at the save
    and the last updates at the end of training, both before the next interval."""
    spy = _Metrics()
    _fit(tmp_path, ("spy", spy), save_interval=7)
    assert spy.handed[7] == 7 and spy.handed[STEPS] == STEPS and STEPS % INTERVAL != 0
    got = _forwarded(out)
    for step in (6, 7, STEPS - 1, STEPS):
        assert got[step]["train/CE loss"] == spy.given[step]["train/CE loss"]


class _Odd(Callback):
    """Adds values that are not plain numbers to every step's metrics in `pre_log_metrics`, as any callback may."""

    LONG = "odd/" + "n" * 10_000

    def pre_log_metrics(self, step: int, metrics: dict) -> None:
        metrics.update({"odd/nan": float("nan"), "odd/inf": float("-inf"), "odd/text": "high", "odd/none": None,
                        "odd/huge": 10**4400, self.LONG: 1.5})


def test_values_that_are_not_plain_numbers_are_taken_as_log_takes_them_and_nothing_raises(tmp_path, out):
    """`log` records a value that is not finite (written as the sink's text) and a name of any length, and refuses
    text, None and an integer of more than 4300 digits: those are left out, each said once, and the step's other
    values are still forwarded."""
    spy = _Metrics()
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer = _fit(tmp_path, ("odd", _Odd()), ("spy", spy))
    assert trainer.global_step == STEPS
    got = _forwarded(out)
    for step in range(1, STEPS + 1):
        assert got[step]["train/CE loss"] == spy.given[step]["train/CE loss"]
        assert got[step].get(_Odd.LONG) == 1.5, "the long name"
        assert {"odd/nan", "odd/inf"} <= set(got[step]) and not {"odd/text", "odd/none", "odd/huge"} & set(got[step])
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    assert sorted(name for text in said for name in ("odd/text", "odd/none", "odd/huge") if name in text) == [
        "odd/huge", "odd/none", "odd/text"], said
    assert len(said) == 3
    assert [r["step"] for r in _records(out)] == list(range(1, STEPS + 1))


class _StandInWandb:
    """A `wandb` module as OLMo-core's W&B callback calls it (`init(...)`, `run.path`, `log(metrics, step=)`,
    `finish(exit_code=, quiet=)`), with `Run.log` on a class as the mirror wraps it; it keeps what it was given and
    talks to nothing."""

    def __init__(self) -> None:
        import types

        given = self.given = []

        class Run:
            path = "stand-in/run"

            def log(self, data, step=None, commit=None):
                given.append((dict(data), step))

        module = self.module = types.ModuleType("wandb")
        module.Run, module.run = Run, None
        module.log = lambda data, step=None, commit=None: None

        def init(**kwargs):
            module.run = Run()
            module.log = module.run.log
            return module.run

        def finish(exit_code=0, quiet=None):
            module.run = None

        module.init, module.finish = init, finish


def test_with_olmo_cores_wandb_callback_on_each_value_is_recorded_once_on_olmo_cores_step(tmp_path, out, monkeypatch):
    """The tracker mirror is off under the callback: W&B is given each step's metrics with OLMo-core's step, and
    TensorQuill records them once, as forwarded rows on that step, and no step record carries a mirrored value."""
    import socket
    import sys

    from olmo_core.train.callbacks import WandBCallback

    wandb = _StandInWandb()
    monkeypatch.setitem(sys.modules, "wandb", wandb.module)
    monkeypatch.setenv("WANDB_API_KEY", "stand-in")
    connected = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, address: connected.append(address))
    spy = _Metrics()
    _fit(tmp_path, ("spy", spy), ("wandb", WandBCallback(name="tiny", project="tiny", cancel_tags=[])))
    tracked: dict[int, dict[str, float]] = {}
    for given, step in wandb.given:
        tracked.setdefault(step, {}).update(given)
    assert tracked == spy.given
    assert all("scalars" not in r for r in _records(out))
    assert _forwarded(out) == {step: {k: v for k, v in given.items() if k not in LEFT_OUT}
                               for step, given in spy.given.items()}
    assert connected == []


def test_system_readings_are_on_by_default_and_can_be_turned_off(tmp_path, monkeypatch):
    for system in (None, False):
        folder = tmp_path / f"records-{system}"
        monkeypatch.setenv("TENSORQUILL_DIR", str(folder))
        monkeypatch.setenv("TENSORQUILL_QUIET", "1")
        _fit(tmp_path / str(system), **({} if system is None else {"system": system}))
        assert any("system" in r for r in _records(folder)) is (system is None)


def _init_options() -> list[str]:
    import inspect

    return [name for name in inspect.signature(tensorquill.init).parameters if name != "model"]


def test_every_option_of_init_is_taken_and_passed_on_unchanged_and_the_callbacks_own_are_refused_otherwise(
        tmp_path, out, monkeypatch):
    """Each `init` option is accepted, given to `init` as it was given, and one not given is not passed, so its
    default is `init`'s own; the callback sets only manual steps, the mirror off, system readings on and the start
    step, and refuses by name a value of its own two that differs. A name `init` does not take is refused by name."""
    import tensorquill.olmo_core as adapter

    given = []

    def recorded(model, **kwargs):
        given.append(kwargs)
        return tensorquill.init(model, enabled=False)

    monkeypatch.setattr(adapter, "init", recorded)
    sentinels = {name: object() for name in _init_options() if name not in ("auto_step", "mirror_scalars", "updates")}
    sentinels["updates"] = False
    for options in ({}, sentinels, {"auto_step": False, "mirror_scalars": False, "system": False}):
        trainer = _build(_configs(tmp_path / str(len(given)), steps=2))
        trainer.add_callback("tensorquill", TensorQuillCallback(**options))
        trainer.fit()
    assert given[0] == {"auto_step": False, "mirror_scalars": False, "system": True, "start_step": 0}
    assert given[1] == {**sentinels, "auto_step": False, "mirror_scalars": False}
    assert given[2] == {"auto_step": False, "mirror_scalars": False, "system": False, "start_step": 0}
    for name in ("auto_step", "mirror_scalars"):
        with pytest.raises(ValueError, match=name):
            TensorQuillCallback(**{name: True})
    with pytest.raises(TypeError, match="no_such_option"):
        TensorQuillCallback(no_such_option=1)


class _Planted(RuntimeError):
    pass


def test_an_unexpected_error_in_forwarding_is_said_once_and_capture_goes_on(tmp_path, out, monkeypatch):
    """`log` raising what it never raises for a value it refuses: one warning, nothing raises into OLMo-core, no
    metric is forwarded after it, and capture goes on to its end file."""
    import warnings

    def raises(self, *args, **kwargs):
        raise _Planted("log planted")

    monkeypatch.setattr(tensorquill.Session, "log", raises)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer = _fit(tmp_path, interval=1)
    assert trainer.global_step == STEPS
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    assert len(said) == 1 and "log planted" in said[0], said
    assert _forwarded(out) == {} and len(_records(out)) == STEPS
    assert (out / f"{RUN}.rank0.end.json").exists()


def test_rows_forwarded_in_a_resumed_attempt_carry_that_attempt(tmp_path, out):
    """The first attempt trains 12 updates and saves at 12; the second loads it and trains to 24. Each forwarded row
    carries the attempt of the session that wrote it, as its steps' records do."""
    handed = []
    for steps in (12, STEPS):
        configs = _configs(tmp_path, steps=steps)
        configs["trainer"].metrics_collect_interval = INTERVAL
        trainer = _build(configs, save_interval=12)
        spy = _Metrics()
        trainer.add_callback("spy", spy)
        trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
        trainer.fit()
        handed.append(spy.given)
    attempts = [r["attempt"] for r in _records(out)]
    first, second = attempts[0], attempts[-1]
    assert first != second and attempts == [first] * 12 + [second] * 12
    for attempt, given in zip((first, second), handed):
        rows = [r for r in _rows(out) if r.get("seq") is not None and r["attempt"] == attempt]
        assert sorted({r["step"] for r in rows}) == sorted(given)


def test_forwarded_rows_go_through_the_real_server_as_scalar_rows_with_their_marks(tmp_path, monkeypatch):
    """Streamed to the server of this tree: the store holds every update once as a step and every forwarded row as a
    scalar row on its step, with its mark, as the records file does."""
    from _real_server_readers import BINARY, _Server
    from tensorquill import evidence

    if BINARY is None:
        pytest.skip("tensorquill-server is not built (TENSORQUILL_SERVER_BIN)")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    monkeypatch.delenv("TENSORQUILL_DIR", raising=False)
    store = tmp_path / "store"
    server = _Server(store)
    try:
        _fit(tmp_path / "train", endpoint=server.endpoint, heartbeat_seconds=None)
    finally:
        server.close()
    out = tmp_path / "tensorquill-out"
    stored = evidence.load_records(store / "runs" / RUN, scalars=True, all_attempts=True)
    steps = [r["step"] for r in stored if r.get("seq") is None]
    assert steps == list(range(1, STEPS + 1))
    def kept(rows):
        return sorted((r["step"], r["seq"], sorted((k, float(v)) for k, v in r["scalars"].items()), r.get("whole"))
                      for r in rows if r.get("seq") is not None)

    assert kept(stored) == kept(_rows(out)) and any(row[3] for row in kept(stored))


@pytest.mark.parametrize("metrics, kept", [
    (["train/CE loss", "experiment/own"], {"train/CE loss", "experiment/own"}),
    (["train/"], {"train/CE loss", "train/PPL", "train/masked labels (%)"}),
    (["train", "throughput/device/TPS"], set()),
    (False, set()),
], ids=["names", "prefix", "neither-a-name-nor-a-prefix-and-a-name-left-out", "off"])
def test_a_list_of_names_and_prefixes_narrows_what_is_forwarded_and_false_turns_it_off(tmp_path, out, metrics, kept):
    """An entry is a name, or a prefix when it ends with "/"; a name left out stays out when it is listed."""
    spy = _Metrics()
    _fit(tmp_path, ("spy", spy), metrics=metrics)
    got = _forwarded(out)
    assert {name for values in got.values() for name in values} == kept
    for step, values in got.items():
        assert values == {name: spy.given[step][name] for name in values}
    assert [r["step"] for r in _records(out)] == list(range(1, STEPS + 1))
