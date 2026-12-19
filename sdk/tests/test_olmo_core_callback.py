"""TensorQuill's OLMo-core callback on a tiny OLMo-core trainer built on the CPU from a config written here.

The data are token ids this file writes to a temporary folder; nothing is downloaded. The model is a two-block
Llama-like transformer of width 16; each update covers two microbatches of two sequences of 16 tokens, and the clip
threshold, 1e-3, is far under the total gradient norm, so clipping changes every gradient. OLMo-core compiles a model
only when CUDA is present, so nothing here is compiled, and nothing here has run on a GPU.

The deliberate breaks, each made in `olmo_core.py` and taken out again (Dec 16, 2026, macOS, CPU, Python 3.12,
PyTorch 2.11.0, OLMo-core 2.6.0; 33 tests here, 34 with the last row added after them):

- steps numbered by the callback's own counter from 0: 9 fail (the numbering, gradient, resume, once-per-trainer
  and skipped-step tests);
- the gradient read moved from `pre_optim_step` to `post_train_batch`, after clipping (where OLMo-core has already
  cleared the gradients): the two gradient tests fail;
- capture started in `post_attach`: 6 fail, among them the fit that fails at its checkpoint load, which then
  leaves a session open (on the CPU the records of a resume are the same from either seam);
- `post_train_batch` letting its error through: 5 fail (`record_grad_norm`, `step` and the missing trainer
  attribute);
- a `.item()` of the total norm in the callback: the host-read test fails;
- `step` outside OLMo-core's `cuda_sync_debug_mode(0)`: the sync-debug test fails;
- `on_error` closing the session without the exception: the three error tests and the sync-debug test fail;
- the once-per-trainer guard taken out: the two duplicate tests fail;
- the check of OLMo-core's `Callback` methods taken out: the missing-method test fails;
- `close` skipped once capture has stopped: 7 fail, the session then left for the interpreter's exit to close, with
  no stop notice beside the records when `fit` returns;
- `Session.stop` made to do nothing: 9 fail here (and 2 in the plain loop's file);
- `post_train_batch` returning at once once the callback has stopped capture, so no later update is ended on the
  stopped session: the three rows of the test that each update is still ended fail.
"""

from __future__ import annotations

import json
import sys
import threading
import warnings

import pytest

pytest.importorskip("olmo_core", reason="needs OLMo-core (pip install ai2-olmo-core)")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from olmo_core.data import NumpyDataLoaderConfig, NumpyFSLDatasetConfig, TokenizerConfig  # noqa: E402
from olmo_core.nn.transformer import TransformerConfig  # noqa: E402
from olmo_core.optim import AdamWConfig, SkipStepAdamWConfig, SkipStepLionConfig  # noqa: E402
from olmo_core.train import Duration, LoadStrategy, TrainerConfig  # noqa: E402
from olmo_core.train.callbacks import Callback, CheckpointerCallback, EvaluatorCallback  # noqa: E402
from olmo_core.train.train_module import TransformerTrainModuleConfig  # noqa: E402
from olmo_core.utils import seed_all  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.integrations.olmo_core import TensorQuillCallback  # noqa: E402

RUN = "olmo-tiny"
SEQ, VOCAB = 16, 32
STEPS = 24
LR = 1e-3


def _configs(tmp_path, *, optim="adamw", steps=STEPS, save_interval=1000, max_grad_norm=1e-3, **skip):
    tokens = np.random.default_rng(7).integers(2, VOCAB, size=SEQ * 4 * (max(steps, STEPS) + 8), dtype=np.uint8)
    data = tmp_path / "tokens.npy"
    if not data.exists():
        tmp_path.mkdir(parents=True, exist_ok=True)
        tokens.tofile(data)
    optimizer = {"adamw": AdamWConfig, "skip_step_adamw": SkipStepAdamWConfig,
                 "skip_step_lion": SkipStepLionConfig}[optim](lr=LR, **skip)
    return {
        "model": TransformerConfig.llama_like(d_model=16, vocab_size=VOCAB, n_layers=2, n_heads=2,
                                              hidden_size_multiple_of=16),
        "train_module": TransformerTrainModuleConfig(rank_microbatch_size=2 * SEQ, max_sequence_length=SEQ,
                                                     optim=optimizer, max_grad_norm=max_grad_norm),
        "dataset": NumpyFSLDatasetConfig(paths=[str(data)], sequence_length=SEQ, work_dir=str(tmp_path / "work"),
                                         tokenizer=TokenizerConfig(vocab_size=VOCAB, eos_token_id=1, pad_token_id=0)),
        "data_loader": NumpyDataLoaderConfig(global_batch_size=4 * SEQ, seed=0, num_workers=0),
        "trainer": TrainerConfig(save_folder=str(tmp_path / "save"), save_overwrite=True, device="cpu",
                                 max_duration=Duration.steps(steps), metrics_collect_interval=1,
                                 async_bookkeeping=False,
                                 callbacks={}),
    }


def _build(configs, save_interval=1000):
    seed_all(0)
    model = configs["model"].build(init_device="meta")
    module = configs["train_module"].build(model, device=torch.device("cpu"))
    loader = configs["data_loader"].build(configs["dataset"].build())
    trainer = configs["trainer"].build(module, loader)
    trainer.callbacks["checkpointer"].save_interval = save_interval
    return trainer


def _rows(folder):
    path = folder / f"{RUN}.rank0.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _records(folder):
    return [r for r in _rows(folder) if "step" in r and r.get("seq") is None]


def _findings(evidence, kind="resume_incomplete"):
    return [i for i in evidence["incidents"] if i["kind"] == kind]


@pytest.fixture
def out(tmp_path, monkeypatch):
    folder = tmp_path / "records"
    monkeypatch.setenv("TENSORQUILL_DIR", str(folder))
    monkeypatch.setenv("TENSORQUILL_QUIET", "1")
    return folder


class _GradSpy(Callback):
    """Reads every parameter's gradient norm where OLMo-core's gradients are whole and not yet clipped."""

    priority = 0

    def __init__(self) -> None:
        self.norms: dict[int, dict[str, float]] = {}

    def pre_optim_step(self) -> None:
        model = self.trainer.train_module.model
        self.norms[self.trainer.global_step] = {
            name: torch.linalg.vector_norm(p.grad.detach().double()).item()
            for name, p in model.named_parameters() if p.grad is not None
        }


def test_one_record_per_update_numbered_with_olmo_cores_steps_with_every_groups_rate(tmp_path, out):
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    assert all(r["lr"] == [LR] for r in records)


@pytest.mark.parametrize("optim", ["adamw", "skip_step_adamw"])
def test_each_gradient_norm_and_the_total_are_read_before_clipping_also_on_checkpoint_steps(tmp_path, out, optim):
    """The threshold, 1e-3, is far under the total (about 0.7), so the clipped gradients differ from those read."""
    trainer = _build(_configs(tmp_path, optim=optim), save_interval=5)
    spy = _GradSpy()
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    for record in records:
        expected = spy.norms[record["step"]]
        assert record["grad_norms"].keys() == expected.keys() and len(expected) > 0
        for name, norm in expected.items():
            assert record["grad_norms"][name] == pytest.approx(norm, rel=1e-5)
        total = sum(n * n for n in expected.values()) ** 0.5
        assert total > 100 * 1e-3
        assert record["clip_grad_norm"] == pytest.approx(total, rel=1e-5)
        # The trainer's total is reduced across ranks before the callback reads it: the job's value, not a slice's.
        assert record["clip_grad_norm_whole"] is True


@pytest.mark.parametrize("first, second", [(True, True), (False, True), (True, False)],
                         ids=["both", "second-only", "first-only"])
def test_a_resumed_attempt_continues_olmo_cores_numbering_and_records_nothing_for_the_restore(tmp_path, out,
                                                                                              first, second):
    """The first attempt trains 12 steps and saves at 6 and 12; the second loads step 12 from the same save folder
    and trains to 24. OLMo-core refuses neither attempt with or without the callback, and the records start where
    the callback was present."""
    for attempt, steps in ((first, 12), (second, STEPS)):
        trainer = _build(_configs(tmp_path, steps=steps), save_interval=6)
        if attempt:
            trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
        trainer.fit()
        assert trainer.global_step == steps
    expected = [*(range(1, 13) if first else ()), *(range(13, STEPS + 1) if second else ())]
    assert [r["step"] for r in _records(out)] == expected
    evidence = tensorquill.build_evidence(_rows(out))
    assert _findings(evidence) == []
    assert "resume_lr" not in [n.get("check") for n in evidence.get("not_checked", [])]


def test_a_fit_that_fails_at_its_checkpoint_load_opens_no_session(tmp_path, out):
    """OLMo-core loads before `pre_train` and outside the part of `fit` that calls `on_error` and `close`, so
    capture that started earlier (at `post_attach`, say) would be left open with nothing to close it."""
    configs = _configs(tmp_path)
    configs["trainer"].load_strategy = LoadStrategy.always
    trainer = _build(configs)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    with pytest.raises(FileNotFoundError):
        trainer.fit()
    assert not out.exists() or list(out.iterdir()) == []


def _parameters(trainer):
    return {name: p.detach().clone() for name, p in trainer.train_module.model.named_parameters()}


@pytest.mark.parametrize("optim", ["adamw", "skip_step_adamw", "skip_step_adamw-updates"])
def test_the_run_is_bit_for_bit_the_same_with_and_without_the_callback(tmp_path, out, optim):
    """`-updates`: with update sizes read, from a step post-hook on the optimizer."""
    optim, _, updates = optim.partition("-")
    ends = []
    for with_callback in (False, True):
        trainer = _build(_configs(tmp_path / str(with_callback), optim=optim), save_interval=5)
        if with_callback:
            trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, every=1, updates=bool(updates)))
        trainer.fit()
        ends.append(_parameters(trainer))
    assert ends[0].keys() == ends[1].keys()
    for name in ends[0]:
        assert torch.equal(ends[0][name], ends[1][name]), name
    assert len(_records(out)) == STEPS


def test_the_callback_is_added_to_the_built_trainer_and_leaves_its_config_as_it_was(tmp_path, out):
    plain, added = _configs(tmp_path / "plain"), _configs(tmp_path / "added")
    _build(plain).fit()
    trainer = _build(added)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert added["trainer"].callbacks == {}
    without_paths = [{k: v for k, v in c["trainer"].as_config_dict().items() if k not in ("save_folder",)}
                     for c in (plain, added)]
    assert without_paths[0] == without_paths[1]
    assert len(_records(out)) == STEPS


class _HooksSeen(Callback):
    """At an evaluator's priority: whether TensorQuill's hooks are on the blocks when this callback's `pre_train`
    runs, as an evaluator's `eval_on_startup` forward would run there."""

    priority = EvaluatorCallback.priority

    def pre_train(self) -> None:
        blocks = self.trainer.train_module.model.blocks.values()
        self.hooked = [len(block._forward_hooks) > 0 for block in blocks]


def test_capture_starts_in_pre_train_before_any_evaluator_and_the_checkpointer(tmp_path, out):
    trainer = _build(_configs(tmp_path, steps=2))
    seen = _HooksSeen()
    trainer.add_callback("seen", seen)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    names = list(trainer.callbacks)
    assert names.index("tensorquill") < names.index("checkpointer") < names.index("seen")
    assert TensorQuillCallback.priority > max(EvaluatorCallback.priority, CheckpointerCallback.priority)
    trainer.fit()
    assert seen.hooked == [True, True]


def _end(folder):
    path = folder / f"{RUN}.rank0.end.json"
    return json.loads(path.read_text()) if path.exists() else None


class _Planted(RuntimeError):
    pass


def _raise_at(trainer, call, after=None):
    """Make the train module's `train_batch` raise at its `call`-th call; the first is OLMo-core's dry run. With
    `after`, an event, the call waits for it before it raises."""
    real, calls = trainer.train_module.train_batch, [0]

    def train_batch(*args, **kwargs):
        calls[0] += 1
        if calls[0] == call:
            if after is not None:
                assert after.wait(30)
            raise _Planted("planted")
        return real(*args, **kwargs)

    trainer.train_module.train_batch = train_batch


class _SaveReported(Callback):
    """Says when OLMo-core has reported a completed save to the callbacks; below the TensorQuill callback's priority,
    so after that callback has heard it."""

    priority = -10

    def __init__(self) -> None:
        self.reported = threading.Event()

    def post_checkpoint_saved(self, path) -> None:
        self.reported.set()


def _held(trainer, release):
    """OLMo-core's asynchronous saves complete only once `release` is set."""
    from concurrent.futures import Future

    save_async = trainer.checkpointer.save_async

    def held(*args, **kwargs):
        inner, outer = save_async(*args, **kwargs), Future()

        def finish():
            try:
                inner.result()
                release.wait(30)
                outer.set_result(None)
            except BaseException as error:  # noqa: BLE001
                outer.set_exception(error)

        threading.Thread(target=finish).start()
        return outer

    trainer.checkpointer.save_async = held


def test_a_clean_end_writes_the_end_file(tmp_path, out):
    trainer = _build(_configs(tmp_path, steps=3))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert _end(out)["outcome"] == "closed"


@pytest.mark.parametrize("save", ["before-the-error", "after-the-close"])
@pytest.mark.parametrize("call, recorded", [(1, 0), (2, 0), (6, 4)], ids=["dry-run", "first-step", "fifth-step"])
def test_an_error_in_training_closes_the_session_with_the_outcome_on_the_record(tmp_path, out, call, recorded, save):
    """OLMo-core saves step 0 before training, asynchronously on one process, and reports the save to the callbacks
    from the thread that completes it, so whether that comes before the error depends on the machine (on Linux in CI
    the save of a fit failing at its first step has come after). Each row makes the order certain.
    `before-the-error`: the failing call waits until the save is reported. A fit that fails in its dry run or at its
    first step then has no step in memory to carry the save: it is left out, said once, as a save is that no step
    follows (the kept decision of saves placed on a step's record); failing at the fifth, it is on a record.
    `after-the-close`: the save completes only once the fit has raised and the session is closed; the closed session
    records nothing of it and says nothing, whatever step the error came at."""
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    spy, release = _SaveReported(), threading.Event()
    trainer.add_callback("reported", spy)
    if save == "after-the-close":
        _held(trainer, release)
        _raise_at(trainer, call)
    else:
        _raise_at(trainer, call, after=spy.reported)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_Planted):
            trainer.fit()
        release.set()
        assert spy.reported.wait(30)
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    assert said == ([
        "TensorQuill: checkpoint saves recorded after the last step (after steps 0) were left out of the "
        "records: no step in memory to carry them"] if save == "before-the-error" and not recorded else [])
    assert len(_records(out)) == recorded
    saves = [r["checkpoint"]["save"]["after_step"] for r in _records(out) if "save" in r.get("checkpoint", {})]
    assert saves == ([0] if save == "before-the-error" and recorded else [])
    assert {k: _end(out)[k] for k in ("outcome", "exception")} == {"outcome": "raised", "exception": "_Planted"}


CORE_CALLS = ["init", "record_grads", "record_grad_norm", "step", "close", "record_updates"]


def _break(monkeypatch, call):
    import tensorquill.integrations.olmo_core as integration

    def raises(*args, **kwargs):
        raise _Planted(f"{call} planted")

    if call == "init":
        monkeypatch.setattr(integration, "init", raises)
    else:
        monkeypatch.setattr(tensorquill.Session, call, raises)


def _said(caught, records):
    return [str(w.message) for w in caught if "TensorQuill" in str(w.message)] + [
        r.getMessage() for r in records if r.name == "tensorquill" and r.levelname == "WARNING"]


@pytest.mark.parametrize("as_errors", [False, True], ids=["warnings", "warnings-as-errors"])
@pytest.mark.parametrize("call", CORE_CALLS)
def test_a_core_call_that_raises_stops_capture_with_one_warning_and_training_finishes(tmp_path, out, monkeypatch,
                                                                                       caplog, call, as_errors):
    """Under `as_errors` TensorQuill's warnings are errors, as under `python -W error` (only TensorQuill's, since
    PyTorch's own checkpoint warns on one process): the warning is then logged instead."""
    reference = _build(_configs(tmp_path / "reference"))
    reference.fit()
    trainer = _build(_configs(tmp_path / "broken"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=call == "record_updates"))
    _break(monkeypatch, call)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if as_errors:
            warnings.filterwarnings("error", message="TensorQuill")
        trainer.fit()
    assert trainer.global_step == STEPS
    for name, value in _parameters(reference).items():
        assert torch.equal(value, _parameters(trainer)[name]), name
    said = _said(caught, caplog.records)
    assert len(said) == 1, said
    assert f"{call} planted" in said[0]
    assert _end(out) is None
    if call in ("record_grads", "record_grad_norm", "step", "record_updates"):
        assert (out / f"{RUN}.rank0.stop.json").exists()


@pytest.mark.parametrize("call", ["record_grads", "record_grad_norm", "get_metric", "record_updates"])
def test_after_an_error_of_its_own_the_callback_still_ends_every_update_on_the_stopped_session(tmp_path, out,
                                                                                               monkeypatch, call):
    """Each core call the callback makes before ending an update, or the trainer's metric it reads, raises from the
    third update on: capture stops there, and the update it happened in and every one after are still ended with
    `session.step`, as a plain loop goes on calling it after `stop`. A stopped session's step ends are what keep a
    rank's probe at the same steps as its peers' on a model sharded across ranks."""
    from olmo_core.train import Trainer

    ended = []
    step = tensorquill.Session.step

    def counted(self, *args, **kwargs):
        ended.append(kwargs.get("step"))
        return step(self, *args, **kwargs)

    monkeypatch.setattr(tensorquill.Session, "step", counted)
    owner = Trainer if call == "get_metric" else tensorquill.Session
    original = getattr(owner, call)
    trainer = _build(_configs(tmp_path))

    def raises(self, *args, **kwargs):
        if trainer.global_step >= 3:
            raise _Planted(f"{call} planted")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(owner, call, raises)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=call == "record_updates"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    assert trainer.global_step == STEPS
    assert ended == list(range(1, STEPS + 1))
    said = _said(caught, [])
    assert len(said) == 1 and f"{call} planted" in said[0], said
    assert (out / f"{RUN}.rank0.stop.json").exists()


def test_a_callback_method_missing_from_another_olmo_core_leaves_capture_off_with_one_warning(tmp_path, out,
                                                                                               monkeypatch):
    """The callback's view of OLMo-core's `Callback` is replaced by a class without `pre_optim_step`, as an OLMo-core
    without it would have; OLMo-core's own callbacks keep theirs, so the trainer runs as before."""
    reference = _build(_configs(tmp_path / "reference"))
    reference.fit()
    import tensorquill.integrations.olmo_core as integration

    older = type("Callback", (), {name: getattr(Callback, name) for name in
                                  ("post_attach", "pre_train", "post_train_batch", "post_step", "on_error", "close")})
    monkeypatch.setattr(integration, "Callback", older)
    trainer = _build(_configs(tmp_path / "older"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    said = _said(caught, [])
    assert len(said) == 1 and "pre_optim_step" in said[0] and "2.6.0" in said[0], said
    assert not out.exists()
    for name, value in _parameters(reference).items():
        assert torch.equal(value, _parameters(trainer)[name]), name


def test_a_trainer_attribute_missing_from_another_olmo_core_stops_capture_with_one_warning(tmp_path, out,
                                                                                           monkeypatch):
    from olmo_core.train import Trainer

    monkeypatch.delattr(Trainer, "get_metric")
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    said = _said(caught, [])
    assert len(said) == 1 and "get_metric" in said[0], said
    assert trainer.global_step == STEPS
    assert _end(out) is None
    assert (out / f"{RUN}.rank0.stop.json").exists()


@pytest.mark.parametrize("twice", ["two-callbacks", "one-callback-under-two-names"])
def test_one_session_per_trainer_however_many_times_the_callback_is_added(tmp_path, out, twice):
    trainer = _build(_configs(tmp_path))
    first = TensorQuillCallback(run_id=RUN)
    trainer.add_callback("tensorquill", first)
    trainer.add_callback("again", first if twice == "one-callback-under-two-names" else TensorQuillCallback(run_id=RUN))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    said = _said(caught, [])
    assert len(said) == 1 and "more than one" in said[0], said
    assert [r["step"] for r in _records(out)] == list(range(1, STEPS + 1))
    rows = _rows(out)
    assert [r["checkpoint"]["save"]["after_step"] for r in rows if "save" in r.get("checkpoint", {})] == [0, STEPS]
    forwarded = [(r["step"], tuple(sorted(r["scalars"])), r.get("whole")) for r in rows if r.get("seq") is not None]
    assert forwarded and len(forwarded) == len(set(forwarded))
    assert sorted(p.name for p in out.glob("*.jsonl")) == [f"{RUN}.rank0.jsonl"]
    assert _end(out)["outcome"] == "closed"


def test_a_step_olmo_core_skips_on_purpose_has_no_record(tmp_path, out):
    from olmo_core.train.common import StepSkipRange

    configs = _configs(tmp_path)
    configs["trainer"].steps_to_skip = [StepSkipRange(start=5, stop=7)]
    trainer = _build(configs)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert [r["step"] for r in _records(out)] == [s for s in range(1, STEPS + 1) if s not in (5, 6)]


HOST_READS = ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__", "__index__")


def test_the_callback_makes_no_host_read_of_a_tensor_on_the_training_thread(tmp_path, out, monkeypatch):
    """Every way a tensor's value reaches the host is watched while the run trains, and a call made by the
    callback's own code on the training thread is kept. TensorQuill's flush, inside `Session.step`, is the core's
    and is not counted here; on a GPU its sync is OLMo-core's sync-debug matter, held by the test below."""
    import tensorquill.integrations.olmo_core as integration

    made = []
    training = threading.current_thread()
    for name in HOST_READS:
        real = getattr(torch.Tensor, name)

        def spy(self, *args, _real=real, _name=name, **kwargs):
            caller = sys._getframe(1).f_code.co_filename
            if caller == integration.__file__ and threading.current_thread() is training:
                made.append(_name)
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, spy)
    trainer = _build(_configs(tmp_path), save_interval=5)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, every=1))
    trainer.fit()
    assert len(_records(out)) == STEPS and all("clip_grad_norm" in r for r in _records(out))
    assert made == []


def test_the_calls_that_can_flush_run_inside_olmo_cores_sync_debug_mode_0(tmp_path, out, monkeypatch):
    """On the CPU OLMo-core's `cuda_sync_debug_mode` sets nothing, so it is watched here: every `step` and the
    closing call run inside it with mode 0, and nothing else of the session does."""
    import contextlib

    import tensorquill.integrations.olmo_core as integration

    inside, calls = [], []

    @contextlib.contextmanager
    def watched(mode):
        inside.append(mode)
        try:
            yield
        finally:
            inside.pop()

    def seen(name):
        real = getattr(tensorquill.Session, name)

        def call(self, *args, **kwargs):
            calls.append((name, list(inside)))
            return real(self, *args, **kwargs)

        monkeypatch.setattr(tensorquill.Session, name, call)

    for name in ("step", "close", "__exit__", "record_grads", "record_grad_norm"):
        seen(name)
    monkeypatch.setattr(integration, "cuda_sync_debug_mode", watched)
    trainer = _build(_configs(tmp_path, steps=3))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert [c for c in calls if c[0] in ("step", "close")] == [("step", [0])] * 3 + [("close", [0])]
    assert all(modes == [] for name, modes in calls if name in ("record_grads", "record_grad_norm"))

    calls.clear()
    failing = _build(_configs(tmp_path / "failing"))
    failing.add_callback("tensorquill", TensorQuillCallback(run_id="failing"))
    _raise_at(failing, 3)
    with pytest.raises(_Planted):
        failing.fit()
    assert ("__exit__", [0]) in calls


def test_the_records_have_the_keys_of_the_plain_loop_that_makes_the_same_calls(tmp_path, out):
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import plain_loop, records

    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    (tmp_path / "plain").mkdir()
    plain_loop(tmp_path / "plain")
    olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in _records(out)}
    plain_keys = {frozenset(r) for r in records(tmp_path / "plain")}
    assert olmo_keys == plain_keys and len(olmo_keys) == 1, (olmo_keys, plain_keys)


def test_without_clipping_there_is_no_total_and_each_gradient_is_still_read(tmp_path, out):
    trainer = _build(_configs(tmp_path, max_grad_norm=None))
    spy = _GradSpy()
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    assert all("clip_grad_norm" not in r for r in records)
    for record in records:
        for name, norm in spy.norms[record["step"]].items():
            assert record["grad_norms"][name] == pytest.approx(norm, rel=1e-5)


SPIKE_AT = 68


class _SkipSpy(Callback):
    """Plants a loss spike for SkipStepAdamW at update `SPIKE_AT` (its loss for that update, set by OLMo-core's train
    module before `pre_optim_step`, is made a thousand times larger before the optimizer decides), and reads
    OLMo-core's own metric "optim/step skipped" of every update in `post_train_batch`, after TensorQuill's callback and
    before the checkpointer clears the metrics."""

    priority = 50

    def __init__(self, at: int = SPIKE_AT) -> None:
        self.skipped: dict[int, float] = {}
        self.at = at

    def pre_optim_step(self) -> None:
        if self.trainer.global_step == self.at:
            optim = self.trainer.train_module.optim
            optim._losses[-1] = optim._losses[-1] * 1000

    def post_train_batch(self) -> None:
        self.skipped[self.trainer.global_step] = self.trainer.get_metric("optim/step skipped").item()


def test_skip_step_adamws_own_skip_is_on_the_record_of_that_step_and_agrees_with_olmo_cores_metric(tmp_path, out):
    """SkipStepAdamW decides on the device, from the last 128 losses, whether to skip, and never skips before it holds
    64. Over 72 updates with a loss spike planted at update 68, the update it skipped reads skipped by the optimizer and
    every other update applied, as OLMo-core's own "optim/step skipped" says of each; the spike is planted once, since
    the spiked loss stays in the optimizer's history and widens its spread for the updates after it. Each verdict is
    the optimizer's alone (`step_skipped_from`), so with no loss scaler `loss_scale_trouble` reads not configured."""
    steps = 72
    trainer = _build(_configs(tmp_path, optim="skip_step_adamw", steps=steps))
    spy = _SkipSpy()
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, steps + 1)) == sorted(spy.skipped)
    assert [s for s, v in spy.skipped.items() if v] == [SPIKE_AT]
    for record in records:
        assert record["step_skipped"] is (spy.skipped[record["step"]] == 1.0)
        assert record.get("step_skipped_by") == ("optimizer" if record["step_skipped"] else None)
        assert record["step_skipped_from"] == "optimizer"
    evidence = tensorquill.build_evidence(_rows(out))
    assert evidence["skipped_updates"] == {"caller": 0, "scaler": 0, "both": 0, "optimizer": 1}
    assert evidence["kind_checks"]["loss_scale_trouble"]["value"] == "not_configured"


@pytest.mark.parametrize("updates", [False, True], ids=["no-updates", "updates"])
def test_a_skip_flag_that_is_not_0_d_is_listed_as_not_read_and_capture_goes_on(tmp_path, out, caplog, updates):
    """A SkipStepAdamW whose `step_skipped` is a tensor of shape (1,) instead of 0-d: the step call takes only a 0-d
    flag, so the callback gives it none and says why instead (`skip_flag_not_read`). Each update then reads skipped
    by the optimizer with that reason, as a flag that cannot be read at the flush does, the evidence lists the steps
    under `not_checked` (`skip_flag`), and capture goes on to the end with nothing said; the records have the keys of
    the plain loop that does the same. Before, the step call's TypeError stopped capture for the rest of the run."""
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import WIDE_FLAG_WHY, plain_loop
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import records as plain_records

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw", steps=3))
    optim = trainer.train_module.optim
    optim.__class__ = type("WideFlagAdamW", (type(optim),), {"step_skipped": property(lambda self: torch.zeros(1))})
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=updates))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    assert _said(caught, caplog.records) == []
    assert _end(out)["outcome"] == "closed" and not (out / f"{RUN}.rank0.stop.json").exists()
    records = _records(out)
    assert [r["step"] for r in records] == [1, 2, 3]
    for record in records:
        assert [record.get(k) for k in ("step_skipped", "step_skipped_by", "step_skipped_not_read")] == [
            True, "optimizer", WIDE_FLAG_WHY]
        assert "update_rms" not in record
    if updates:
        assert records[0]["update_not_read"]["WideFlagAdamW"].endswith("this one has no 0-d step_skipped tensor")
    evidence = tensorquill.build_evidence(_rows(out))
    assert [c for c in evidence["not_checked"] if c.get("check") == "skip_flag"] == [
        {"check": "skip_flag", "kinds": ["grad_spike"], "steps": 3, "first_step": 1, "reason": WIDE_FLAG_WHY}]
    if not updates:
        (tmp_path / "plain").mkdir()
        plain_loop(tmp_path / "plain", steps=3, skip_at=set(), wide_flag=True)
        olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in records}
        assert olmo_keys == {frozenset(r) for r in plain_records(tmp_path / "plain")} and len(olmo_keys) == 1


def test_with_an_optimizer_that_does_not_skip_no_record_says_anything_of_skipping(tmp_path, out):
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert all("step_skipped" not in r for r in _records(out))


def test_with_skip_step_adamw_the_records_have_the_keys_of_the_plain_loop_with_its_skipping_optimizer(tmp_path, out):
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import plain_loop, records

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    (tmp_path / "plain").mkdir()
    plain_loop(tmp_path / "plain", skip_at=set())
    olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in _records(out)}
    plain_keys = {frozenset(r) for r in records(tmp_path / "plain")}
    assert olmo_keys == plain_keys and len(olmo_keys) == 1 and "step_skipped" in next(iter(olmo_keys))


class _UpdateSpy(_SkipSpy):
    """As `_SkipSpy`, and keeps each parameter's change over each update as an RMS (`sizes`), from the weights before
    the optimizer's step (`pre_optim_step`) and after it (`post_train_batch`)."""

    def __init__(self, at: int) -> None:
        super().__init__(at)
        self.sizes: dict[int, dict[str, float]] = {}

    def pre_optim_step(self) -> None:
        super().pre_optim_step()
        self.before = {n: p.detach().double().clone() for n, p in self.trainer.train_module.model.named_parameters()}

    def post_train_batch(self) -> None:
        if self.trainer.get_metric("optim/step skipped") is not None:
            super().post_train_batch()
        self.sizes[self.trainer.global_step] = {
            n: ((p.detach().double() - self.before[n]).norm() / p.numel() ** 0.5).item()
            for n, p in self.trainer.train_module.model.named_parameters()}


UPDATE_SPIKE_AT = 10


@pytest.mark.parametrize("foreach", [True, False], ids=["foreach", "for-loop"])
@pytest.mark.parametrize("stepfix", [True, False], ids=["stepfix", "no-stepfix"])
def test_skip_step_adamws_update_sizes_are_the_weights_change_and_a_skipped_update_has_none(tmp_path, out, foreach,
                                                                                            stepfix):
    """With `updates=True` the callback registers `SkipStepAdamWReader` for SkipStepAdamW and reads the sizes after each
    step. With a rolling window of 8 losses SkipStepAdamW decides from update 5 on, and skips the update with the loss
    spike planted at update 10: that record has no size and nothing is said; every other update's size is the
    weights' change (weight decay 0), after the skip as before it, when the optimizer's step count is behind the
    trainer's numbering (with its step increment fix) or never moves (without it). The tolerance, a relative 5e-4,
    covers the rounding of the float32 weights the change is taken from (at most 6.9e-5 measured on Dec 16, 2026);
    reading by the trainer's numbering instead is off by 5% or more after the skip."""
    trainer = _build(_configs(tmp_path, optim="skip_step_adamw", weight_decay=0.0, rolling_interval_length=8,
                              foreach=foreach, step_increment_bugfix=stepfix))
    spy = _UpdateSpy(UPDATE_SPIKE_AT)
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert [s for s, v in spy.skipped.items() if v] == [UPDATE_SPIKE_AT]
    assert [r["step"] for r in records if "update_rms" not in r] == [UPDATE_SPIKE_AT]
    for record in records:
        if record["step"] != UPDATE_SPIKE_AT:
            assert record["update_rms"] == pytest.approx(spy.sizes[record["step"]], rel=5e-4), record["step"]
    assert all("update_not_read" not in r for r in records)


@pytest.mark.parametrize("auto", [False, True], ids=["flag-given", "hooks"])
@pytest.mark.parametrize("foreach", [True, False], ids=["foreach", "for-loop"])
def test_a_plain_loop_on_skip_step_adamw_registers_the_reader_with_one_call(foreach, auto):
    """SkipStepAdamW itself in a plain loop, without OLMo-core's trainer: the loop gives it each loss, a spike is planted
    at update 10, and the reader is registered in the `init` call. Every applied update's size is the weights' change
    (float64, weight decay 0) and the skipped one has none, and reads skipped by the optimizer: with the flag given to
    `step`, and with the optimizer hooks ending the steps, where the reader hands the flag over. Nothing is said."""
    from olmo_core.optim import SkipStepAdamW

    from tensorquill.readers.olmo_core import SkipStepAdamWReader

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).double()
    optim = SkipStepAdamW(model.parameters(), lr=1e-2, weight_decay=0.0, rolling_interval_length=8, foreach=foreach)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, auto_step=auto, updates=True,
                               update_readers={SkipStepAdamW: SkipStepAdamWReader()}, run_id=RUN)
    sizes, skipped = [], []
    for update in range(1, 17):
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        loss = model(torch.randn(5, 4, dtype=torch.float64)).square().mean()
        loss.backward()
        optim.latest_loss = loss.detach() * (1000 if update == UPDATE_SPIKE_AT else 1)
        optim.step()
        if not auto:
            session.record_updates(optim)
        optim.zero_grad()
        if not auto:
            session.step(skipped=optim.step_skipped)
        skipped.append(optim.step_skipped.item() == 1.0)
        sizes.append({n: ((p.detach() - before[n]).norm() / p.numel() ** 0.5).item() for n, p in model.named_parameters()})
    session.close()
    records = sink.records
    assert [i + 1 for i, s in enumerate(skipped) if s] == [UPDATE_SPIKE_AT]
    assert len(records) == 16 and [i + 1 for i, r in enumerate(records) if "update_rms" not in r] == [UPDATE_SPIKE_AT]
    for i, record in enumerate(records):
        if not skipped[i]:
            assert record["update_rms"] == pytest.approx(sizes[i], rel=1e-6), record["step"]
    assert [i + 1 for i, r in enumerate(records) if r["step_skipped"]] == [UPDATE_SPIKE_AT]
    assert records[UPDATE_SPIKE_AT - 1]["step_skipped_by"] == "optimizer"
    assert [r["update_not_read"] for r in records if "update_not_read" in r] == []


def test_with_updates_a_reader_given_for_skip_step_adamw_wins_over_the_callbacks(tmp_path, out):
    from olmo_core.optim import SkipStepAdamW

    from tensorquill.capture_updates import UpdateReader

    class Refuses(UpdateReader):
        def after(self, optimizer, before):
            return {p: "the caller's own reader" for g in optimizer.param_groups for p in g["params"]}

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True,
                                                            update_readers={SkipStepAdamW: Refuses()}))
    trainer.fit()
    records = _records(out)
    assert all("update_rms" not in r for r in records)
    said = [r["update_not_read"] for r in records if "update_not_read" in r]
    assert len(said) == 1 and said[0]["SkipStepAdamW"] == "the caller's own reader"


def test_with_updates_adamw_is_read_after_each_step(tmp_path, out):
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert len(records) == STEPS
    assert all(r["update_rms"].keys() == {n for n, _ in trainer.train_module.model.named_parameters()}
               for r in records)
    assert all("update_not_read" not in r for r in records)


def test_with_updates_skip_step_lion_is_named_as_not_read(tmp_path, out):
    trainer = _build(_configs(tmp_path, optim="skip_step_lion"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert len(records) == STEPS and all("update_rms" not in r for r in records)
    said = [r["update_not_read"] for r in records if "update_not_read" in r]
    assert len(said) == 1 and list(said[0]) == ["SkipStepLion"]
    assert said[0]["SkipStepLion"].startswith("SkipStepLion is not Adam or AdamW")


class _ReadsTheOptimizerStateFirst(Callback):
    """Reads the optimizer's state through `torch.distributed.checkpoint` once before the first update, after capture
    has started, as a checkpoint save there would: PyTorch steps the optimizer at a rate of 0 to create its state."""

    priority = 50

    def pre_train(self) -> None:
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

        train_module = self.trainer.train_module
        get_optimizer_state_dict(train_module.model, train_module.optim)


@pytest.mark.parametrize("optim", ["adamw", "skip_step_adamw"])
def test_with_updates_pytorchs_step_that_creates_the_optimizer_state_is_no_update_read(tmp_path, out, optim):
    """The step post-hook also runs at that step and reads it; the first update's read replaces it before the update
    is ended, so every record's sizes are its own update's (SkipStepAdamW's count of steps then starts at 1, and its
    reader reads by that count)."""
    trainer = _build(_configs(tmp_path, optim=optim, weight_decay=0.0))
    spy = _UpdateSpy(at=0)
    trainer.add_callback("spy", spy)
    trainer.add_callback("state", _ReadsTheOptimizerStateFirst())
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    for record in records:
        assert record["update_rms"] == pytest.approx(spy.sizes[record["step"]], rel=5e-4), record["step"]
    assert all("update_not_read" not in r for r in records)


def test_reading_skip_step_adamws_update_sizes_adds_no_host_read(tmp_path, monkeypatch):
    """Every read of a tensor's value on the host while the trainer runs, OLMo-core's own and the flush at the end
    included, is counted; the count is the same with update sizes on as off (402 each on Dec 16, 2026)."""
    from test_optimizer_skip_flag import _Syncs

    monkeypatch.setenv("TENSORQUILL_QUIET", "1")
    counts = {}
    for updates in (False, True):
        monkeypatch.setenv("TENSORQUILL_DIR", str(tmp_path / f"records-{updates}"))
        trainer = _build(_configs(tmp_path / str(updates), optim="skip_step_adamw", rolling_interval_length=8))
        trainer.add_callback("spy", _SkipSpy(UPDATE_SPIKE_AT))
        trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=updates, every=64))
        with _Syncs() as syncs:
            trainer.fit()
        counts[updates] = syncs.count
    assert counts[True] == counts[False] > 0


def test_with_update_sizes_the_records_have_the_keys_of_the_plain_loop_reading_them(tmp_path, out):
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import plain_loop, records

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    (tmp_path / "plain").mkdir()
    plain_loop(tmp_path / "plain", skip_at=set(), updates=True)
    olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in _records(out)}
    plain_keys = {frozenset(r) for r in records(tmp_path / "plain")}
    assert olmo_keys == plain_keys and len(olmo_keys) == 1 and "update_rms" in next(iter(olmo_keys))


WALL_CLOCK = ("ts", "attempt", "data_wait", "step_time", "system")


def _without_wall_clock(records):
    return [{k: v for k, v in r.items() if k not in WALL_CLOCK} for r in records]


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "not-marked"])
def test_the_dry_run_batch_is_left_out_of_the_first_record(tmp_path, out, monkeypatch, marked):
    """Every record, the first included, equals that of a reference run in which the test replaces OLMo-core's dry run
    with nothing and the marker with one that marks nothing (its mock batch is drawn from a generator of its own, so the
    global stream is the same either way). The test runs the dry run with the embeddings scaled by 100 and puts them back exactly after it, so the dry run's
    activations are larger than any step's and its largest magnitude would be kept as the first step's.
    `not-marked`: with `Session.not_a_step` made to mark nothing, the first record differs, so the test can fail.
    The checkpoint saves are left out of the comparison: the two runs save into folders of their own."""
    if not marked:
        from tensorquill.capture import Session
        from tensorquill.capture_step import NotAStep

        monkeypatch.setattr(Session, "not_a_step", lambda self: NotAStep())
    trainer = _build(_configs(tmp_path / "run", steps=6))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    dry_runs = []
    real = trainer.train_module.train_batch
    embeddings = trainer.train_module.model.embeddings.weight

    def train_batch(batch, dry_run=False):
        dry_runs.append(dry_run)
        if not dry_run:
            return real(batch, dry_run)
        kept = embeddings.detach().clone()
        with torch.no_grad():
            embeddings.mul_(100.0)
        try:
            return real(batch, dry_run)
        finally:
            with torch.no_grad():
                embeddings.copy_(kept)

    trainer.train_module.train_batch = train_batch
    trainer.fit()
    assert dry_runs[0] is True and dry_runs.count(True) == 1
    reference_out = tmp_path / "reference-records"
    with pytest.MonkeyPatch.context() as patch:
        from tensorquill.capture import Session
        from tensorquill.capture_step import NotAStep

        patch.setenv("TENSORQUILL_DIR", str(reference_out))
        patch.setattr(Session, "not_a_step", lambda self: NotAStep())
        reference = _build(_configs(tmp_path / "reference", steps=6))
        reference.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
        reference._dry_run_batch = lambda: None
        reference.fit()
    got, expected = (_without_wall_clock([{k: v for k, v in r.items() if k != "checkpoint"} for r in _records(folder)])
                     for folder in (out, reference_out))
    assert [r["step"] for r in got] == list(range(1, 7))
    if marked:
        assert got == expected
    else:
        assert got[0]["layers"] != expected[0]["layers"] and got[1:] == expected[1:]


def test_a_fit_with_nothing_left_to_train_ends_the_marker_at_its_close(tmp_path, out):
    """A second attempt that loads the last step runs no dry run and no epoch: the marker opened in `pre_train` is
    ended by the session's close, which writes the end file, and the attempt records nothing. Its load and the save
    OLMo-core makes of step 3 again have no step in memory to carry them: each is left out, said once (the kept
    decision of saves and loads placed on a step's record)."""
    said = []
    for steps in (3, 3):
        trainer = _build(_configs(tmp_path, steps=steps), save_interval=3)
        trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.fit()
        said.append([str(w.message).split(":")[1].strip() for w in caught if "TensorQuill" in str(w.message)])
        assert trainer.global_step == 3
    assert said == [[], ["checkpoint saves recorded after the last step (after steps 3) were left out of the records",
                         "a checkpoint load recorded after the last step was left out of the records"]]
    assert [r["step"] for r in _records(out)] == [1, 2, 3]
    assert _end(out)["outcome"] == "closed"


class _Microbatch(Callback):
    """Sets the train module's microbatch size, in tokens, at the first epoch, after OLMo-core's `pre_train` has
    checked it divides the batch, so the batch splits unevenly."""

    priority = 0

    def __init__(self, tokens: int) -> None:
        self.tokens = tokens

    def pre_epoch(self) -> None:
        self.trainer.train_module.rank_microbatch_size = self.tokens


@pytest.mark.parametrize("instances", [2, 3, 1], ids=["even", "uneven", "one-each"])
def test_each_record_says_how_many_microbatches_olmo_core_split_its_batch_into(tmp_path, out, instances):
    """Each update's count equals the training forwards the test counts on the model between OLMo-core's steps,
    and the test's own arithmetic: a batch of 4 sequences in microbatches of `instances` sequences is
    ceil(4 / instances) of them (2, then 2 of 3 and 1 sequences, then 4). The dry run's forwards, at step 0, and
    nothing else, are left out."""
    trainer = _build(_configs(tmp_path, steps=6))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    if instances != 2:
        trainer.add_callback("microbatch", _Microbatch(instances * SEQ))
    forwards: dict[int, int] = {}

    def count(module, args):
        if module.training and torch.is_grad_enabled():
            forwards[trainer.global_step] = forwards.get(trainer.global_step, 0) + 1

    trainer.train_module.model.register_forward_pre_hook(count)
    trainer.fit()
    worked_out = -(-4 // instances)
    assert forwards.pop(0) == 2  # the dry run, split by the configured size
    assert forwards == dict.fromkeys(range(1, 7), worked_out)
    assert [(r["step"], r["microbatches"]) for r in _records(out)] == list(forwards.items())
    assert not any("microbatches_noted" in r for r in _records(out))


def test_the_callback_refuses_the_old_name_update_adapters_when_made_as_an_invented_option():
    """The callback checks its keywords against `init`'s options when it is made: `update_adapters=` is none of them
    and is refused there with the same exception and message as a made-up name, never passed on or translated."""
    said = {}
    for name in ("update_adapters", "made_up_option"):
        with pytest.raises(TypeError) as raised:
            TensorQuillCallback(run_id=RUN, updates=True, **{name: {}})
        said[name] = (type(raised.value), str(raised.value).replace(name, "<name>"))
        assert name in str(raised.value)
    assert said["update_adapters"] == said["made_up_option"]
