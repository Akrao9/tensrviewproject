"""Evaluations marked as a phase and checkpoint saves and loads on the record, by TensorQuill's OLMo-core callback on
the tiny OLMo-core trainer of `test_olmo_core_callback.py` (CPU, nothing downloaded, nothing compiled).

The callback runs each of OLMo-core's evaluators (its `EvaluatorCallback` base class) under `session.set_phase("eval")`
and back to "train", ticks the session before each evaluation batch (`train_module.eval_batch`), and records each
checkpoint OLMo-core saves or loads with
`session.checkpoint_files(folder, event=..., after_step=..., record_folder=True)`.

Deliberate breaks, made in `olmo_core.py` and taken out again (Dec 17, 2026, macOS, Python 3.12, PyTorch 2.11.0,
OLMo-core 2.6.0): the phase not set back after an evaluation (set with `set_phase("eval")` alone) fails 3 tests
here, the step-time one among them; a save recorded without the step in its folder's name, so that an asynchronous
one lands on the step in progress, fails the 3 cases of the saves test; no tick in `eval_batch` fails 2, the real
server's among them.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import Future

import pytest

pytest.importorskip("olmo_core", reason="needs OLMo-core (pip install ai2-olmo-core)")

import torch  # noqa: E402
from olmo_core.data.utils import get_labels  # noqa: E402
from olmo_core.train.callbacks import Callback, EvaluatorCallback  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill import judge  # noqa: E402
from tensorquill.beatfile import beat_file_path  # noqa: E402
from tensorquill.evidence import read_watchdog  # noqa: E402
from tensorquill.integrations.olmo_core import TensorQuillCallback  # noqa: E402
from test_olmo_core_callback import RUN, SEQ, STEPS, VOCAB, _build, _configs, _records, _rows, out  # noqa: E402,F401


def _batch() -> dict:
    return {"input_ids": torch.randint(2, VOCAB, (2, SEQ), generator=torch.Generator().manual_seed(0))}


def _beat(folder) -> dict:
    try:
        return json.loads(beat_file_path(folder / f"{RUN}.rank0.jsonl").read_text())
    except (OSError, ValueError):
        return {}


class _Evaluation(EvaluatorCallback):
    """An evaluator on OLMo-core's evaluator base: `batches` batches through the train module's `eval_batch`, each
    `pause` seconds long. It notes, for each evaluation, the step and the phase the beat file says while it runs
    (waiting up to 5 s for it to say "eval"), and raises at `raise_at`."""

    def __init__(self, folder, *, batches=1, pause=0.0, raise_at=None, each=None, **options) -> None:
        super().__init__(**options)
        self.folder, self.batches, self.pause, self.raise_at, self.each = folder, batches, pause, raise_at, each
        self.seen: list[tuple[int, str | None]] = []

    def perform_eval(self, prefix: str = "eval") -> None:
        deadline = time.monotonic() + 5
        while _beat(self.folder).get("phase") != "eval" and time.monotonic() < deadline:
            time.sleep(0.02)
        self.seen.append((self.trainer.global_step, _beat(self.folder).get("phase")))
        if self.trainer.global_step == self.raise_at:
            raise RuntimeError("the evaluator raised")
        for _ in range(self.batches):
            batch = _batch()
            with torch.no_grad():
                self.trainer.train_module.eval_batch(batch, labels=get_labels(batch))
            time.sleep(self.pause)
            if self.each is not None:
                self.each()


class _NotAnEvaluator(Callback):
    """A callback of the experiment's own that runs an evaluation batch at step 4, outside OLMo-core's evaluator
    base."""

    def __init__(self) -> None:
        self.phases: list[str] = []

    def post_step(self) -> None:
        if self.trainer.global_step == 4:
            batch = _batch()
            with torch.no_grad():
                self.trainer.train_module.eval_batch(batch, labels=get_labels(batch))
            self.phases.append(self.trainer.callbacks["tensorquill"].session._phase)


def _fit(tmp_path, *callbacks, steps=STEPS, save_interval=1000, save_async=False, **options):
    configs = _configs(tmp_path, steps=steps)
    trainer = _build(configs, save_interval=save_interval)
    trainer.callbacks["checkpointer"].save_async = save_async
    for name, callback in callbacks:
        trainer.add_callback(name, callback)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, **options))
    return trainer


def test_each_evaluation_of_an_olmo_core_evaluator_is_marked_and_another_callbacks_is_not(tmp_path, out,
                                                                                         monkeypatch):
    """At start-up, every 6 updates (where a flush is due too, `every=6`) and at the finish, the beat file says
    "eval" while OLMo-core's evaluator runs, and "train" again after; an evaluation batch another callback runs is
    not marked. The session is ticked once a batch. Each evaluation goes back to the phase it interrupted: the one at
    start-up to "not_a_step", the marker the callback holds open around OLMo-core's dry-run batch until the first
    epoch, the others to "train", before the next update."""
    phases = []
    set_phase = tensorquill.Session.set_phase

    def noted(self, phase="train"):
        phases.append(phase)
        return set_phase(self, phase)

    monkeypatch.setattr(tensorquill.Session, "set_phase", noted)
    ticks = []
    tick = tensorquill.Session.tick
    monkeypatch.setattr(tensorquill.Session, "tick", lambda self: ticks.append(1) or tick(self))
    evaluator = _Evaluation(out, batches=3, eval_interval=6, eval_on_startup=True, eval_on_finish=True)
    other = _NotAnEvaluator()
    _fit(tmp_path, ("eval", evaluator), ("other", other), every=6).fit()
    assert evaluator.seen == [(0, "eval"), (6, "eval"), (12, "eval"), (18, "eval"), (24, "eval"), (24, "eval")]
    assert phases == ["not_a_step", "eval", "not_a_step", "train", *["eval", "train"] * 5]
    assert other.phases == ["train"]
    assert len(ticks) == 3 * 6 + 1
    assert _beat(out)["phase"] == "train"
    assert [r["step"] for r in _records(out)] == list(range(1, STEPS + 1))


def test_an_evaluation_is_left_out_of_the_next_updates_step_time(tmp_path, out):
    """With `data_wait=True`, an evaluation of a second at update 6 is not in update 7's `step_time`."""
    evaluator = _Evaluation(out, batches=1, pause=1.0, eval_interval=6)
    _fit(tmp_path, ("eval", evaluator), data_wait=True).fit()
    times = {r["step"]: r["step_time"] for r in _records(out) if r.get("step_time") is not None}
    assert set(range(2, STEPS + 1)) <= set(times)
    assert times[7] < 0.5 and times[13] < 0.5


_BINARY = judge.find_binary()


@pytest.mark.skipif(_BINARY is None or not os.path.isfile(_BINARY),
                    reason="tensorquill-server is not built (TENSORQUILL_SERVER_BIN)")
def test_a_long_evaluation_reads_as_evaluating_on_the_server_and_never_as_stuck(tmp_path, out):
    """Through the real server, silent after 1 s without a step and stuck after 3 s of a pause with no sign of work:
    evaluations of 6 s whose batches tick the session every 0.2 s, at start-up (before any step, inside the marker
    around OLMo-core's dry-run batch), at update 6 and at the finish (update 7), read in phase "eval", starting
    before the first step and paused after it, never silent, the run active throughout and with no stall incident."""
    store = tmp_path / "store"
    server = subprocess.Popen(
        [_BINARY, "--listen", "127.0.0.1:0", "--store", str(store), "--silent-seconds", "1", "--silent-factor", "0",
         "--critical-seconds", "30", "--pause-seconds", "3", "--watchdog-seconds", "0.1", "--flush-seconds", "0.2"],
        stdout=subprocess.PIPE, text=True, env={k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"})
    try:
        endpoint = f"grpc://127.0.0.1:{int(server.stdout.readline().rsplit(':', 1)[1])}"
        run_dir = store / "runs" / RUN
        seen = []

        def look():
            status = read_watchdog(run_dir / "watchdog.json")
            if status and status.get("ranks"):
                seen.append((evaluator.trainer.global_step, status["ranks"][0]["state"], status["ranks"][0]["phase"],
                             status.get("summary")))

        evaluator = _Evaluation(out, batches=30, pause=0.2, each=look, eval_interval=6, eval_on_startup=True,
                                eval_on_finish=True)
        _fit(tmp_path, ("eval", evaluator), steps=7, every=3, endpoint=endpoint, heartbeat_seconds=0.2).fit()
        assert {step for step, _, phase, _ in seen if phase == "eval"} == {0, 6, 7}
        assert not [look for look in seen if look[1] == "silent" or look[3] != "active"], seen
        assert {(state, phase) for step, state, phase, _ in seen if step == 0} == {("starting", "eval")}
        assert ("paused", "eval") in {(state, phase) for step, state, phase, _ in seen if step in (6, 7)}
        incidents = tensorquill.build_evidence(run_dir)["incidents"]
        assert not [i for i in incidents if i["kind"] in ("job_stalled", "rank_silent")]
    finally:
        server.send_signal(signal.SIGTERM)
        server.wait(20)
        server.stdout.close()


def test_an_evaluator_that_raises_leaves_the_session_closed_in_the_training_phase(tmp_path, out):
    evaluator = _Evaluation(out, eval_interval=6, raise_at=12)
    with pytest.raises(RuntimeError, match="the evaluator raised"):
        _fit(tmp_path, ("eval", evaluator)).fit()
    assert evaluator.seen == [(6, "eval"), (12, "eval")]
    end = json.loads((out / f"{RUN}.rank0.end.json").read_text())
    assert end["outcome"] == "raised"
    assert _beat(out)["phase"] == "train"


_OPENING = threading.local()
_OPENED: list[str] = []


def _audit(event, args):
    if event == "open" and getattr(_OPENING, "on", False):
        _OPENED.append(str(args[0]))


sys.addaudithook(_audit)


def _watch_opens(monkeypatch):
    """What `Session.checkpoint_files` opens, on whatever thread it runs."""
    _OPENED.clear()
    checkpoint_files = tensorquill.Session.checkpoint_files

    def watched(self, *args, **kwargs):
        _OPENING.on = True
        try:
            return checkpoint_files(self, *args, **kwargs)
        finally:
            _OPENING.on = False

    monkeypatch.setattr(tensorquill.Session, "checkpoint_files", watched)


class _LateSaves(Callback):
    """OLMo-core's asynchronous saves held back by two updates: the save of step N completes on its own thread during
    update N + 2, which waits until OLMo-core has reported it to the callbacks, and the one of step `fail_at` fails
    then instead. So each completes while later updates run, at the same update on every run."""

    def __init__(self, trainer, fail_at=None) -> None:
        self.fail_at = fail_at
        self.gates: dict[int, tuple[threading.Event, threading.Event]] = {}
        checkpointer = trainer.checkpointer
        save_async = checkpointer.save_async

        def held(path, *args, **kwargs):
            inner = save_async(path, *args, **kwargs)
            step = int(str(path).rstrip("/").rsplit("step", 1)[-1])
            release, reported = self.gates[step] = (threading.Event(), threading.Event())
            outer: Future = Future()

            def finish():
                try:
                    inner.result()
                    release.wait(30)
                    if step == fail_at:
                        raise OSError("the save failed")
                    outer.set_result(None)
                except BaseException as error:  # noqa: BLE001
                    outer.set_exception(error)

            threading.Thread(target=finish).start()
            return outer

        checkpointer.save_async = held

    def pre_train(self) -> None:
        ours = self.trainer.callbacks["tensorquill"]
        report = ours.post_checkpoint_saved

        def reported(path):
            report(path)
            gate = self.gates.get(int(str(path).rstrip("/").rsplit("step", 1)[-1]))
            if gate is not None:
                gate[1].set()

        ours.post_checkpoint_saved = reported

    def post_step(self) -> None:
        step = self.trainer.global_step - 2
        if step in self.gates:
            release, reported = self.gates[step]
            release.set()
            if step != self.fail_at:
                assert reported.wait(30)


def _saves(rows):
    return [(r["step"], r["checkpoint"]["save"]) for r in rows if "save" in r.get("checkpoint", {})]


_IN_MEMORY = [(1, 0), (5, 5), (10, 10), (15, 15), (20, 20), (24, 24)]


@pytest.mark.parametrize("save_async, every, placed", [
    (False, 50, _IN_MEMORY), (True, 50, _IN_MEMORY),
    (True, 4, [(1, 0), (5, 5), (13, 10), (17, 15), (21, 20), (24, 24)]),
], ids=["sync", "async", "async-flushed-every-4"])
def test_every_save_and_the_resumes_load_are_on_the_record_and_raise_no_incident(tmp_path, out, monkeypatch,
                                                                                save_async, every, placed):
    """Saves at step 0 (before training), every 5 updates and at the end (24, synchronous) are each on the record with
    their folder and the step in its name: a synchronous one on that step's record, an asynchronous one completed
    two updates on (`_LateSaves`) on that step's record while it is in memory, else on the next; save 0 is on update
    1's. Flushed every 4 updates, the rows of steps 10, 15 and 20 are written before their saves complete, which go
    on the next rows. A second attempt loads step 24: the load is on update 25's record with its folder and the step in its name (`saved_after_step`). Nothing in a
    folder is opened, nothing is claimed of its contents, no incident is raised, and the resume is listed as not
    checked, with why."""
    _watch_opens(monkeypatch)
    first = _fit(tmp_path, save_interval=5, save_async=save_async, every=every)
    if save_async:
        first.add_callback("late", _LateSaves(first))
    first.fit()
    rows = _rows(out)
    saves = _saves(rows)
    assert [save["after_step"] for _, save in saves] == [0, 5, 10, 15, 20, 24]
    for at, save in saves:
        step = save["after_step"]
        assert save == {"components": {}, "contents": {"state": "unavailable", "why": "layout"},
                        "folder": str(tmp_path / "save" / f"step{step}"), "after_step": step}
    assert [(at, save["after_step"]) for at, save in saves] == placed
    second = _fit(tmp_path, steps=30, save_interval=1000)
    second.fit()
    rows = _rows(out)
    [(at, load)] = [(r["step"], r["checkpoint"]["load"]) for r in rows if "load" in r.get("checkpoint", {})]
    assert at == 25 and load["folder"] == str(tmp_path / "save" / "step24") and load["saved_after_step"] == 24
    assert load["contents"] == {"state": "unavailable", "why": "layout"} and load["components"] == {}
    assert not [name for name in _OPENED if str(tmp_path / "save") in name]
    evidence = tensorquill.build_evidence(rows)
    assert evidence["incidents"] == []
    assert any(item["check"] == "resume_state" and "not read" in item["reason"] for item in evidence["not_checked"])


def test_an_asynchronous_save_that_completes_after_the_last_update_is_on_the_last_record(tmp_path, out):
    """Saves every 11 updates, asynchronous and completed two updates on, flushed every 4: the save of step 22
    completes during the final save of step 24, after the last update, when the only record in memory is update 24's
    and carries that final save. It is on that record too, under `more_saves`, with its own step and folder; every
    save OLMo-core completed is on the record and nothing is said."""
    import warnings

    trainer = _fit(tmp_path, save_interval=11, save_async=True, every=4)
    trainer.add_callback("late", _LateSaves(trainer))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    rows = _rows(out)
    found = sorted([save["after_step"] for _, save in _saves(rows)]
                   + [more["after_step"] for r in rows for more in r.get("checkpoint", {}).get("more_saves", [])])
    assert found == [0, 11, 22, 24] == sorted(int(p.name[4:]) for p in (tmp_path / "save").iterdir())
    [last] = [r["checkpoint"] for r in rows if r.get("step") == STEPS and r.get("seq") is None]
    assert last["save"]["after_step"] == 24
    assert last["more_saves"] == [{"components": {}, "contents": {"state": "unavailable", "why": "layout"},
                                   "folder": str(tmp_path / "save" / "step22"), "after_step": 22}]
    assert [str(w.message) for w in caught if "TensorQuill" in str(w.message)] == []


def test_a_remote_or_missing_folder_is_recorded_as_text_and_nothing_raises_or_reaches_the_network(tmp_path, out,
                                                                                                    monkeypatch):
    """OLMo-core saves to and loads from a local or remote directory. A save the trainer reports at a remote folder
    and at one already gone, and a load of a remote folder in the middle of the run, are each on the record with the
    folder's text and why its contents were not read; no network call is made and training finishes."""
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("a network call")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)

    class Elsewhere(Callback):
        def post_step(self) -> None:
            ours = self.trainer.callbacks["tensorquill"]
            if self.trainer.global_step == 3:
                ours.post_checkpoint_saved("s3://bucket/run/step3")
            if self.trainer.global_step == 4:
                ours.post_checkpoint_saved(str(tmp_path / "gone" / "step4"))
            if self.trainer.global_step == 5:
                ours.post_checkpoint_loaded("gs://bucket/run/step2")

    trainer = _fit(tmp_path, ("elsewhere", Elsewhere()))
    trainer.fit()
    assert trainer.global_step == STEPS
    marks = {r["step"]: r["checkpoint"] for r in _rows(out) if "checkpoint" in r}
    assert marks[3]["save"] == {"components": {}, "contents": {"state": "unavailable", "why": "remote"},
                                "folder": "s3://bucket/run/step3", "after_step": 3}
    assert marks[4]["save"]["contents"]["why"] == "missing" and marks[4]["save"]["after_step"] == 4
    assert marks[6]["load"]["folder"] == "gs://bucket/run/step2" and marks[6]["load"]["saved_after_step"] == 2
    assert marks[6]["load"]["contents"] == {"state": "unavailable", "why": "remote"}


def test_a_remote_folders_credentials_query_and_fragment_never_reach_a_record(tmp_path, out):
    """A save the trainer reports at an S3 URL holding a key and secret, and a load of a GCS URL with a signed query
    and a fragment: each folder is on the record without them, the record names what was taken out
    (`folder_removed`), and neither the secret nor the signature is anywhere in the records file."""

    class Elsewhere(Callback):
        def post_step(self) -> None:
            ours = self.trainer.callbacks["tensorquill"]
            if self.trainer.global_step == 3:
                ours.post_checkpoint_saved("s3://AKIAKEY:s3cr3t@bucket/run/step3")
            if self.trainer.global_step == 5:
                ours.post_checkpoint_loaded("gs://bucket/run/step2?X-Goog-Signature=51gn3d#part")

    trainer = _fit(tmp_path, ("elsewhere", Elsewhere()))
    trainer.fit()
    marks = {r["step"]: r["checkpoint"] for r in _rows(out) if "checkpoint" in r}
    assert {k: marks[3]["save"][k] for k in ("folder", "folder_removed")} == {
        "folder": "s3://bucket/run/step3", "folder_removed": ["userinfo"]}
    assert {k: marks[6]["load"][k] for k in ("folder", "folder_removed")} == {
        "folder": "gs://bucket/run/step2", "folder_removed": ["query", "fragment"]}
    text = (out / f"{RUN}.rank0.jsonl").read_text()
    assert all(secret not in text for secret in ("AKIAKEY", "s3cr3t", "51gn3d", "X-Goog", "#part"))


@pytest.mark.parametrize("added", ["once", "under-two-names"])
def test_a_folder_loaded_again_is_recorded_again_once_each_time(tmp_path, out, added):
    """The same folder loaded at update 5 and again at update 8, each load reported to every callback as OLMo-core's
    `load_checkpoint` reports one: both loads are on the record, on the first step after each. With the callback
    added under two names, OLMo-core reports each load to it twice, and each is still recorded once."""

    class LoadsAgain(Callback):
        def post_step(self) -> None:
            if self.trainer.global_step in (5, 8):
                for callback in list(self.trainer.callbacks.values()):
                    callback.post_checkpoint_loaded(str(tmp_path / "save" / "step4"))

    trainer = _fit(tmp_path, ("loads", LoadsAgain()))
    if added == "under-two-names":
        trainer.add_callback("again", trainer.callbacks["tensorquill"])
    trainer.fit()
    loads = [(r["step"], r["checkpoint"]["load"]["folder"]) for r in _rows(out) if "load" in r.get("checkpoint", {})]
    assert loads == [(6, str(tmp_path / "save" / "step4")), (9, str(tmp_path / "save" / "step4"))]


@pytest.mark.parametrize("trouble", ["a-folder-name-with-no-step", "reading-the-step-raises"])
def test_a_save_whose_step_cannot_be_read_from_its_folder_is_recorded_and_nothing_reaches_olmo_core(
        tmp_path, out, monkeypatch, trouble):
    """A checkpointer whose folders hold no step in their name (a `CHECKPOINT_DIR` without "{step}", as "latest"), and
    one whose step could not be read at all: the save OLMo-core reports at update 3 is still on the record, on the
    step it was reported at, training finishes and no warning is given for the first; the second is said once."""
    import warnings

    from olmo_core.train.checkpoint import Checkpointer

    import tensorquill.integrations.olmo_core as integration

    if trouble == "reading-the-step-raises":
        def raises(*args):
            raise RuntimeError("the step could not be read")

        monkeypatch.setattr(integration, "_saved_step", raises)

    class NoStep(Checkpointer):
        CHECKPOINT_DIR = "latest"

    class Latest(Callback):
        """At update 3, reports a save as a checkpointer whose folder names hold no step would (OLMo-core 2.6.0's own
        cannot run so: it reads the step back from each folder's name)."""

        def post_step(self) -> None:
            if self.trainer.global_step == 3:
                checkpointer = self.trainer.checkpointer
                kind, checkpointer.__class__ = checkpointer.__class__, NoStep
                try:
                    self.trainer.callbacks["tensorquill"].post_checkpoint_saved(str(tmp_path / "elsewhere" / "latest"))
                finally:
                    checkpointer.__class__ = kind

    trainer = _fit(tmp_path, ("latest", Latest()))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    assert trainer.global_step == STEPS
    marks = {r["step"]: r["checkpoint"] for r in _rows(out) if "checkpoint" in r}
    if trouble == "a-folder-name-with-no-step":
        assert marks[3]["save"]["folder"] == str(tmp_path / "elsewhere" / "latest") and marks[3]["save"]["after_step"] == 3
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    assert len(said) == (trouble == "reading-the-step-raises"), said
    assert len(_records(out)) == STEPS and (out / f"{RUN}.rank0.end.json").exists()


def test_a_save_that_fails_is_not_recorded(tmp_path, out):
    """The asynchronous save of step 10 fails as it completes: OLMo-core reports no save for it and raises at its next
    wait for it; the saves before it are on the record and that one is not."""
    trainer = _fit(tmp_path, save_interval=5, save_async=True)
    trainer.add_callback("late", _LateSaves(trainer, fail_at=10))
    with pytest.raises(OSError, match="the save failed"):
        trainer.fit()
    assert [save["after_step"] for _, save in _saves(_rows(out))] == [0, 5]
