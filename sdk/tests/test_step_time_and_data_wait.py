"""Pauses in `step_time` and `data_wait` (lane V1, C20 / SDK-12): time under a marked pause is out of
`step_time`, and `time_data` fetches count only where the `DataLoader` timer's would (training phase,
the session's thread, not nested). Each test failed on `main` at 66b52d7, except the guard: a phase
left behind at a step counts as training time.
"""

from __future__ import annotations

import threading
import time

import pytest
import torch
from torch import nn

import tensorquill


def _steps(records: list[dict]) -> list[dict]:
    return [r for r in records if "step" in r]


# --- C20 / SDK-12: pauses in step_time and data_wait ------------------------------------------------


class Clock:
    """`time.perf_counter`, moved only by the test."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(time, "perf_counter", fake)
    return fake


def _batches(clock: Clock, n: int, cost: float):
    for _ in range(n):
        clock.now += cost  # the fetch
        yield torch.ones(2, 2)


def _train_step(session, model, opt, clock, batch):
    clock.now += 1.0  # forward, backward and the optimizer
    opt.zero_grad()
    model(batch).sum().backward()
    opt.step()


def test_a_marked_pause_is_not_in_step_time(clock):
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, grads=False, weights=False)
    loader = iter(session.time_data(_batches(clock, 3, 1.0)))
    for step in range(3):
        if step == 2:
            with session.phase("eval"):
                clock.now += 99.0  # validation, a checkpoint save
        _train_step(session, model, opt, clock, next(loader))
    session.close()
    rows = _steps(sink.records)
    assert [r["data_wait"] for r in rows] == [1.0, 1.0, 1.0]
    assert [r.get("step_time") for r in rows] == [None, 2.0, 2.0]


def test_time_data_fetches_under_an_eval_phase_are_not_data_wait(clock):
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, grads=False, weights=False)
    loader = iter(session.time_data(_batches(clock, 3, 1.0)))
    evaluation = session.time_data(_batches(clock, 3, 33.0))
    for step in range(3):
        if step == 2:
            with session.phase("eval"), torch.no_grad():
                for batch in evaluation:
                    model(batch)
        _train_step(session, model, opt, clock, next(loader))
    session.close()
    rows = _steps(sink.records)
    assert [r["data_wait"] for r in rows] == [1.0, 1.0, 1.0]
    assert rows[2]["step_time"] == 2.0


def test_a_nested_time_data_counts_a_fetch_once(clock):
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, grads=False, weights=False)
    loader = iter(session.time_data(session.time_data(_batches(clock, 2, 1.0))))
    for _ in range(2):
        _train_step(session, model, opt, clock, next(loader))
    session.close()
    assert [r["data_wait"] for r in _steps(sink.records)] == [1.0, 1.0]


def test_time_data_on_another_thread_is_not_data_wait(clock):
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, grads=False, weights=False)
    loader = iter(session.time_data(_batches(clock, 2, 1.0)))
    prefetch = iter(session.time_data(_batches(clock, 1, 50.0)))
    worker = threading.Thread(target=lambda: next(prefetch))  # a prefetch thread, as the global timer leaves out
    _train_step(session, model, opt, clock, next(loader))
    worker.start()
    worker.join()
    _train_step(session, model, opt, clock, next(loader))
    session.close()
    assert [r["data_wait"] for r in _steps(sink.records)] == [1.0, 1.0]


def test_an_unmarked_evaluation_loop_is_not_data_wait_but_a_training_fetch_in_eval_mode_is(clock):
    from torch.utils.data import DataLoader

    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, grads=False, weights=False, data_wait=True)

    class Slow(torch.utils.data.Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            clock.now += 10.0
            return torch.ones(2)

    train = iter(session.time_data(_batches(clock, 3, 1.0)))
    _train_step(session, model, opt, clock, next(train))
    model.eval()  # a hand-written evaluation, no session.phase: the DataLoader timer and time_data
    with torch.no_grad():
        for batch in DataLoader(Slow(), batch_size=2):
            model(batch)
        for batch in session.time_data(_batches(clock, 2, 10.0)):
            model(batch)
    _train_step(session, model, opt, clock, next(train))  # still in eval mode, gradients on: training
    model.train()
    _train_step(session, model, opt, clock, next(train))
    session.close()
    assert [r["data_wait"] for r in _steps(sink.records)] == [1.0, 1.0, 1.0]


def test_a_phase_left_behind_at_a_step_is_training_time(clock):
    # A callback that set "eval" and missed its end: the step that ends it ran training all along.
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, grads=False, weights=False)
    loader = iter(session.time_data(_batches(clock, 3, 1.0)))
    _train_step(session, model, opt, clock, next(loader))
    session.set_phase("eval")
    clock.now += 5.0
    _train_step(session, model, opt, clock, torch.ones(2, 2))
    _train_step(session, model, opt, clock, next(loader))
    session.close()
    rows = _steps(sink.records)
    assert [r.get("step_time") for r in rows] == [None, 6.0, 2.0]
