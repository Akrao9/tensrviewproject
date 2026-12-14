"""A step the GradScaler skipped carries no update size for the optimizers it skipped (Dec 14, 2026).

A fused optimizer's step is called on a skipped step too, with the scaler's verdict, and returns at once; the read after
it found the state of the step before, and the record held those sizes (zeros on a first step) as that step's update.
The record is built on the host after the block's copy, where `step_skipped` is decided: a parameter of an optimizer the
scaler skipped is left out of `update_rms` there, and only that optimizer's parameters, when another one stepped.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill


def _two_halves(skip_first_at=(), skip_both_at=(), fused=(True, True), steps=4):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))
    first = torch.optim.AdamW(model[0].parameters(), lr=1e-2, fused=fused[0])
    second = torch.optim.AdamW(model[2].parameters(), lr=1e-2, fused=fused[1])
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=2, updates=True, weights=False, layers=(), scaler=scaler):
        for at in range(steps):
            first.zero_grad()
            second.zero_grad()
            scaler.scale(model(torch.randn(8, 4)).pow(2).mean()).backward()
            if at in skip_first_at or at in skip_both_at:
                model[0].weight.grad[0, 0] = float("inf")
            if at in skip_both_at:
                model[2].weight.grad[0, 0] = float("inf")
            scaler.step(first)
            scaler.step(second)
            scaler.update()
    return sink.records


FIRST, SECOND = ["0.weight", "0.bias"], ["2.weight", "2.bias"]


def test_only_the_skipped_optimizers_parameters_lose_their_size():
    records = _two_halves(skip_first_at={1})
    assert [r["step_skipped"] for r in records] == [False, True, False, False]
    assert records[1]["step_skipped_part"] == {"skipped": 1, "of": 2}
    assert [list(r["update_rms"]) for r in records] == [FIRST + SECOND, SECOND, FIRST + SECOND, FIRST + SECOND]
    assert all("update_not_read" not in r for r in records)


def test_a_step_both_optimizers_skipped_has_no_update_rms():
    records = _two_halves(skip_both_at={0, 2})
    assert [r["step_skipped"] for r in records] == [True, False, True, False]
    assert ["update_rms" in r for r in records] == [False, True, False, True]
    assert "step_skipped_part" not in records[0]


def test_an_optimizer_whose_step_the_scaler_did_not_call_was_not_read_and_the_other_keeps_its_size():
    """A non-fused optimizer's step is not called on a skipped step, so nothing of it was read; the fused one that
    stepped keeps its size."""
    records = _two_halves(skip_first_at={1}, fused=(False, True))
    assert records[1]["step_skipped"] is True
    assert list(records[1]["update_rms"]) == SECOND


def test_judging_reads_the_same_with_the_sizes_gone():
    """A partly skipped step is not judged for `update_spike`, so the evidence is the same with the skipped optimizer's
    sizes put back on its record, as a capture from before Dec 14, 2026 wrote them."""
    records = _two_halves(skip_first_at={1}, steps=12)
    before = [{**r, "update_rms": {**dict.fromkeys(FIRST, 9.0), **r["update_rms"]}} if r["step"] == 1 else r
              for r in records]
    assert (list(records[1]["update_rms"]), list(before[1]["update_rms"])) == (SECOND, FIRST + SECOND)
    judged = tensorquill.build_evidence(records, update_window=4)
    assert judged == tensorquill.build_evidence(before, update_window=4)
    check = judged["kind_checks"]["update_spike"]
    assert (check["value"], check["records"]) == ("checked", 11)


def _by_hand(order, skip_first_at=(), skip_both_at=(), fused=(True, True), steps=4, every=2, reader=None,
             flush_between=False):
    """The loop of `_two_halves` with `auto_step=False`, its calls in `order`: "read-update-step" (the sizes read
    before `scaler.update()`), "update-read-step" (read after it) or "read-step-update" (`session.step()` before it, so
    the scaler's verdict is late). `reader` reads the first optimizer through `update_adapters`."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))
    first = torch.optim.AdamW(model[0].parameters(), lr=1e-2, fused=fused[0])
    second = torch.optim.AdamW(model[2].parameters(), lr=1e-2, fused=fused[1])
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    adapters = {first: reader} if reader is not None else None
    with tensorquill.init(model, sink=sink, every=every, updates=True, weights=False, layers=(), scaler=scaler,
                          auto_step=False, update_adapters=adapters) as session:
        for at in range(steps):
            first.zero_grad()
            second.zero_grad()
            scaler.scale(model(torch.randn(8, 4)).pow(2).mean()).backward()
            if at in skip_first_at or at in skip_both_at:
                model[0].weight.grad[0, 0] = float("inf")
            if at in skip_both_at:
                model[2].weight.grad[0, 0] = float("inf")
            scaler.step(first)
            scaler.step(second)
            if order == "read-update-step":
                session.record_updates(first)
                session.record_updates(second)
                scaler.update()
                session.step()
            elif order == "update-read-step":
                scaler.update()
                session.record_updates(first)
                session.record_updates(second)
                session.step()
            else:
                session.record_updates(first)
                session.record_updates(second)
                session.step()
                if flush_between:
                    session.flush()
                scaler.update()
    return sink.records


def _first_moment_reader(optimizer):
    """An outside reader for the first optimizer, read after its step: a size from the first moment, made anew at each
    call, so a skipped step's value is not the tensor of the step before and reads as measured."""
    return {p: torch.linalg.vector_norm(optimizer.state[p]["exp_avg"]).detach() * 1e-2
            for group in optimizer.param_groups for p in group["params"] if p in optimizer.state}


def _names(records):
    return [sorted(r.get("update_rms", {})) for r in records]


ALL = sorted(FIRST + SECOND)


@pytest.mark.parametrize("order", ["read-update-step", "update-read-step"])
def test_by_hand_the_skipped_optimizers_sizes_are_left_out_read_before_or_after_the_scalers_update(order):
    """With the sizes read after `scaler.update()`, which clears the scaler's verdicts for the next step, the verdict
    kept there leaves out the skipped optimizer's sizes as it does for sizes read before it; the one that stepped keeps
    its own, and the step after keeps both."""
    records = _by_hand(order, skip_first_at={1})
    assert [r["step_skipped"] for r in records] == [False, True, False, False]
    assert records[1]["step_skipped_part"] == {"skipped": 1, "of": 2}
    assert _names(records) == [ALL, sorted(SECOND), ALL, ALL]
    assert all("update_not_read" not in r for r in records)


@pytest.mark.parametrize("order", ["read-update-step", "update-read-step"])
def test_by_hand_a_step_both_optimizers_skipped_has_no_update_rms(order):
    records = _by_hand(order, skip_both_at={0, 2})
    assert [r["step_skipped"] for r in records] == [True, False, True, False]
    assert ["update_rms" in r for r in records] == [False, True, False, True]


@pytest.mark.parametrize("order", ["read-update-step", "update-read-step", "read-step-update"])
def test_by_hand_a_non_fused_optimizer_the_scaler_did_not_call_has_no_size_on_the_skipped_step(order):
    """By hand, `record_updates` reads a non-fused optimizer the scaler did not call, and finds the state of the step
    before: its sizes are left out as a fused one's are."""
    records = _by_hand(order, skip_first_at={1}, fused=(False, True))
    assert _names(records) == [ALL, sorted(SECOND), ALL, ALL]


@pytest.mark.parametrize("every", [1, 2, 3])
def test_by_hand_a_late_verdict_takes_the_sizes_off_the_step_it_judged_not_the_next(every):
    """`session.step()` before `scaler.update()`: the verdict arrives after the step ended. Its `step_skipped` lands on
    the next record, as before; the skipped optimizer's sizes are taken off the step it judged while that step is in
    memory, whether it sits mid-ring (every=3), last in the ring or kept back (every=1, 2), and the next step keeps
    every size it read."""
    records = _by_hand("read-step-update", skip_first_at={1}, every=every)
    assert [r.get("step_skipped") for r in records] == [None, False, True, False]
    assert _names(records) == [ALL, sorted(SECOND), ALL, ALL]
    assert all("update_not_read" not in r for r in records)


def test_by_hand_a_late_verdict_on_a_step_both_optimizers_skipped():
    records = _by_hand("read-step-update", skip_both_at={1}, every=1)
    assert ["update_rms" in r for r in records] == [True, False, True, True]


def test_by_hand_a_late_verdict_leaves_a_step_already_handed_to_the_writer_as_it_was():
    """A step handed to the writer by a `flush()` between `session.step()` and `scaler.update()` is never rewritten:
    its record keeps the sizes read (the limit the README states)."""
    records = _by_hand("read-step-update", skip_first_at={1}, flush_between=True)
    assert _names(records) == [ALL, ALL, ALL, ALL]


@pytest.mark.parametrize("order", ["read-update-step", "update-read-step", "read-step-update"])
def test_by_hand_a_reader_read_optimizer_the_scaler_skipped_has_no_size(order):
    """An optimizer read by an outside reader (`update_adapters`) is left out the same way, on each order, and nothing
    is said for it."""
    records = _by_hand(order, skip_first_at={1}, reader=_first_moment_reader)
    assert _names(records) == [ALL, sorted(SECOND), ALL, ALL]
    assert all("update_not_read" not in r for r in records)


def _one_optimizer(order, skip_at=1, steps=4, every=2):
    """One fused AdamW over the whole model, stepped by hand in `order` as in `_by_hand`."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=True)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=every, updates=True, weights=False, layers=(), scaler=scaler,
                          auto_step=False) as session:
        for at in range(steps):
            optimizer.zero_grad()
            scaler.scale(model(torch.randn(8, 4)).pow(2).mean()).backward()
            if at == skip_at:
                model[0].weight.grad[0, 0] = float("inf")
            scaler.step(optimizer)
            if order == "read-update-step":
                session.record_updates(optimizer)
                scaler.update()
                session.step()
            elif order == "update-read-step":
                scaler.update()
                session.record_updates(optimizer)
                session.step()
            else:
                session.record_updates(optimizer)
                session.step()
                scaler.update()
    return sink.records


@pytest.mark.parametrize("every", [1, 2])
@pytest.mark.parametrize("order", ["read-update-step", "update-read-step", "read-step-update"])
def test_by_hand_one_fused_optimizer_has_no_size_on_the_step_the_scaler_skipped(order, every):
    records = _one_optimizer(order, every=every)
    assert ["update_rms" in r for r in records] == [True, False, True, True]
    assert sorted(records[2]["update_rms"]) == ALL
    assert all("update_not_read" not in r for r in records)


class _KeptBufferReader:
    """An outside reader that gives the same 0-d tensor for a parameter at every call and writes it only when the
    optimizer's step count moved, so on a step the fused optimizer returned from at once (its count put back) it gives
    the tensor of the step before, unwritten, which the capture stages as stale. Read on the CPU, in a test only."""

    def __init__(self):
        self.kept = {}

    def __call__(self, optimizer):
        out = {}
        for group in optimizer.param_groups:
            for p in group["params"]:
                state = optimizer.state[p]
                count = float(state["step"])
                buffer, seen = self.kept.get(p, (None, None))
                if buffer is None:
                    buffer = torch.zeros(())
                if seen != count:
                    buffer.copy_(torch.linalg.vector_norm(state["exp_avg"]).detach() * 1e-2)
                self.kept[p] = (buffer, count)
                out[p] = buffer
        return out


@pytest.mark.parametrize("order", ["read-update-step", "update-read-step", "read-step-update"])
def test_by_hand_a_stale_reader_value_on_a_skipped_step_is_not_said(order):
    """A reader whose buffer the skipped step left unwritten: the parameter is left out with no reason under
    `update_not_read`, since nothing was applied there, on each order of the calls."""
    reader = _KeptBufferReader()
    records = _by_hand(order, skip_first_at={1}, reader=reader)
    assert _names(records) == [ALL, sorted(SECOND), ALL, ALL]
    assert all("update_not_read" not in r for r in records)
