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
