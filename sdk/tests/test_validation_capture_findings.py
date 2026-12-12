"""Findings of the Dec 12, 2026 validation runs (`examples/seeded_kinds.py --case validation`) that are capture defects,
held as strict expected failures until they are fixed: a test here that starts to pass fails the suite, and its mark
is then removed.

- A float32 gradient whose norm is finite but whose sum of squares overflows float32 (4096 values of 1e18: norm
  6.4e19, squares 4.1e39) is recorded as `inf` by the per-parameter norm (`_foreach_norm` in float32), and
  `non_finite` names it, though no value is infinite. BUG-04 fixed the same overflow in the total (`_add_square`),
  not in each parameter's own norm.
- A module named in `layers=` that is never called is named nowhere: no row, no `layers_not_read`, no
  `modules_not_judged`, because the note is made only by a hook that ran and could not read.
- A loader whose `batch_sampler` is a plain list records no `batch_hash`, and `data_stalled` still reads `checked` with
  no `not_checked` entry, though its `same_batch` half could not look: the same batch drawn on every step is passed as
  healthy.
"""

from __future__ import annotations

import math

import pytest
import torch

import tensorquill

OVERFLOW = "a finite gradient norm whose squares overflow float32 is recorded as inf (validation finding, Dec 12, 2026)"
NEVER_CALLED = "a captured module never called is named nowhere (validation finding, Dec 12, 2026)"
UNHASHED = "a list batch_sampler records no hash and data_stalled reads checked (validation finding, Dec 12, 2026)"


def capture(tmp_path, model, steps, **options):
    path = tmp_path / "run.jsonl"
    session = tensorquill.init(model, run_id="finding", sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None, **options)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for _ in range(steps):
            optimizer.zero_grad()
            model(torch.randn(2, 64)).sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    return records, tensorquill.build_evidence(records)


@pytest.mark.xfail(strict=True, reason=OVERFLOW)
def test_a_gradient_norm_beyond_float32_squares_is_recorded_finite(tmp_path):
    model = torch.nn.Linear(64, 64)
    model.weight.register_hook(lambda grad: torch.full_like(grad, 1e18))
    records, evidence = capture(tmp_path, model, 2, capture="full")
    norm = float(records[-1]["grad_norms"]["weight"])
    assert math.isfinite(norm) and abs(norm / (1e18 * 64) - 1) < 1e-3
    assert not [i for i in evidence["incidents"] if i["kind"] == "non_finite"]


class TwoBranches(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.used = torch.nn.Linear(64, 64)
        self.unused = torch.nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.used(x)


@pytest.mark.xfail(strict=True, reason=NEVER_CALLED)
def test_a_captured_module_never_called_is_named_as_not_judged(tmp_path):
    records, evidence = capture(tmp_path, TwoBranches(), 3, capture="full", layers=["used", "unused"])
    entry = next((n for n in evidence.get("not_checked", []) if n.get("check") == "layers"), {})
    assert "unused" in entry.get("modules", [])
    assert "unused" in evidence["kind_checks"]["dead_activations"].get("modules_not_judged", [])


@pytest.mark.xfail(strict=True, reason=UNHASHED)
def test_a_loader_whose_batches_cannot_be_hashed_does_not_read_as_checked(tmp_path):
    model = torch.nn.Linear(64, 1)
    rows = torch.utils.data.TensorDataset(torch.randn(8, 64))
    loader = torch.utils.data.DataLoader(rows, batch_sampler=[[0, 1]] * 8)
    path = tmp_path / "run.jsonl"
    session = tensorquill.init(model, run_id="unhashed", sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for (batch,) in session.watch_loader(loader):
            optimizer.zero_grad()
            model(batch).sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    assert [r["data"].get("batches") for r in records] == [1] * 8
    evidence = tensorquill.build_evidence(records)
    found = [i for i in evidence["incidents"] if i["kind"] == "data_stalled"]
    disclosed = [n for n in evidence.get("not_checked", []) if "data_stalled" in (n.get("kinds") or [])]
    assert found or disclosed or evidence["kind_checks"]["data_stalled"]["value"] != "checked"
