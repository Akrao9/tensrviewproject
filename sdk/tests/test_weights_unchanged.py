"""What `weights_unchanged` asserts: a parameter with no elements is never unchanged (SDK-15), and
the rules `init` states for it (C14, contract 2).
"""

from __future__ import annotations

import math

import torch
from torch import nn

import tensorquill


# ==== Lane V1 (wave V) ============================================================================
# - SDK-15: a trainable parameter with no elements is "not known", never "unchanged".
# - C14 (contract 2): `init` states what `weights_unchanged` asserts (an equal finite float64 norm:
#   necessary, not sufficient), and a parameter whose norm is not finite is not listed.
# The C14 rules the capture already kept are guards that pass on `main` at 66b52d7 too (no list at
# the first check, an empty list only after a comparison, a changed or unread parameter not
# listed, rows swapped under one norm listed as the stated limit).


def _steps(records: list[dict]) -> list[dict]:
    return [r for r in records if "step" in r]


# --- SDK-15: a parameter with no elements ------------------------------------------------------------


class WithEmpty(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.empty = nn.Parameter(torch.zeros(0, 4))  # an empty local shard
        self.b = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x))


def test_an_empty_parameter_is_never_weights_unchanged():
    torch.manual_seed(0)
    model = WithEmpty()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=2, weights=1, grads=1)
    for _ in range(4):
        opt.zero_grad()
        model(torch.randn(2, 4)).pow(2).mean().backward()
        opt.step()
    session.close()
    checked = [r for r in _steps(sink.records) if "weights_unchanged" in r]
    assert len(checked) == 3  # the first check has nothing to compare with
    for record in checked:
        assert "empty" not in record["weights_unchanged"]
        assert record["weight_norms"]["empty"] == 0.0  # its norm is still its norm


# --- SDK-26: the auto_step docstring ------------------------------------------------------------------


def _arg(doc: str, name: str) -> str:
    # By each line's indent relative to the argument's own line, not by a fixed number of spaces:
    # Python 3.13 strips a docstring's common indentation when it compiles it.
    lines = doc.splitlines()

    def indent(line: str) -> int:
        return len(line) - len(line.lstrip())

    start = next(i for i, line in enumerate(lines) if line.strip().startswith(f"{name}:"))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() and indent(lines[i]) <= indent(lines[start])),
               len(lines))
    return " ".join(line.strip() for line in lines[start:end])


# --- C14: what weights_unchanged asserts (contract 2) ------------------------------------------------


def _checks(model: nn.Module, change, steps: int = 3, **options) -> list[dict]:
    """A weight check at each step (`session.step()`), `change(step)` applied to the weights before it."""
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, auto_step=False, weights=1, grads=1, **options)
    for step in range(steps):
        with torch.no_grad():
            change(step)
        model.zero_grad()
        model(torch.ones(1, model.in_features)).sum().backward()
        session.step()
    session.close()
    return _steps(sink.records)


def test_swapped_rows_share_a_norm_and_are_listed_the_limit_the_docstring_states():
    # An equal float64 norm is necessary, not sufficient: no second witness is read (it would be a
    # second pass over every weight), so this changed weight is listed, and `init` says it can be.
    model = nn.Linear(2, 2, bias=False)
    rows = [torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([[0.0, 1.0], [1.0, 0.0]])]
    records = _checks(model, lambda step: model.weight.copy_(rows[step % 2]), steps=2)
    assert records[1]["weights_unchanged"] == ["weight"]
    doc = " ".join(_arg(tensorquill.init.__doc__, "weights").split())
    assert "necessary for an unchanged weight, not sufficient" in doc
    assert "two different weights can share a norm" in doc


def test_the_first_check_writes_no_list_and_a_changed_weight_is_not_listed():
    model = nn.Linear(2, 1)
    records = _checks(model, lambda step: model.bias.add_(1.0))
    assert "weights_unchanged" not in records[0]  # nothing compared: no key, never an empty list
    assert records[1]["weights_unchanged"] == ["weight"]
    assert records[2]["weights_unchanged"] == ["weight"]


def test_a_check_that_shows_nothing_unchanged_writes_an_empty_list():
    model = nn.Linear(2, 1)
    records = _checks(model, lambda step: (model.weight.add_(1.0), model.bias.add_(1.0)))
    assert [r.get("weights_unchanged") for r in records] == [None, [], []]


def test_an_infinite_norm_at_both_checks_is_not_listed():
    model = nn.Linear(2, 1)
    model.weight.data.copy_(torch.tensor([[math.inf, 1.0]]))
    records = _checks(model, lambda step: model.weight[0, 1].add_(1.0))  # changed; the norm stays inf
    assert records[1]["weights_unchanged"] == ["bias"]
    assert records[2]["weights_unchanged"] == ["bias"]


class WithUnread(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 1)
        self.extra = nn.Parameter(torch.ones(4, device="meta"))  # never read
        self.in_features = 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def test_a_parameter_that_is_not_read_is_never_listed():
    model = WithUnread()
    records = _checks(model, lambda step: None)
    assert [r.get("weights_unchanged") for r in records] == [None, ["lin.weight", "lin.bias"], ["lin.weight", "lin.bias"]]
