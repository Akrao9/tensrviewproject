"""The overhead harness's arms for the update readers (lane update-readers, item 13, Dec 14, 2026): an arm's
`optimizer` and the reader named in its `init`, the `update_readers` set, and what an arm reports of its records.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _harness():
    sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("overhead_harness", EXAMPLES / "overhead_harness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oh = _harness()


def test_the_update_readers_set_pairs_each_reader_with_the_same_capture_without_it():
    arms = {arm["name"]: arm for arm in oh.resolve_arms("update_readers", [], None, default_limit=0.01)}
    assert [arms[n]["baseline"] for n in ("default", "adamw-updates", "sgd-reader", "lion-adapter", "lion-method")] == [
        "off", "default", "sgd-default", "lion-default", "lion-method-default"]
    assert [arms[n].get("optimizer", "adamw") for n in ("sgd-reader", "lion-adapter", "lion-method")] == [
        "sgd", "lion", "lion-method"]
    assert arms["sgd-reader"]["init"] == {"updates": True, "update_adapters": "sgd"}
    assert "optimizer" not in arms["default"] and arms["default"]["limit"] == 0.01


@pytest.mark.parametrize(("spec", "words"), [
    ({"name": "x", "optimizer": "adam"}, "optimizer must be one of"),
    ({"name": "x", "init": {"update_adapters": "adam"}}, "update_adapters names a reader"),
])
def test_an_unknown_optimizer_or_reader_is_refused_before_any_process_starts(spec, words):
    with pytest.raises(oh.ArmError, match=words):
        oh.normalize_arm(spec, default_limit=None)


@pytest.mark.parametrize("name", oh.OPTIMIZERS)
def test_each_optimizer_is_built_and_steps(name):
    model = torch.nn.Linear(4, 1)
    opt = oh.make_optimizer(name, list(model.parameters()), torch.device("cpu"))
    model(torch.randn(2, 4)).sum().backward()
    before = model.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, model.weight)


@pytest.mark.parametrize("name", oh.UPDATE_ADAPTERS)
def test_each_named_reader_reads_its_optimizer(name):
    import tensorquill

    model = torch.nn.Linear(4, 1)
    opt = oh.make_optimizer(name, list(model.parameters()), torch.device("cpu"))
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(),
                          update_adapters=oh.update_adapters_for(name, opt)):
        for _ in range(2):
            opt.zero_grad()
            model(torch.randn(2, 4)).sum().backward()
            opt.step()
    assert oh.capture_counts(sink.records) == {"records": 2, "skipped": 0, "with_update_rms": 2, "update_not_read": {}}


def test_capture_counts_reads_skipped_steps_sizes_and_reasons():
    records = [{"step": 0, "update_rms": {"w": 1.0}}, {"step": 1, "step_skipped": True},
               {"step": 2, "update_not_read": {"SGD": "why"}}]
    assert oh.capture_counts(records) == {"records": 3, "skipped": 1, "with_update_rms": 1,
                                          "update_not_read": {"SGD": "why"}}


def test_peak_memory_says_what_it_read():
    got = oh.peak_memory(torch, torch.device("cpu"))
    assert got["what"] in ("process peak resident set (ru_maxrss)", "not read on this OS")
    assert got["bytes"] is None or got["bytes"] > 0
