"""`examples/custom_optimizer_check.py` (checklist item 8): a custom optimizer, Lion, read through its own method and
through an external adapter, beside a class with no reader. Each claim of the example is held here on the CPU; the
CUDA case runs where CUDA is present.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

import tensorquill as tq
from tensorquill import capture_updates as cu

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "custom_optimizer_check.py"


def _example():
    spec = importlib.util.spec_from_file_location("custom_optimizer_check", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ex = _example()


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def checked(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA optimizer check requires a GPU")
    return ex.check(request.param)


def test_every_check_of_the_example_passes(checked):
    assert checked["failures"] == []


@pytest.mark.parametrize("way", ["method", "adapter"])
def test_a_healthy_run_has_no_spike_and_the_seeded_one_is_found_on_the_spiked_group(checked, way):
    assert (checked[way]["healthy_check"], checked[way]["healthy_spikes"]) == ("checked", 0)
    (step, name), = checked[way]["seeded"]
    assert step == 2 * tq.evidence.UPDATE_WINDOW + 4 and name.startswith("2.")


def test_the_class_with_no_reader_is_said_and_the_adapter_is_refused_on_the_manual_path(checked):
    assert checked["no reader"] == {"Lion": (
        "Lion is not Adam or AdamW: the update size is worked out from the two moments Adam keeps "
        "(exp_avg and exp_avg_sq), which this optimizer does not have")}
    assert checked["adapter, manual"]["Lion"] == cu.REASONS["manual_pre_step"]


@pytest.mark.parametrize("way", ["method", "adapter"])
def test_each_way_records_the_parameters_actual_change_and_leaves_training_alone(way):
    on, off = ex.run(way, "cpu", 6), ex.run(way, "cpu", 6, capture=False)
    assert all(torch.equal(on["final"][n], off["final"][n]) for n in on["final"])
    for record, sizes in zip(on["records"], on["applied"]):
        assert record["update_rms"] == pytest.approx(sizes, rel=1e-5)


def test_the_method_and_the_adapter_give_the_same_sizes():
    method, adapter = ex.run("method", "cpu", 6), ex.run("adapter", "cpu", 6)
    for one, other in zip(method["records"], adapter["records"]):
        assert one["update_rms"] == pytest.approx(other["update_rms"], rel=1e-6)


def test_the_automatic_and_the_manual_path_record_the_same_sizes():
    auto, manual = ex.run("method", "cpu", 6), ex.run("method", "cpu", 6, manual=True)
    assert [r["update_rms"] for r in auto["records"]] == [r["update_rms"] for r in manual["records"]]


def test_the_buffer_written_during_the_step_is_what_is_recorded():
    model = ex.model_for("cpu")
    opt = ex.LionWithReader(ex.groups(model))
    sink = tq.MemorySink()
    held = []
    with tq.init(model, sink=sink, every=1, updates=True, weights=False, layers=()):
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(16, 8)).pow(2).mean().backward()
            opt.step()
            held.append({name: float(opt.state[p]["update_rms"]) for name, p in model.named_parameters()})
    assert [r["update_rms"] for r in sink.records] == held
    assert all(size == pytest.approx(ex.LR * math.sqrt(1.0), rel=1e-6) for row in held for size in row.values())
