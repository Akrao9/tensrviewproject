"""The LoRA case of `examples/quantized_adamw_lora_check.py` (checklist item 12): bitsandbytes' paged and 8-bit AdamW.

The bitsandbytes variants need CUDA and bitsandbytes and have not been run: each is its own test, made by the
transformers `Trainer` from its `optim` name, and skips without either. With `torch.optim.AdamW` standing in, the
same case runs on the CPU: the LoRA model, the frozen base weights, the restart from a checkpoint and the parity of
capture on and off, so that only the optimizer swap is left unrun. `transformers` and `peft` are taken with
`pytest.importorskip` inside the tests, so the file collects everywhere.

An optimizer that is not `torch.optim.Adam` or `torch.optim.AdamW` keeps `update_rms` unavailable: the record says
`update_not_read` instead. A stand-in shaped like bitsandbytes' `AdamW` (its own class of that name, its own step,
moments kept as `state1` and `state2`) holds that on the CPU.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

import tensorquill

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quantized_adamw_lora_check.py"


def _example():
    spec = importlib.util.spec_from_file_location("quantized_adamw_lora_check", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_lora_case_holds_with_torch_adamw_standing_in_for_bitsandbytes(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    result = _example().check("adamw_torch", "cpu", tmp_path)
    assert result["failures"] == []
    assert result["optimizer"] == "torch.optim.adamw.AdamW"
    assert result["steps"] == list(range(6)) and result["update_not_read"] == {}
    sizes = [kind["numel"] for kind in result["state"][0].values()]
    assert max(sizes) >= 100_000 and sum(size >= 4096 for size in sizes) > 1


def test_the_bitsandbytes_variants_are_the_names_transformers_gives_them():
    pytest.importorskip("transformers")
    from transformers.training_args import OptimizerNames

    example = _example()
    assert [OptimizerNames(name).value for name in example.BITSANDBYTES] == list(example.BITSANDBYTES)
    assert [example.eight_bit(v) for v in example.BITSANDBYTES] == [True, True, False, True]
    assert [example.paged(v) for v in example.BITSANDBYTES] == [False, False, True, True]


@pytest.mark.parametrize("variant", ["adamw_bnb_8bit", "adamw_8bit", "paged_adamw_32bit", "paged_adamw_8bit"])
def test_each_bitsandbytes_variant_trains_restarts_and_is_captured_alike(variant, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("bitsandbytes' optimizers are checked on CUDA only")
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    result = _example().check(variant, "cuda", tmp_path)
    assert result["failures"] == []
    assert result["optimizer"].startswith("bitsandbytes.optim.")
    assert list(result["update_not_read"]) == [result["optimizer"].rsplit(".", 1)[1]]


class AdamW(torch.optim.Optimizer):
    """A stand-in shaped like bitsandbytes' 32-bit `AdamW`: a class of that name outside torch, with its own step and
    its moments under `state1` and `state2`."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["state1"] = torch.zeros_like(p)
                    state["state2"] = torch.zeros_like(p)
                state["step"] += 1
                state["state1"].lerp_(p.grad, 1 - beta1)
                state["state2"].lerp_(p.grad.square(), 1 - beta2)
                first = state["state1"] / (1 - beta1 ** state["step"])
                second = state["state2"] / (1 - beta2 ** state["step"])
                p.sub_(group["lr"] * first / (second.sqrt() + group["eps"]))


AdamW.__module__ = "bitsandbytes.optim.adamw"


def _stand_in_records():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 1))
    optimizer = AdamW(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, run_id="bnb-stand-in", every=1, updates=True,
                          heartbeat_seconds=None, stack_seconds=None):
        for _ in range(3):
            model(torch.randn(4, 8)).square().mean().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return sink.records


def test_an_adamw_from_outside_torch_keeps_update_size_unavailable():
    records = _stand_in_records()
    assert [r["step"] for r in records] == [0, 1, 2]
    assert not any("update_rms" in r for r in records)
    assert list(records[0]["update_not_read"]) == ["AdamW"]


@pytest.mark.xfail(strict=True, reason="update_not_read names an optimizer by its bare class name, so bitsandbytes' "
                                       "AdamW reads 'AdamW is not Adam or AdamW', and says it keeps no two moments")
def test_the_reason_for_an_adamw_from_outside_torch_does_not_contradict_its_name():
    reason = _stand_in_records()[0]["update_not_read"]["AdamW"]
    assert "AdamW is not Adam or AdamW" not in reason
