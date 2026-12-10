"""`init(token_entropy=True)`: a router's token entropy, made inside its existing hook (`capture._token_entropy`).

The CPU checks of the token entropy, each a test here:

- the recorded mean equals a float64 reference within 1e-6, eager and compiled (`aot_eager`, Inductor on the CPU);
- with it on, no graph break, no more graphs and no more recompiles than with it off, a short batch included,
  and no hook added;
- the next step is bitwise the same with it on as off;
- reentrant and non-reentrant checkpointing still run backward, and the recomputed forward is not counted;
- evaluation forwards are not counted;
- off by default, no key and no buffer;
- the CPU overhead is measured and written in the README, not scored here; the 0.5% verdict needs a GPU.

And the refusals, each in the capture's own words: the routers of the shared cases' `capture` field
(`fixtures/token_entropy/cases.json`), a router whose output holds expert ids, a router whose loads are not
counted, and `routers="auto"`'s `INDICES` form; the pinned path and a one-step ring write what the blocking path
writes; a probe leaves each step's entropy as it was; nothing raises under `-W error`.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill import evidence as ev

E, DIM = 8, 16
CASES = json.loads((Path(__file__).parent / "fixtures" / "token_entropy" / "cases.json").read_text(encoding="utf-8"))


class Moe(nn.Module):
    """A gate, an `nn.Linear` whose output is its logits, choosing two of eight experts a token."""

    def __init__(self, checkpointed: str | None = None) -> None:
        super().__init__()
        self.pre = nn.Linear(DIM, DIM)
        self.inp = nn.Linear(DIM, DIM)
        self.gate = nn.Linear(DIM, E)
        self.experts = nn.ModuleList(nn.Linear(DIM, DIM) for _ in range(E))
        self.out = nn.Linear(DIM, 1)
        self.checkpointed = checkpointed

    def block(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.inp(x))
        weights, chosen = self.gate(x).softmax(-1).topk(2, dim=-1)
        stacked = torch.stack([expert(h) for expert in self.experts], 1)
        return (stacked.gather(1, chosen[:, :, None].expand(-1, -1, DIM)) * weights[..., None]).sum(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)  # the checkpointed block's input then needs a gradient, as a hidden state does
        if self.checkpointed is not None:
            from torch.utils.checkpoint import checkpoint

            h = checkpoint(self.block, x, use_reentrant=self.checkpointed == "reentrant")
        else:
            h = self.block(x)
        return self.out(h)


def _reference(model: Moe, x: torch.Tensor) -> float:
    """The mean token entropy of the gate's logits on `x`, in float64, without calling the hooked module."""
    with torch.no_grad():
        h = F.linear(x, model.pre.weight, model.pre.bias)
        lp = torch.log_softmax(F.linear(h, model.gate.weight, model.gate.bias).double(), -1)
        return float(-(lp.exp() * lp).sum(-1).mean())


def _train(tmp_path: Path, *, steps: int = 6, backend: str | None = None, batches=None, seed: int = 0,
           model: nn.Module | None = None, name: str = "entropy", between=None, **options):
    """Train `model` (a `Moe`) for `steps`; returns the records, the reference of each step, the losses and the
    model. `between(model, step)` runs after each step."""
    torch.manual_seed(seed)
    model = model or Moe()
    path = tmp_path / f"{name}.jsonl"
    options.setdefault("routers", {"gate": tensorquill.Router(E, 2)})
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(path), every=options.pop("every", 3),
                               heartbeat_seconds=None, stack_seconds=None, **options)
    run = model if backend is None else torch.compile(model, backend=backend)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    references, losses = [], []
    data = torch.Generator().manual_seed(seed + 1)
    try:
        for step in range(steps):
            x = torch.randn((batches or [32] * steps)[step], DIM, generator=data)
            references.append(_reference(model, x) if isinstance(model, Moe) else None)
            loss = run(x).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().clone())
            if between is not None:
                between(model, step)
    finally:
        session.close()
    return tensorquill.load_records(path), references, losses, model


def _means(records, router="gate"):
    return [r.get("token_entropy", {}).get(router, {}).get("mean") for r in records]


# --- the mean against a float64 reference ----------------------------------------------------------------


@pytest.mark.parametrize("backend", [None, "aot_eager"])
def test_the_mean_equals_a_float64_reference_eager_and_compiled(tmp_path, backend):
    records, references, _, _ = _train(tmp_path, backend=backend, batches=[32, 32, 20, 32, 7, 32], token_entropy=True)
    assert [r["token_entropy"]["gate"]["tokens"] for r in records] == [32, 32, 20, 32, 7, 32]
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references)), (_means(records), references)
    assert all("token_entropy_refused" not in r for r in records)


def test_the_mean_equals_a_float64_reference_under_inductor(tmp_path, monkeypatch):
    # A cache of its own, and the precompiled header off, as `test_router_counting.py`'s Inductor test does.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    import torch._inductor.config as inductor_config

    precompile = getattr(inductor_config, "cpp_cache_precompile_headers", None)
    if precompile is not None:
        inductor_config.cpp_cache_precompile_headers = False
    try:
        torch._dynamo.reset()
        records, references, _, _ = _train(tmp_path, backend="inductor", token_entropy=True)
    finally:
        if precompile is not None:
            inductor_config.cpp_cache_precompile_headers = precompile
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references))


def test_a_masked_expert_adds_nothing_and_a_nan_logit_makes_the_mean_nan():
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    logits = torch.tensor([[0.0, 0.0, -math.inf, -math.inf], [1.0, 2.0, 3.0, 4.0]])
    capture._token_entropy(logits, buffer)
    lp = torch.log_softmax(torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64), -1)
    expected = math.log(2) + float(-(lp.exp() * lp).sum())
    expected_z = math.log(2) ** 2 + float(torch.logsumexp(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64), -1) ** 2)
    assert math.isclose(float(buffer[0]), expected, rel_tol=1e-6) and buffer[1:3].tolist() == [2.0, 0.0]
    assert math.isclose(float(buffer[3]), expected_z, rel_tol=1e-6)
    assert math.isclose(float(buffer[4]), 4.0, rel_tol=1e-6)  # -inf masked experts excluded from max(|logit|)
    assert float(buffer[5]) == 1.0
    capture._token_entropy(torch.tensor([[math.nan, 0.0, 0.0, 0.0]]), buffer)
    assert math.isnan(float(buffer[0])) and float(buffer[1]) == 3.0 and math.isnan(float(buffer[4]))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("experts", [8, 32, 64, 128])
def test_a_softmax_rounded_to_the_outputs_dtype_reads_as_probabilities_and_logits_do_not(dtype, experts):
    """A softmax rounded to bfloat16 sums to 1 only within half its epsilon (0.0039): with a tolerance of 1e-3
    whatever the dtype, about 40% of the rows at 8 experts read as logits and the router was never refused. The
    tolerance follows the dtype (`_probabilities_tolerance`): every row of such a softmax reads as probabilities, and
    no row of logits centred on 0 does, at any spread."""
    torch.manual_seed(0)
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    capture._token_entropy((torch.randn(4096, experts) * 3).softmax(-1).to(dtype), buffer)
    assert buffer[1:3].tolist() == [4096.0, 4096.0]
    for scale in (1e-3, 0.1, 1.0, 5.0):
        logits = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
        capture._token_entropy((torch.randn(4096, experts) * scale).to(dtype), logits)
        assert logits[2].item() == 0.0, scale
    assert capture._probabilities_tolerance(torch.bfloat16) == 2**-7
    assert capture._probabilities_tolerance(torch.float16) == capture._probabilities_tolerance(torch.float32) == 1e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_a_router_whose_output_is_a_softmax_in_its_models_dtype_is_refused(tmp_path, dtype):
    class Softmaxed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(DIM, 64)

        def forward(self, x):
            return self.proj(x).softmax(-1).to(dtype)

    records = _refused_run(tmp_path, Softmaxed(), tensorquill.Router(64, 2), name=f"softmax-{dtype}")
    assert records[0]["token_entropy_refused"]["router"].startswith("its output reads as probabilities, not logits")
    check = tensorquill.build_evidence(records)["kind_checks"]["routing_entropy_collapse"]
    assert check["value"] == "unavailable"


def test_a_router_is_refused_as_probabilities_only_on_a_step_of_at_least_32_tokens(tmp_path):
    """One short step whose few rows read as probabilities by chance (at 2 experts, or logits near 1/n_experts) must
    not end a router for the session: steps of fewer than 32 tokens never refuse it, and are read as they are."""
    class Softmaxed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(DIM, 8)

        def forward(self, x):
            return self.proj(x).softmax(-1)

    records, _, _, _ = _train(tmp_path, model=Routed(Softmaxed()), routers={"router": tensorquill.Router(8, 2)},
                              token_entropy=True, batches=[31] * 6, name="short")
    assert all("token_entropy_refused" not in r for r in records)
    assert all(r["token_entropy"]["router"]["tokens"] == 31 for r in records)
    records, _, _, _ = _train(tmp_path, model=Routed(Softmaxed()), routers={"router": tensorquill.Router(8, 2)},
                              token_entropy=True, batches=[31, 32, 31, 31, 31, 31], name="long")
    assert "token_entropy_refused" in records[0] and records[0]["token_entropy"]["router"]["tokens"] == 31
    assert all("token_entropy" not in r for r in records[1:])


def test_a_router_refused_as_probabilities_at_step_20_reads_unavailable_not_checked_on_the_twenty_before(tmp_path):
    """Steps of 31 tokens are read as they are; the step of 32 refuses the router; its earlier entries of the attempt
    are then not judged either, so the kind reads unavailable, with the refusal, and `checked` counts nothing."""
    class Softmaxed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(DIM, 8)

        def forward(self, x):
            return self.proj(x).softmax(-1)

    records, _, _, _ = _train(tmp_path, model=Routed(Softmaxed()), routers={"router": tensorquill.Router(8, 2)},
                              token_entropy=True, batches=[31] * 20 + [32] + [31] * 5, steps=26, every=5, name="late")
    assert sum("token_entropy" in r for r in records) == 20
    assert records[20]["token_entropy_refused"]["router"].startswith(ev.ENTROPY_PROBABILITIES_WORDS)
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"]["routing_entropy_collapse"]
    assert (check["value"], check["records"]) == ("unavailable", 0)
    assert [n["routers_read"] for n in evidence["not_checked"] if n["check"] == "token_entropy"] == [0]


@pytest.mark.parametrize("dtype, within", [(torch.float16, 2e-6), (torch.float32, 1e-6)])
@pytest.mark.parametrize("tokens", [1, 4096])
def test_the_mean_is_within_its_stated_precision_of_a_float64_reference(dtype, within, tokens):
    """2e-6 for float16 logits (1.15e-6 and 1.6e-6 were seen at 256 experts and one token), 1e-6 for float32, against
    the entropy of the same values in float64."""
    torch.manual_seed(1)
    worst = 0.0
    for _ in range(20):
        logits = (torch.randn(tokens, 256) * 4).to(dtype)
        buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
        capture._token_entropy(logits, buffer)
        lp = torch.log_softmax(logits.double(), -1)
        reference = float(-(lp.exp() * lp).sum(-1).mean())
        worst = max(worst, abs(float(buffer[0]) / float(buffer[1]) - reference))
    assert worst <= within, worst


def test_rows_that_read_as_probabilities_are_counted_and_logits_are_not():
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    probabilities = torch.tensor([[0.5, 0.25, 0.25, 0.0], [0.1, 0.2, 0.3, 0.4005]])  # the second sums to 1.0005
    capture._token_entropy(probabilities, buffer)
    assert buffer[1:3].tolist() == [2.0, 2.0]
    # A row with a negative entry, one summing to 1.002, and logits summing to 1 with a negative entry are not.
    others = torch.tensor([[0.6, 0.6, -0.2, 0.0], [0.1, 0.2, 0.3, 0.402], [2.0, -1.0, 0.5, -0.5]])
    capture._token_entropy(others, buffer)
    assert buffer[1:3].tolist() == [5.0, 2.0]


# --- the compiled graph ---------------------------------------------------------------------------------


def _compiled_counts(tmp_path, backend: str, on: bool) -> tuple[dict, dict, int, list]:
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    hooks = {}

    def count_hooks(model, step):
        hooks.setdefault("gate", len(model.gate._forward_hooks))

    records, _, _, _ = _train(tmp_path, backend=backend, batches=[32, 32, 32, 20, 32, 20, 32], steps=7,
                              token_entropy=on, between=count_hooks, name=f"e2-{backend}-{on}")
    return (dict(counters["graph_break"]), {key: counters["stats"][key] for key in ("unique_graphs", "calls_captured")},
            counters["frames"]["ok"], [len(hooks), hooks["gate"], [r.get("token_entropy") is not None for r in records]])


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_no_graph_break_no_more_graphs_or_recompiles_and_no_hook_added_with_it_on(tmp_path, backend):
    breaks_off, stats_off, frames_off, (_, hooks_off, written_off) = _compiled_counts(tmp_path, backend, False)
    breaks_on, stats_on, frames_on, (_, hooks_on, written_on) = _compiled_counts(tmp_path, backend, True)
    assert breaks_on == breaks_off == {}
    assert frames_on == frames_off >= 1  # the model was traced, as often each way
    assert stats_on["unique_graphs"] == stats_off["unique_graphs"], (stats_on, stats_off)
    assert hooks_on == hooks_off == 1  # the router's one hook, with it on or off
    assert written_on == [True] * 7 and written_off == [False] * 7


def test_the_hook_is_traced_without_a_recompile_across_steps_of_one_shape(tmp_path):
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    with torch._dynamo.config.patch(error_on_recompile=True):
        records, references, _, _ = _train(tmp_path, backend="aot_eager", steps=7, token_entropy=True)
    assert dict(counters["graph_break"]) == {} and len(records) == 7
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references))


# --- the next step, evaluation forwards, off by default -------------------------------------------------


@pytest.mark.parametrize("backend", [None, "aot_eager"])
def test_the_next_step_is_bitwise_the_same_with_it_on_as_off(tmp_path, backend):
    _, _, losses_off, model_off = _train(tmp_path, backend=backend, token_entropy=False, name="off")
    _, _, losses_on, model_on = _train(tmp_path, backend=backend, token_entropy=True, name="on")
    assert all(torch.equal(a, b) for a, b in zip(losses_on, losses_off))
    assert all(torch.equal(a, b) for a, b in zip(model_on.state_dict().values(), model_off.state_dict().values()))


def test_evaluation_forwards_are_not_counted(tmp_path):
    def evaluate(model, step):
        model.eval()
        with torch.no_grad():
            model(torch.randn(50, DIM))  # neither its tokens nor its entropy reach the step
        model.train()

    records, references, _, _ = _train(tmp_path, token_entropy=True, between=evaluate)
    assert [r["token_entropy"]["gate"]["tokens"] for r in records] == [32] * 6
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references))


def test_off_by_default_no_key_is_written_and_no_buffer_made(tmp_path):
    records, _, _, _ = _train(tmp_path)
    assert all("token_entropy" not in r and "token_entropy_refused" not in r for r in records)
    session = tensorquill.init(Moe(), sink=tensorquill.MemorySink(), routers={"gate": E}, heartbeat_seconds=None)
    try:
        assert session._entropy == {} and session._entropy_list == [] and session._ring_entropy_list == []
    finally:
        session.close()


def test_an_option_that_is_not_a_bool_is_refused_at_init():
    with pytest.raises(ValueError, match="token_entropy must be True or False, not str"):
        tensorquill.init(Moe(), sink=tensorquill.MemorySink(), routers={"gate": E}, token_entropy="yes")


# --- checkpointing --------------------------------------------------------------------------------------


@pytest.mark.parametrize("how,backend", [("reentrant", None), ("non-reentrant", None), ("non-reentrant", "aot_eager")])
def test_checkpointing_still_runs_backward_and_the_recomputed_forward_is_not_counted(tmp_path, how, backend):
    records, references, losses, _ = _train(tmp_path, backend=backend, model=Moe(checkpointed=how), token_entropy=True,
                                            name=f"ckpt-{how}-{backend}")
    assert [r["token_entropy"]["gate"]["tokens"] for r in records] == [32] * 6
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references))
    assert all(torch.isfinite(loss) for loss in losses)


# --- the paths a block takes to the file ----------------------------------------------------------------


@pytest.mark.parametrize("every", [1, 3])
def test_the_pinned_path_and_a_one_step_ring_write_what_the_blocking_path_writes(tmp_path, monkeypatch, every):
    from test_pinned_flush import FakeCopies  # the CPU stand-in for the CUDA copier

    blocking, references, _, _ = _train(tmp_path, steps=7, every=every, token_entropy=True, name=f"blocking-{every}")
    copies = FakeCopies("late")
    monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    pinned, _, _, _ = _train(tmp_path, steps=7, every=every, token_entropy=True, pinned_flush=True, name=f"pinned-{every}")
    assert copies.copies > 0
    assert [r["token_entropy"] for r in pinned] == [r["token_entropy"] for r in blocking]
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(blocking), references))


def test_a_probe_leaves_each_steps_entropy_as_it_was(tmp_path):
    records, references, _, _ = _train(tmp_path, steps=7, token_entropy=True, probe=torch.randn(5, DIM), probe_every=2)
    assert any("probe" in r for r in records)
    assert [r["token_entropy"]["gate"]["tokens"] for r in records] == [32] * 7
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references))


def test_a_forward_inside_the_probe_is_cleared_from_the_step_after_it(tmp_path, monkeypatch):
    """The probe's own forward runs in eval mode without gradients, which the hook leaves out; a forward that were
    counted there (a stand-in for the probe that trains the model's modes and gradients) is cleared with the counts
    once the probe has run, so the next step holds its own tokens only."""
    def probe_that_counts(model, probe_fn, state, devices):
        with torch.enable_grad():
            model(torch.randn(50, DIM))
        return {}

    monkeypatch.setattr(capture, "run_probe", probe_that_counts)
    records, references, _, _ = _train(tmp_path, steps=7, token_entropy=True, probe=torch.randn(5, DIM), probe_every=2)
    assert [r["token_entropy"]["gate"]["tokens"] for r in records] == [32] * 7
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references))


def test_a_probe_held_until_the_second_optimizer_stepped_puts_the_next_steps_entropy_back(tmp_path, monkeypatch):
    """With two optimizers the step's probe waits until both stepped and runs at the next step, when that step's
    forward has already filled the buffers: they are put back after it, the entropy's with the counts'."""
    def probe_that_counts(model, probe_fn, state, devices):
        with torch.enable_grad():
            model(torch.randn(50, DIM))
        return {}

    monkeypatch.setattr(capture, "run_probe", probe_that_counts)
    torch.manual_seed(0)
    model = Moe()
    path = tmp_path / "two.jsonl"
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(path), every=3, routers={"gate": tensorquill.Router(E, 2)},
                               token_entropy=True, heartbeat_seconds=None, stack_seconds=None,
                               probe=torch.randn(5, DIM), probe_every=1)
    body = [p for name, p in model.named_parameters() if not name.startswith("out.")]
    first, second = torch.optim.SGD(body, lr=0.05), torch.optim.SGD(model.out.parameters(), lr=0.05)
    references = []
    try:
        for _ in range(7):
            x = torch.randn(32, DIM)
            references.append(_reference(model, x))
            first.zero_grad()
            second.zero_grad()
            model(x).pow(2).mean().backward()
            first.step()
            second.step()
    finally:
        session.close()
    records = tensorquill.load_records(path)
    assert [r["token_entropy"]["gate"]["tokens"] for r in records] == [32] * 7
    assert all(abs(got - want) <= 1e-6 for got, want in zip(_means(records), references))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU on this machine")
def test_on_apple_mps_the_buffer_is_float32_and_the_mean_still_matches(tmp_path):
    model = Moe().to("mps")
    torch.manual_seed(0)
    path = tmp_path / "mps.jsonl"
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(path), every=2, routers={"gate": tensorquill.Router(E, 2)},
                               token_entropy=True, heartbeat_seconds=None, stack_seconds=None)
    references = []
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    try:
        assert session._entropy["gate"].dtype == torch.float32
        for _ in range(4):
            x = torch.randn(32, DIM, device="mps")
            references.append(_reference(model.cpu(), x.cpu()))
            model.to("mps")
            optimizer.zero_grad()
            model(x).pow(2).mean().backward()
            optimizer.step()
    finally:
        session.close()
    records = tensorquill.load_records(path)
    assert all(abs(got - want) <= 1e-5 for got, want in zip(_means(records), references))


# --- the refusals ---------------------------------------------------------------------------------------


class Shaped(nn.Module):
    """A router module whose output is one of the forms the shared cases name, from its own logits."""

    def __init__(self, n: int, top_k: int, output: str) -> None:
        super().__init__()
        self.proj = nn.Linear(DIM, n)
        self.top_k, self.output = top_k, output

    def forward(self, x):
        logits = self.proj(x)
        probs = logits.softmax(-1)
        weights, ids = probs.topk(self.top_k, dim=-1)
        if self.output == "logits":
            return logits
        if self.output == "logits_weights_ids":
            return logits, weights, ids
        if self.output == "ids":
            return ids
        if self.output == "logits_ids":
            return logits, ids
        if self.output == "ids_weights":
            return ids, weights
        if self.output == "scores_weights_ids":
            scores = logits.sigmoid()
            chosen, ids = scores.topk(self.top_k, dim=-1)
            return scores, chosen / chosen.sum(-1, keepdim=True), ids
        if self.output == "probs_routing_map":
            routing_map = torch.zeros_like(probs, dtype=torch.bool).scatter(1, ids, True)
            return torch.zeros_like(probs).scatter(1, ids, weights), routing_map
        assert self.output == "probabilities"
        return probs


class Routed(nn.Module):
    def __init__(self, router: nn.Module) -> None:
        super().__init__()
        self.router = router
        self.out = nn.Linear(DIM, 1)

    def forward(self, x):
        found = self.router(x)
        first = found[0] if isinstance(found, tuple) else found
        return self.out(x) * (1 + first.float().mean())


def _refused_run(tmp_path, router: nn.Module, spec: tensorquill.Router, steps: int = 3, name: str = "refused"):
    records, _, _, _ = _train(tmp_path, steps=steps, model=Routed(router), routers={"router": spec},
                              token_entropy=True, name=name)
    return records


@pytest.mark.parametrize("name", sorted(name for name, case in CASES.items() if "capture" in case))
def test_each_refused_router_of_the_shared_cases_is_refused_by_the_capture_in_its_words(tmp_path, name):
    made = CASES[name]["capture"]
    indices = {"logits_weights_ids": lambda out: out[2], "ids": lambda out: out,
               "ids_weights": lambda out: out[0], "scores_weights_ids": lambda out: out[2]}.get(made["output"]) \
        if made["indices"] else None
    logits = capture._AutoLogits("case", made["n_experts"]) if made.get("logits") else None
    spec = tensorquill.Router(made["n_experts"], made["top_k"], indices=indices, logits=logits,
                              scoring=made.get("scoring", "softmax"))
    records = _refused_run(tmp_path, Shaped(made["n_experts"], made["top_k"], made["output"]), spec, name=name)
    assert records[0]["token_entropy_refused"] == {"router": made["phrase"]}
    assert all("token_entropy" not in r for r in records) and all("token_entropy_refused" not in r for r in records[1:])
    assert all(r["moe"]["router"] for r in records), "the router's loads are still counted"
    check = tensorquill.build_evidence(records)["kind_checks"]["routing_entropy_collapse"]
    assert (check["value"], check["check"]) == ("unavailable", "token_entropy")


def test_a_router_given_with_no_indices_whose_output_holds_expert_ids_is_refused_at_its_first_step(tmp_path):
    records = _refused_run(tmp_path, Shaped(E, 2, "logits_ids"), tensorquill.Router(E, 2))
    assert records[0]["token_entropy_refused"]["router"].startswith(
        "its output at step 0 held an integer tensor, read as the chosen experts, not logits")
    assert all("token_entropy" not in r for r in records)


def test_a_router_whose_loads_are_not_counted_is_refused_for_its_entropy_too(tmp_path):
    # Logits of four experts for a router said to have eight: its counts are refused, and so is its entropy.
    records = _refused_run(tmp_path, Shaped(4, 2, "logits"), tensorquill.Router(E, 2))
    assert "router" in records[0]["moe_refused"]
    assert records[0]["token_entropy_refused"] == {
        "router": "its expert loads are not counted (moe_refused says why), so its logits are not read either"}


def test_routers_auto_reads_a_linear_gate_and_refuses_indices_without_logits():
    from tensorquill.router_registry import INDICES, Layout

    layout = Layout("layers.{i}.mlp.gate", "transformers.models.mixtral.modeling_mixtral.MixtralTopKRouter", INDICES, "")
    auto = type("Auto", (), {"entry": type("Entry", (), {"family": "Mixtral"})(), "layout": layout})()
    assert capture._entropy_refusal("g", tensorquill.Router(E, 2), auto) is None
    assert capture._entropy_refusal(
        "g", tensorquill.Router(E, 2, indices=capture._AutoIndices("Mixtral"), logits=capture._AutoLogits("Mixtral", E)), auto
    ) is None
    why = capture._entropy_refusal("g", tensorquill.Router(E, 2, indices=lambda out: out), auto)
    assert why is not None and "indices=" in why and "; " not in why

def test_a_router_asked_for_and_never_called_or_called_on_no_token_is_named_never_passed_over(tmp_path):
    """The capture marks a step read from no token (`{"mean": None, "tokens": 0, "called": ...}`), and the rule names
    a router so marked on every record: beside a router read the kind stays checked and the run is degraded;
    alone, the kind is unavailable, never not configured."""
    class Two(nn.Module):
        def __init__(self, empty: bool) -> None:
            super().__init__()
            self.gate, self.idle = nn.Linear(DIM, E), nn.Linear(DIM, E)
            self.out, self.empty = nn.Linear(DIM, 1), empty

        def forward(self, x):
            if self.empty:
                self.idle(x[:0])  # called on no token
            return self.out(x) * (1 + self.gate(x).softmax(-1).max(-1, keepdim=True).values)

    both = {"gate": tensorquill.Router(E, 2), "idle": tensorquill.Router(E, 2)}
    for empty, words in ((False, "never called in a training step recorded"), (True, "called on no token on any step")):
        records, _, _, _ = _train(tmp_path, model=Two(empty), routers=both, token_entropy=True, name=f"idle-{empty}")
        assert all(r["token_entropy"]["idle"] == {"mean": None, "tokens": 0, "called": empty} for r in records)
        evidence = tensorquill.build_evidence(records)
        entry = [n for n in evidence["not_checked"] if n["check"] == "token_entropy"][0]
        assert (entry["routers"], entry["routers_read"]) == (["idle"], 1) and words in entry["reason"]
        assert evidence["kind_checks"]["routing_entropy_collapse"]["value"] == "checked"
        assert evidence["run_state"]["state"] == "degraded"
    alone, _, _, _ = _train(tmp_path, model=Two(False), routers={"idle": tensorquill.Router(E, 2)}, token_entropy=True,
                            name="idle-alone")
    check = tensorquill.build_evidence(alone)["kind_checks"]["routing_entropy_collapse"]
    assert (check["value"], check["check"]) == ("unavailable", "token_entropy")


def test_a_gate_called_in_eval_mode_under_no_grad_every_step_is_named_as_held_and_reads_unavailable(tmp_path):
    """Its forwards are held as possible evaluations and none is counted (`_skip_forward`): every step is marked
    held, and the rule names the router as called with its forwards held, never as not called, and the kind reads
    unavailable, not not configured."""
    class Held(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate, self.out = nn.Linear(DIM, E).eval(), nn.Linear(DIM, 1)

        def forward(self, x):
            with torch.no_grad():
                self.gate(x)
            return self.out(x)

    records, _, _, _ = _train(tmp_path, model=Held(), token_entropy=True, name="held")
    assert all(r["token_entropy"]["gate"] == {"mean": None, "tokens": 0, "called": True, "held": True} for r in records)
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"]["routing_entropy_collapse"]
    assert (check["value"], check["check"]) == ("unavailable", "token_entropy")
    assert check["reason"] == (
        "router gate was asked for and called, but its forwards were held as possible evaluations (eval mode or no "
        "gradients) and none was counted, on every step recorded, so its token entropy was not read (not judged, for any "
        "cause, on 6 recorded steps from its first: steps 0, 1, 2, 3, 4 and 5)")


def test_a_step_with_a_row_of_no_distribution_is_named_as_a_step_not_judged(tmp_path):
    """A row of the router's logits all -inf, or holding +inf, has no distribution: that step's mean is NaN, written
    as the file writes a NaN, and the rule names it as a step not judged, never passing it over."""
    class Gate(nn.Module):  # its output, which the hook reads, holds the row with no distribution
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(DIM, E)
            self.step = 0

        def forward(self, x):
            logits = self.proj(x)
            if self.step in (3, 4):
                fill = -math.inf if self.step == 3 else math.inf
                logits = torch.cat([torch.full_like(logits[:1], fill), logits[1:]])
            self.step += 1
            return logits

    class Masked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate, self.out = Gate(), nn.Linear(DIM, 1)

        def forward(self, x):
            return self.out(x) * (1 + torch.nan_to_num(self.gate(x)).softmax(-1).max(-1, keepdim=True).values)

    model = Masked()
    torch.manual_seed(0)
    path = tmp_path / "masked.jsonl"
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(path), every=3, routers={"gate": tensorquill.Router(E, 2)},
                               token_entropy=True, heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    try:
        for _ in range(6):
            optimizer.zero_grad()
            model(torch.randn(16, DIM)).pow(2).mean().backward()
            optimizer.step()
    finally:
        session.close()
    records = tensorquill.load_records(path)
    # The file writes a NaN as the string "nan" (`JsonlSink`); the reader gives it back so.
    assert [str(r["token_entropy"]["gate"]["mean"]) == "nan" for r in records] == [False] * 3 + [True] * 2 + [False]
    entry = [n for n in tensorquill.build_evidence(records)["not_checked"] if n["check"] == "token_entropy"][0]
    assert entry["step"] == 3 and entry["reason"].startswith("router gate: 2 records carried a token entropy that was not")


def test_asked_for_with_no_router_named_is_refused_at_init():
    with pytest.raises(ValueError, match="token_entropy=True reads routers' logits, and no router is named"):
        tensorquill.init(Moe(), sink=tensorquill.MemorySink(), token_entropy=True)
    with pytest.raises(ValueError, match="no router is named"):
        tensorquill.init(Moe(), sink=tensorquill.MemorySink(), routers={}, token_entropy=True)


def test_routers_auto_reads_4x_and_5x_routers_and_refuses_unknown_or_no_logits_routers():
    """End to end on the registry's stand-ins (`test_routers_auto.py`): transformers 4.x's Mixtral gate (LOGITS)
    and 5.x's MixtralTopKRouter (INDICES + `_AutoLogits` reading the returned `router_logits` tuple element) are
    both read with `mean`, `max_abs_logit`, and `z_loss`; a class the registry does not know is refused."""
    import test_routers_auto as ra

    sink, _ = ra._train(ra._mixtral_4x(), routers="auto", token_entropy=True)
    names = [f"model.layers.{i}.block_sparse_moe.gate" for i in range(ra.LAYERS)]
    assert all(sorted(r["token_entropy"]) == names for r in sink.records)
    assert all(r["token_entropy"][n]["tokens"] == ra.TOKENS for r in sink.records for n in names)
    assert all("max_abs_logit" in r["token_entropy"][n] and "z_loss" in r["token_entropy"][n]
               for r in sink.records for n in names)
    assert "token_entropy_refused" not in sink.records[0]

    cls = ra._named(type("MixtralForCausalLM", (ra._ForCausalLM,), {}), f"{ra.MIXTRAL}.MixtralForCausalLM")
    torch.manual_seed(0)
    sink, _ = ra._train(cls(ra._Layer5, ra._mixtral_config()), routers="auto", token_entropy=True)
    names5 = [f"model.layers.{i}.mlp.gate" for i in range(ra.LAYERS)]
    assert "token_entropy_refused" not in sink.records[0]
    assert all(sorted(r["token_entropy"]) == names5 for r in sink.records)
    assert all(r["token_entropy"][n]["tokens"] == ra.TOKENS for r in sink.records for n in names5)
    assert all(
        r["token_entropy"][n]["max_abs_logit"] > 0 and r["token_entropy"][n]["z_loss"] > 0
        for r in sink.records for n in names5
    )
    assert all(r.get("moe") for r in sink.records)

    class Dense(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(ra.H, 1)

        def forward(self, x):
            return self.lin(x).pow(2).mean()

    sink, _ = ra._train(Dense(), routers="auto", token_entropy=True)
    key = f"{Dense.__module__}.{Dense.__qualname__}"
    assert sink.records[0]["token_entropy_refused"] == {
        key: "its expert loads are not counted (moe_refused says why), so its logits are not read either"}
    check = tensorquill.build_evidence(sink.records)["kind_checks"]["routing_entropy_collapse"]
    assert (check["value"], check["check"]) == ("unavailable", "token_entropy")


def test_router_logits_extractor_granite_layouts_compiled_and_microbatch_max(tmp_path):
    """Granite 5.13–5.20 `(indices, weights, logits)` and 5.21+ `(logits, weights, indices)` both work under
    `torch.compile(fullgraph=True)` via `_AutoLogits` and user `logits=`, recording exact `mean`, `max_abs_logit`
    (taking max across gradient-accumulation microbatches), and `z_loss`; a 2-tuple router without logits is
    refused cleanly for `token_entropy` while keeping its `moe` counts."""
    class GraniteRouter(nn.Module):
        def __init__(self, order: str) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(E, DIM))
            self.order = order

        def forward(self, x):
            logits = torch.nn.functional.linear(x, self.weight).float()
            top_v, top_i = logits.topk(2, dim=-1)
            weights = torch.softmax(top_v, dim=-1)
            if self.order == "5.13":
                return top_i, weights, logits
            if self.order == "5.21":
                return logits, weights, top_i
            return top_i, weights  # 2-tuple without logits (e.g. DeepSeek-V3 4.51–4.57)

    class Model(nn.Module):
        def __init__(self, order: str) -> None:
            super().__init__()
            self.router = GraniteRouter(order)
            self.out = nn.Linear(DIM, 1)

        def forward(self, x):
            out = self.router(x)
            w = out[1]
            return self.out(x) * (1.0 + w.sum(dim=-1, keepdim=True) * 0.01)

    for order in ("5.13", "5.21"):
        torch._dynamo.reset()
        torch.manual_seed(0)
        model = Model(order)
        sink = tensorquill.MemorySink()
        spec = tensorquill.Router(E, 2, indices=capture._AutoIndices("Granite-MoE"), logits=capture._AutoLogits("Granite-MoE", E))
        session = tensorquill.init(
            model, sink=sink, every=2, routers={"router": spec}, token_entropy=True,
            heartbeat_seconds=None, stack_seconds=None,
        )
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        x1 = torch.randn(16, DIM)
        x2 = torch.randn(16, DIM) * 3.0  # larger magnitude in microbatch 2 to verify max accumulation
        try:
            with torch.no_grad():
                l1 = torch.nn.functional.linear(x1, model.router.weight).float()
                l2 = torch.nn.functional.linear(x2, model.router.weight).float()
                both = torch.cat([l1, l2], dim=0).double()
                lp = torch.log_softmax(both, dim=-1)
                want_h = float(-(lp.exp() * lp).sum(dim=-1).mean())
                want_z = float(torch.logsumexp(both, dim=-1).square().mean())
                want_max = float(both.abs().amax())
            opt.zero_grad()
            compiled(x1).pow(2).mean().backward()
            compiled(x2).pow(2).mean().backward()
            opt.step()
        finally:
            session.close()
        assert len(sink.records) == 1
        rec = sink.records[0]
        assert "token_entropy_refused" not in rec
        got = rec["token_entropy"]["router"]
        assert got["tokens"] == 32
        assert abs(got["mean"] - want_h) < 1e-5
        assert abs(got["z_loss"] - want_z) < 1e-4
        assert abs(got["max_abs_logit"] - want_max) < 1e-5
        assert sum(rec["moe"]["router"]) == 64

    # 2-tuple without logits: refused cleanly for token_entropy, moe counts still recorded.
    torch.manual_seed(0)
    model2 = Model("2-tuple")
    sink2 = tensorquill.MemorySink()
    spec2 = tensorquill.Router(E, 2, indices=capture._AutoIndices("DeepSeek-V3"), logits=capture._AutoLogits("DeepSeek-V3", E))
    session2 = tensorquill.init(
        model2, sink=sink2, every=2, routers={"router": spec2}, token_entropy=True,
        heartbeat_seconds=None, stack_seconds=None,
    )
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.01)
    try:
        opt2.zero_grad()
        model2(torch.randn(16, DIM)).pow(2).mean().backward()
        opt2.step()
    finally:
        session2.close()
    assert "router" in sink2.records[0]["token_entropy_refused"]
    assert "token_entropy" not in sink2.records[0]
    assert sum(sink2.records[0]["moe"]["router"]) == 32


def test_a_refusal_is_said_once_and_never_raised_under_warnings_as_errors(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records = _refused_run(tmp_path, Shaped(E, 2, "probabilities"), tensorquill.Router(E, 2), steps=4)
        records_indices = _refused_run(tmp_path, Shaped(E, 2, "ids"), tensorquill.Router(E, 2, indices=lambda out: out),
                                       name="indices")
    assert "token_entropy_refused" in records[0] and "token_entropy_refused" in records_indices[0]
    with pytest.warns(RuntimeWarning, match="not reading the token entropy of the router 'router'") as said:
        _refused_run(tmp_path, Shaped(E, 2, "probabilities"), tensorquill.Router(E, 2), steps=4, name="said")
    assert sum("token entropy" in str(w.message) for w in said) == 1


def test_common_logit_offset_keeps_counts_and_entropy_invariant_raises_z_loss_and_is_retrieved_via_mcp(tmp_path):
    """End-to-end router fault test: shifting one router's logits by a common constant +25.0 from step 4
    leaves expert counts (`moe`) and token entropy unchanged, raises `max_abs_logit` and `z_loss` on the
    affected router at step 4, and is retrievable by router and step through MCP `get_series`. Also verifies
    older captures lacking `max_abs_logit`/`z_loss` still read cleanly through MCP."""
    from tensorquill import mcp_server

    fault_step = 4
    offset = 25.0
    steps = 8

    class TwoRouterMoe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.r0 = nn.Linear(DIM, E)
            self.r1 = nn.Linear(DIM, E)
            self.out = nn.Linear(DIM, 1)

        def forward(self, x):
            l0, l1 = self.r0(x), self.r1(x)
            return self.out(x) * (1.0 + 0.01 * (l0.softmax(-1).max(-1, keepdim=True).values
                                                + l1.softmax(-1).max(-1, keepdim=True).values))

    def run_once(shift: bool, path: Path) -> list[dict]:
        torch.manual_seed(7)
        model = TwoRouterMoe()
        shift_on = [False]

        def add_offset(_mod, _args, out):
            return out + offset if shift_on[0] else out

        handle = model.r1.register_forward_hook(add_offset) if shift else None
        try:
            session = tensorquill.init(
                model,
                run_id="offset-fault",
                every=4,
                sink=tensorquill.JsonlSink(path),
                routers={"r0": tensorquill.Router(E, 2), "r1": tensorquill.Router(E, 2)},
                token_entropy=True,
                heartbeat_seconds=None,
                stack_seconds=None,
            )
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            batches = [torch.randn(32, DIM) for _ in range(steps)]
            try:
                for step, x in enumerate(batches):
                    if shift and step == fault_step:
                        shift_on[0] = True
                    opt.zero_grad()
                    model(x).pow(2).mean().backward()
                    opt.step()
            finally:
                session.close()
        finally:
            if handle is not None:
                handle.remove()
        return tensorquill.load_records(path)

    clean_path = tmp_path / "clean.jsonl"
    fault_path = tmp_path / "fault.jsonl"
    clean_recs = run_once(False, clean_path)
    fault_recs = run_once(True, fault_path)

    # Expert counts and token entropy stay invariant under a common logit offset.
    for c, f in zip(clean_recs, fault_recs):
        assert f["moe"]["r0"] == c["moe"]["r0"]
        assert f["moe"]["r1"] == c["moe"]["r1"]
        assert abs(f["token_entropy"]["r1"]["mean"] - c["token_entropy"]["r1"]["mean"]) < 1e-4

    # Retrieve via MCP `get_series`: both `z_loss` and `max_abs_logit` jump sharply on r1 at step 4, flat on r0.
    def call_series(src, **arguments):
        reply = mcp_server.call_tool(src, 1, {"name": "get_series", "arguments": arguments})
        res = reply["result"]
        return res["isError"], res["content"][0]["text"]

    source = mcp_server.Source(fault_path)
    err, text = call_series(source, name="r1", kind="router", stat="z_loss")
    assert not err, text
    r1_z = json.loads(text)
    err, text = call_series(source, name="r1", kind="router", stat="max_abs_logit")
    assert not err, text
    r1_max = json.loads(text)
    err, text = call_series(source, name="r0", kind="router", stat="z_loss")
    assert not err, text
    r0_z = json.loads(text)
    err, text = call_series(source, name="r1", kind="router")
    assert not err, text
    r1_all = json.loads(text)

    z_by_step = dict(zip(r1_z["steps"], r1_z["values"]["z_loss"]))
    max_by_step = dict(zip(r1_max["steps"], r1_max["values"]["max_abs_logit"]))
    assert z_by_step[fault_step - 1] < 20.0
    assert z_by_step[fault_step] > 600.0
    assert max_by_step[fault_step - 1] < 5.0
    assert max_by_step[fault_step] > 20.0
    assert r1_z["over_range"]["z_loss"]["max_step"] >= fault_step
    assert r1_max["over_range"]["max_abs_logit"]["max_step"] >= fault_step
    assert r0_z["over_range"]["z_loss"]["max"] < 20.0
    assert {"token_entropy", "token_entropy_share", "max_abs_logit", "z_loss"} <= set(r1_all["values"])

    # Backward compatibility: older capture lacking max_abs_logit and z_loss still reads cleanly through MCP.
    legacy_path = tmp_path / "legacy.jsonl"
    legacy_recs = []
    for rec in clean_recs:
        copied = json.loads(json.dumps(rec))
        for rname in copied.get("token_entropy", {}):
            copied["token_entropy"][rname].pop("max_abs_logit", None)
            copied["token_entropy"][rname].pop("z_loss", None)
        legacy_recs.append(copied)
    legacy_path.write_text("\n".join(json.dumps(r) for r in legacy_recs) + "\n", encoding="utf-8")
    legacy_src = mcp_server.Source(legacy_path)
    err, text = call_series(legacy_src, name="r1", kind="router")
    assert not err, text
    legacy_res = json.loads(text)
    assert "token_entropy" in legacy_res["values"]
    assert "max_abs_logit" not in legacy_res["values"]
    assert "z_loss" not in legacy_res["values"]
    err, text = call_series(legacy_src, name="r1", kind="router", stat="z_loss")
    assert err and "has no `z_loss`" in text

