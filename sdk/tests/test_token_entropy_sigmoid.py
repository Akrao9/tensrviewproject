"""A sigmoid-scored router's token entropy (`Router(..., scoring="sigmoid")`, and DeepSeek-V3 under
`routers="auto"`): the entropy of its own normalised scores, p_e = sigmoid(l_e) / sum over e' of sigmoid(l_e'), the
normalised affinity s' of the DeepSeek-V3 technical report (arXiv 2412.19437, section 2.1.2, the complementary
sequence-wise auxiliary loss), and not of a softmax of its logits.

Held here: the formula against a float64 computation from the definition (sigmoid, then a division), in the hook's
float32, eager and compiled; no `z_loss` for such a router, whose scores are no softmax, and `scoring` written in its
entry, while a softmax router's entry is as it was; a scoring other than the two refused at `init`; the rule and the
MCP series reading such a router; and a tiny DeepSeek-V3 read with `routers="auto"` (needs transformers 5.13 or later).
"""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture

E, DIM = 8, 16


def _sigmoid_entropy(logits: torch.Tensor) -> float:
    """The mean over the rows of `logits` of the entropy of sigmoid(l) / sum(sigmoid(l)), in float64, computed from
    that definition and not through the log-space form the hook uses."""
    s = torch.sigmoid(logits.double())
    p = s / s.sum(-1, keepdim=True)
    return float(-(p * p.log()).sum(-1).mean())


class SigmoidMoe(nn.Module):
    """A gate, an `nn.Linear` whose output is its logits, choosing two of eight experts a token by their sigmoid
    scores, the chosen scores normalised to sum to 1, as DeepSeek-V3's router weighs its experts."""

    def __init__(self) -> None:
        super().__init__()
        self.pre = nn.Linear(DIM, DIM)
        self.gate = nn.Linear(DIM, E)
        self.experts = nn.ModuleList(nn.Linear(DIM, DIM) for _ in range(E))
        self.out = nn.Linear(DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre(x)
        scores, chosen = self.gate(h).sigmoid().topk(2, dim=-1)
        weights = scores / scores.sum(-1, keepdim=True)
        stacked = torch.stack([expert(h) for expert in self.experts], 1)
        return self.out((stacked.gather(1, chosen[:, :, None].expand(-1, -1, DIM)) * weights[..., None]).sum(1))


def _run(tmp_path, routers, *, steps=6, backend=None, every=3, scale_at=None, bias_from=None):
    """Train a `SigmoidMoe` for `steps` with `token_entropy=True`; the records, and each step's float64 reference
    of the gate's sigmoid entropy on that step's batch. `scale_at`: (step, factor) multiplies the gate's weights.
    `bias_from`: (step, value) sets the gate's bias to +value on experts 0 and 1 and -value on the rest before every
    step from that one on, a collapse onto two experts that training cannot undo."""
    torch.manual_seed(0)
    model = SigmoidMoe()
    path = tmp_path / "sigmoid.jsonl"
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(path), every=every, heartbeat_seconds=None,
                               stack_seconds=None, routers=routers, token_entropy=True)
    run = model if backend is None else torch.compile(model, backend=backend)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    data = torch.Generator().manual_seed(1)
    references = []
    try:
        for step in range(steps):
            if scale_at is not None and step == scale_at[0]:
                with torch.no_grad():
                    model.gate.weight.mul_(scale_at[1])
            if bias_from is not None and step >= bias_from[0]:
                with torch.no_grad():
                    model.gate.bias.copy_(torch.tensor([bias_from[1]] * 2 + [-bias_from[1]] * (E - 2)))
            x = torch.randn(32, DIM, generator=data)
            with torch.no_grad():
                h = torch.nn.functional.linear(x, model.pre.weight, model.pre.bias)
                references.append(_sigmoid_entropy(torch.nn.functional.linear(h, model.gate.weight, model.gate.bias)))
            loss = run(x).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    finally:
        session.close()
    return tensorquill.load_records(path), references, path


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens", [1, 4096])
def test_the_sigmoid_mean_is_within_1e_6_of_a_float64_computation_of_its_definition(dtype, tokens):
    """1e-6 at 256 experts whatever the logits' dtype (5.0e-7 the worst seen, at one token, CPU, PyTorch 2.15.0,
    Dec 10, 2026), and no z-loss summed."""
    within = 1e-6
    torch.manual_seed(1)
    worst = 0.0
    for _ in range(20):
        logits = (torch.randn(tokens, 256) * 4).to(dtype)
        buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
        capture._token_entropy(logits, buffer, sigmoid=True)
        worst = max(worst, abs(float(buffer[0]) / float(buffer[1]) - _sigmoid_entropy(logits)))
        assert float(buffer[3]) == 0.0
        assert float(buffer[4]) == float(logits.float().abs().amax())
    assert worst <= within, worst


def test_a_masked_expert_adds_nothing_to_the_sigmoid_mean_and_a_nan_logit_makes_it_nan():
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    capture._token_entropy(torch.tensor([[1.0, 2.0, 3.0, float("-inf")], [0.5, float("nan"), 0.0, 1.0]]), buffer,
                           sigmoid=True)
    assert buffer[1] == 2
    assert torch.isnan(buffer[0])
    buffer.zero_()
    capture._token_entropy(torch.tensor([[1.0, 2.0, 3.0, float("-inf")]]), buffer, sigmoid=True)
    assert abs(float(buffer[0]) - _sigmoid_entropy(torch.tensor([[1.0, 2.0, 3.0]]))) <= 1e-6
    buffer.zero_()
    capture._token_entropy(torch.tensor([[float("-inf")] * 4]), buffer, sigmoid=True)
    assert torch.isnan(buffer[0])


def test_a_positive_infinite_logit_is_a_score_of_one_and_leaves_the_sigmoid_mean_finite():
    """Unlike a softmax, whose row holding +inf has no distribution (NaN), sigmoid(+inf) is 1."""
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    capture._token_entropy(torch.tensor([[1.0, float("inf"), 0.0, 2.0]]), buffer, sigmoid=True)
    s = torch.tensor([[torch.sigmoid(torch.tensor(1.0, dtype=torch.float64)), 1.0,
                       torch.sigmoid(torch.tensor(0.0, dtype=torch.float64)),
                       torch.sigmoid(torch.tensor(2.0, dtype=torch.float64))]], dtype=torch.float64)
    p = s / s.sum()
    assert abs(float(buffer[0]) - float(-(p * p.log()).sum())) <= 1e-6


@pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
def test_a_router_given_scoring_sigmoid_records_the_entropy_of_its_normalised_sigmoid_scores(tmp_path, backend,
                                                                                               monkeypatch):
    """Eager, under `aot_eager` and under Inductor on the CPU (a cache of its own, as the softmax mean's Inductor
    test has)."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    torch._dynamo.reset()
    records, references, _ = _run(tmp_path, {"gate": tensorquill.Router(E, 2, scoring="sigmoid")}, backend=backend)
    entries = [r["token_entropy"]["gate"] for r in records]
    assert all(abs(e["mean"] - want) <= 1e-6 for e, want in zip(entries, references)), (entries, references)
    assert all(e["scoring"] == "sigmoid" and "z_loss" not in e and e["tokens"] == 32 for e in entries)
    assert all(e["max_abs_logit"] > 0 for e in entries)
    assert all("token_entropy_refused" not in r for r in records)


def test_a_softmax_routers_entry_holds_no_scoring_key_and_keeps_its_z_loss(tmp_path):
    records, _, _ = _run(tmp_path, {"gate": tensorquill.Router(E, 2)})
    entries = [r["token_entropy"]["gate"] for r in records]
    assert all(set(e) == {"mean", "tokens", "max_abs_logit", "z_loss"} for e in entries), entries


@pytest.mark.parametrize("scoring", ["tanh", "Sigmoid", None, 1])
def test_a_scoring_other_than_softmax_or_sigmoid_is_refused_at_init(scoring):
    with pytest.raises(ValueError, match="scoring must be 'softmax' or 'sigmoid'"):
        tensorquill.init(SigmoidMoe(), sink=tensorquill.MemorySink(), heartbeat_seconds=None, stack_seconds=None,
                         routers={"gate": tensorquill.Router(E, 2, scoring=scoring)})


def test_the_rule_judges_a_sigmoid_router_and_the_mcp_series_says_its_scoring_and_has_no_z_loss(tmp_path):
    from tensorquill import mcp_server

    records, _, path = _run(tmp_path, {"gate": tensorquill.Router(E, 2, scoring="sigmoid")}, steps=20, every=5)
    check = tensorquill.build_evidence(records)["kind_checks"]["routing_entropy_collapse"]
    assert check["value"] == "checked", check
    reply = mcp_server.call_tool(mcp_server.Source(path), 1, {"name": "get_series", "arguments": {
        "name": "gate", "kind": "router"}})
    series = json.loads(reply["result"]["content"][0]["text"])
    assert series["token_entropy_scoring"] == "sigmoid"
    assert "z_loss" not in series["values"]
    assert "token_entropy_share" in series["values"]


def _deepseek_v3():
    tf = pytest.importorskip("transformers")
    major, minor = (int(part) for part in tf.__version__.split(".")[:2])
    if not hasattr(tf, "DeepseekV3Config") or (major, minor) < (5, 13):
        pytest.skip(f"transformers {tf.__version__}: DeepSeek-V3's router returns its logits from 5.13 on")
    config = tf.DeepseekV3Config(n_routed_experts=8, num_experts_per_tok=2, n_group=4, topk_group=2,
                                 first_k_dense_replace=1, n_shared_experts=1, moe_intermediate_size=16,
                                 kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8,
                                 v_head_dim=8, vocab_size=64, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
                                 max_position_embeddings=64)
    torch.manual_seed(0)
    return tf.DeepseekV3ForCausalLM(config).train(), ["model.layers.1.mlp.gate", "model.layers.2.mlp.gate"]


def test_routers_auto_records_a_tiny_deepseek_v3s_entropy_over_its_normalised_sigmoid_scores():
    """Three SGD steps on CPU, a record each; the reference is computed in float64 from the logits the router
    returned (its first element), read by a hook of the test's own."""
    model, names = _deepseek_v3()
    seen: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    handles = [model.get_submodule(name).register_forward_hook(
        lambda module, args, out, name=name: seen[name].append(out[0].detach().double().clone())) for name in names]
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, stack_seconds=None,
                               routers="auto", token_entropy=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    data = torch.Generator().manual_seed(1)
    references = []
    try:
        for _ in range(3):
            for name in names:
                seen[name].clear()
            ids = torch.randint(0, 64, (2, 16), generator=data)
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            references.append({name: _sigmoid_entropy(torch.cat(seen[name])) for name in names})
    finally:
        session.close()
        for handle in handles:
            handle.remove()
    assert len(sink.records) == 3
    for record, reference in zip(sink.records, references):
        assert "token_entropy_refused" not in record and "moe_refused" not in record
        for name in names:
            entry = record["token_entropy"][name]
            assert entry["scoring"] == "sigmoid" and "z_loss" not in entry and entry["tokens"] == 32
            assert abs(entry["mean"] - reference[name]) <= 1e-6, (entry, reference[name])


def _collapses(records) -> list:
    return [(i["step"], i.get("confirmed_step")) for i in tensorquill.build_evidence(records).get("incidents", [])
            if i.get("kind") == "routing_entropy_collapse"]


def test_a_sigmoid_routers_collapse_onto_two_experts_is_raised_and_its_gate_scaled_tenfold_is_not(tmp_path):
    """What the share of the normalised sigmoid scores can see, at the rule's thresholds (CPU, Dec 10, 2026): it falls
    only as the losers' scores go to 0, not as the winners' saturate. A bias of +10 on two experts and -10 on six from
    step 150 took the share to 0.34 of its baseline, raised at 150 and confirmed at 152, as on a softmax router; the
    gate's weights multiplied by 10 at step 150 left it at 0.83 (0.40 on a softmax router of the same toy, raised), and
    by 100 at 0.70, neither raised."""
    sigmoid = {"gate": tensorquill.Router(E, 2, scoring="sigmoid")}
    collapsed, _, _ = _run(tmp_path / "bias", sigmoid, steps=300, every=50, bias_from=(150, 10.0))
    assert _collapses(collapsed) == [(150, 152)]
    scaled, _, _ = _run(tmp_path / "scaled", sigmoid, steps=300, every=50, scale_at=(150, 10.0))
    assert _collapses(scaled) == []
