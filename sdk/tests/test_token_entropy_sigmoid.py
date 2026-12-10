"""A sigmoid-scored router's token entropy (`Router(..., scoring="sigmoid")`, and DeepSeek-V3 under
`routers="auto"`): the entropy of its own normalised scores, p_e = sigmoid(l_e) / sum over e' of sigmoid(l_e'), the
normalised affinity s' of the DeepSeek-V3 technical report (arXiv 2412.19437, section 2.1.2, the complementary
sequence-wise auxiliary loss), and not of a softmax of its logits.

Held here: the formula against a float64 computation from the definition (sigmoid, then a division), in the hook's
float32, eager and compiled; no `z_loss` for such a router, whose scores are no softmax, and `scoring` written in its
entry, while a softmax router's entry is as it was; a scoring other than the two refused at `init`; the rule and the
MCP series reading such a router; and a tiny DeepSeek-V3 read with `routers="auto"` (needs transformers 5.13 or later).
Also, for a sigmoid and a softmax router alike, logits far from 0 (-1e3 to -1e30, +1e4) against a float64 reference,
each row's H within [0, ln n], and a router whose logits drift there raising no collapse.
"""

from __future__ import annotations

import json
import math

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
    """A gate, an `nn.Linear` whose output is its logits, choosing two of `experts` experts a token by their sigmoid
    scores, the chosen scores normalised to sum to 1 (plus 1e-20, so scores that are all 0 weigh nothing), as
    DeepSeek-V3's router weighs its experts."""

    def __init__(self, experts: int = E) -> None:
        super().__init__()
        self.pre = nn.Linear(DIM, DIM)
        self.gate = nn.Linear(DIM, experts)
        self.experts = nn.ModuleList(nn.Linear(DIM, DIM) for _ in range(experts))
        self.out = nn.Linear(DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre(x)
        scores, chosen = self.gate(h).sigmoid().topk(2, dim=-1)
        weights = scores / (scores.sum(-1, keepdim=True) + 1e-20)
        stacked = torch.stack([expert(h) for expert in self.experts], 1)
        return self.out((stacked.gather(1, chosen[:, :, None].expand(-1, -1, DIM)) * weights[..., None]).sum(1))


def _run(tmp_path, routers, *, steps=6, backend=None, every=3, scale_at=None, bias_from=None, experts=E,
         flat_from=None):
    """Train a `SigmoidMoe` for `steps` with `token_entropy=True`; the records, and each step's float64 reference
    of the gate's sigmoid entropy on that step's batch. `scale_at`: (step, factor) multiplies the gate's weights.
    `bias_from`: (step, value) sets the gate's bias to +value on experts 0 and 1 and -value on the rest before every
    step from that one on, a collapse onto two experts that training cannot undo. `flat_from`: (step, value) sets the
    gate's weights to 0 and every bias to `value` before every step from that one on, so every logit is `value` and
    the scores are exactly uniform."""
    torch.manual_seed(0)
    model = SigmoidMoe(experts)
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
            if flat_from is not None and step >= flat_from[0]:
                with torch.no_grad():
                    model.gate.weight.zero_()
                    model.gate.bias.fill_(flat_from[1])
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
    """1e-6 at 256 experts whatever the logits' dtype (4.1e-7 the worst seen, at one token, CPU, PyTorch 2.15.0 and
    2.6.0, Dec 10, 2026), and no z-loss summed."""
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


def _entropy64(logits: torch.Tensor, sigmoid: bool = True) -> torch.Tensor:
    """Each row's entropy in float64 of the normalised sigmoid scores (`sigmoid`) or of the softmax of `logits`, in
    log space: the softmax of `logsigmoid(l)`, `p log p` taken as 0 where p is 0. Unlike `_sigmoid_entropy` it holds
    logits below -745, where a float64 sigmoid is 0; a row with no finite logit is NaN, as a softmax of it is."""
    y = logits.double()
    if sigmoid:
        y = torch.nn.functional.logsigmoid(y)
    p = torch.log_softmax(y, dim=-1).exp()
    return -torch.special.xlogy(p, p).sum(-1)


def _alternating(tokens: int, experts: int) -> torch.Tensor:
    """-1 and +1 by index, the same on every PyTorch: `(token + expert)` odd is +1."""
    t = torch.arange(tokens)[:, None] + torch.arange(experts)[None, :]
    return (t % 2).double() * 2 - 1


FAR = {
    "all -1e3": lambda: torch.full((8, 64), -1e3, dtype=torch.float64),
    "all -1e4": lambda: torch.full((8, 64), -1e4, dtype=torch.float64),
    "all -1e5": lambda: torch.full((8, 64), -1e5, dtype=torch.float64),
    "-1e5 +- 1": lambda: -1e5 + _alternating(8, 64),
    "all -1e30": lambda: torch.full((8, 64), -1e30, dtype=torch.float64),
    "-1e4 + 20 * (+-1)": lambda: -1e4 + 20 * _alternating(8, 64),
    "-1e5 +- 1, half masked": lambda: torch.where(torch.arange(64) < 32, -1e5 + _alternating(8, 64), float("-inf")),
    "all +1e4": lambda: torch.full((8, 64), 1e4, dtype=torch.float64),
}


@pytest.mark.parametrize("sigmoid", [True, False], ids=["sigmoid", "softmax"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("case", sorted(FAR))
def test_the_mean_of_large_logits_is_within_1e_6_of_float64(case, dtype, sigmoid):
    """64 experts, 8 tokens, the reviewer's table (Dec 10, 2026) and three more rows, against `_entropy64` of the
    logits as rounded to `dtype`. 1e-6 is the bound the near-uniform test holds at 256 experts; the worst seen here
    is 1.9e-7 (-1e5 +- 1, float32, CPU, PyTorch 2.6.0; 6.9e-8 on 2.15.0, Dec 10, 2026). float16 holds nothing below
    -65504, so its -1e5 and -1e30 rows are all -inf: those means are NaN, as a softmax gives, and the rule names such
    a step not judged. bfloat16 rounds -1e5 +- 1 to -1e5 (its spacing there is 512), so that row is uniform."""
    logits = FAR[case]().to(dtype)
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    capture._token_entropy(logits, buffer, sigmoid=sigmoid)
    want = float(_entropy64(logits, sigmoid).mean())
    got = float(buffer[0]) / float(buffer[1])
    if want != want:
        assert got != got, got
    else:
        assert abs(got - want) <= 1e-6, (got, want)


@pytest.mark.parametrize("sigmoid", [True, False], ids=["sigmoid", "softmax"])
@pytest.mark.parametrize("experts", [2, 8, 64, 256, 4096])
def test_the_entropy_of_a_row_is_never_negative_nor_above_ln_n_by_more_than_the_rules_slack(experts, sigmoid):
    """One token at a time, over offsets from 0 to -1e30 and spreads from 1e-3 to 1e30, and exactly uniform rows at
    every offset: each row's H in [0, ln(n) + ENTROPY_ABOVE], so the rule judges every finite row, and a uniform row
    within 1e-6 of ln(n)."""
    from tensorquill.evidence_moe import ENTROPY_ABOVE

    torch.manual_seed(2)
    top = math.log(experts) + ENTROPY_ABOVE
    for offset in (0.0, -1e2, -1e3, -1e4, -1e5, -1e8, -1e15, -1e30, 1e4):
        uniform = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
        capture._token_entropy(torch.full((1, experts), offset), uniform, sigmoid=sigmoid)
        assert abs(float(uniform[0]) - math.log(experts)) <= 1e-6, (offset, float(uniform[0]))
        assert float(uniform[0]) <= top
        for spread in (1e-3, 1.0, 1e2, 1e5, 1e30):
            for _ in range(4):
                buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
                capture._token_entropy((offset + torch.randn(1, experts, dtype=torch.float64) * spread).float(),
                                       buffer, sigmoid=sigmoid)
                assert 0.0 <= float(buffer[0]) <= top, (offset, spread, float(buffer[0]))


@pytest.mark.parametrize("scoring, flat", [("sigmoid", -1e4), ("softmax", -1e30)])
@pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
def test_a_router_whose_logits_drift_far_below_0_reads_uniform_and_raises_no_collapse(tmp_path, backend, scoring,
                                                                                       flat, monkeypatch):
    """The reviewer's false incident (Dec 10, 2026), through the hook: 64 experts, every logit -1e4 from step 12 on,
    which are exactly uniform scores (share 1). Before the row's maximum was taken out ahead of the logsumexp, each
    such step read a mean of 1.194 (share 0.287), and the collapse was raised at step 12, confirmed at 14. A softmax
    router whose every logit is -1e30 (a large finite mask on every expert) read 0, also raised at 12."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    torch._dynamo.reset()
    records, _, _ = _run(tmp_path, {"gate": tensorquill.Router(64, 2, scoring=scoring)}, steps=16, every=4,
                         backend=backend, experts=64, flat_from=(12, flat))
    flat = [r["token_entropy"]["gate"]["mean"] for r in records if r["step"] >= 12]
    assert len(flat) == 4 and all(abs(mean - math.log(64)) <= 1e-6 for mean in flat), flat
    assert _collapses(records) == []


@pytest.mark.parametrize("row", [[float("-inf")] * 4, [1.0, float("inf"), 0.0, 2.0], [1.0, float("nan"), 0.0, 2.0]],
                         ids=["all -inf", "+inf", "nan"])
def test_a_softmax_rows_z_loss_and_mean_where_its_maximum_is_not_finite_are_what_logsumexp_gave(row):
    """The z-loss of a row with no finite maximum is `logsumexp(x)^2` as it was before the shift (inf for a row of
    -inf or one holding +inf, NaN for one holding NaN), and its H NaN: no softmax of it exists."""
    logits = torch.tensor([row])
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    capture._token_entropy(logits, buffer)
    want = float(torch.logsumexp(logits, dim=-1).square())
    assert torch.isnan(buffer[0])
    assert float(buffer[3]) == want or (want != want and float(buffer[3]) != float(buffer[3])), float(buffer[3])


class Scores(nn.Module):
    """A router whose output is (sigmoid scores, chosen ids). `mode`: "one-hot", 1.0 on expert 0 and 0.0 on the rest
    for every token; "near one-hot", 0.999 and 0.001; "spread", the sigmoid of its own logits, about 0.5 each."""

    def __init__(self, experts: int, mode: str) -> None:
        super().__init__()
        self.proj, self.mode = nn.Linear(DIM, experts), mode

    def forward(self, x: torch.Tensor):
        scores = self.proj(x).sigmoid()
        if self.mode != "spread":
            low = 0.0 if self.mode == "one-hot" else 1e-3
            scores = (scores * 0 + low).index_fill(-1, torch.tensor([0]), 1.0 - low)
        return scores, scores.topk(2, dim=-1).indices


class ScoredMoe(nn.Module):
    def __init__(self, experts: int, mode: str) -> None:
        super().__init__()
        self.router = Scores(experts, mode)
        self.out = nn.Linear(DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(x) * (1 + self.router(x)[0].mean())


def _scores_run(experts: int, mode: str, steps: int = 4, backend: str | None = None) -> list:
    """Train a `ScoredMoe` whose router is given `logits=` returning its scores, 32 tokens a step; its records."""
    torch.manual_seed(0)
    model = ScoredMoe(experts, mode)
    sink = tensorquill.MemorySink()
    router = tensorquill.Router(experts, 2, indices=lambda out: out[1], logits=lambda out: out[0], scoring="sigmoid")
    session = tensorquill.init(model, sink=sink, every=2, heartbeat_seconds=None, stack_seconds=None,
                               routers={"router": router}, token_entropy=True)
    run = model if backend is None else torch.compile(model, backend=backend)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    data = torch.Generator().manual_seed(1)
    try:
        for _ in range(steps):
            loss = run(torch.randn(32, DIM, generator=data)).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    finally:
        session.close()
    return sink.records


@pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
@pytest.mark.parametrize("mode", ["one-hot", "near one-hot", "spread"])
def test_a_sigmoid_router_given_its_scores_as_logits_is_refused_by_name_and_nothing_of_it_is_read(tmp_path, mode,
                                                                                                    backend, monkeypatch):
    """The reviewer's silent false negative (Dec 10, 2026), 64 experts, `logits=` returning the scores. Before this
    guard (at edcb141b, CPU) the one-hot scores were refused on steps of 32 tokens only because each row summed to 1,
    in the softmax guard's words, and recorded a share of 0.9997 on steps of 8; the near one-hot scores (0.999 and
    0.001, a collapse all the same) and an untrained router's scores recorded 0.9997 at 32 tokens and nothing refused
    them. Every value of every token's row of a step of 32 tokens lies within [0, 1], so the router is now refused
    at its first step, in words that begin as the softmax guard's (the rule then drops what the attempt recorded of
    it), and nothing of it is read after; eager, under `aot_eager` and under Inductor on the CPU."""
    from tensorquill.evidence_moe import ENTROPY_PROBABILITIES_WORDS

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    torch._dynamo.reset()
    records = _scores_run(64, mode, backend=backend)
    why = records[0]["token_entropy_refused"]["router"]
    assert why.startswith(ENTROPY_PROBABILITIES_WORDS + ", not logits: at step 0 every value of every token's row lay "
                                                         "within [0, 1], as sigmoid scores do"), why
    assert "scoring='sigmoid'" in why and "pre-sigmoid logits" in why
    assert all("token_entropy" not in r for r in records)
    check = tensorquill.build_evidence(records)["kind_checks"]["routing_entropy_collapse"]
    assert (check["value"], check["check"]) == ("unavailable", "token_entropy")


@pytest.mark.parametrize("experts", [2, 3, 8, 64, 256, 4096])
def test_logits_that_all_lie_within_0_and_1_read_a_share_no_collapse_can_reach(experts):
    """What the guard for sigmoid scores gives up on the step it refuses: logits in [0, 1] have sigmoids between 0.5
    and 0.731, whose normalised entropy is least with some at 1 and the rest at 0, and even that is a share of 0.974
    at 2 experts and more above (0.991 at 8, 0.996 at 64; CPU, Dec 10, 2026). A collapse is flagged at a share of at
    most half its baseline, so no such step could be seen to collapse. The refusal holds for the session, so what is
    lost is the steps after it (the README's limits)."""
    worst = min(_share_of([[1.0] * k + [0.0] * (experts - k)]) for k in range(1, experts))
    assert worst >= 0.97, worst


def _share_of(rows: list) -> float:
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    logits = torch.tensor(rows)
    capture._token_entropy(logits, buffer, sigmoid=True)
    return float(buffer[0]) / float(buffer[1]) / math.log(logits.shape[-1])


@pytest.mark.parametrize("rows, counted", [
    ([[0.0] * 8] * 4, 0), ([[0.5] * 8] * 4, 0), ([[0.5, 0.51, 0.49, 0.5, 0.5, 0.52, 0.5, 0.48]] * 4, 4),
    ([[0.5, -0.01, 0.49, 0.5, 0.5, 0.52, 0.5, 0.48]] * 4, 0), ([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 4, 4),
    ([[1.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 4, 0), ([[float("nan")] + [0.5] * 7] * 4, 0),
], ids=["zeros", "constant", "within", "one below 0", "one-hot", "one above 1", "nan"])
def test_the_rows_a_sigmoid_router_counts_as_scores_are_those_within_0_and_1_and_not_constant(rows, counted):
    """A constant row reads uniform whatever its value, so it is no evidence: a gate whose weights start at 0 (every
    logit 0.0) is not refused, nor a step of padding tokens. What the guard does refuse (CPU, Dec 10, 2026, 500 steps
    of 32 tokens each): logits centred on 0.5 at a spread of 0.1 or less on every step at 2, 8 and 64 experts, on 0.25
    at a spread of 0.01 or less; none centred on 0 or 1, nor any at a spread of 0.3 or more."""
    buffer = torch.zeros(capture._ENTROPY_WIDTH, dtype=torch.float64)
    capture._token_entropy(torch.tensor(rows), buffer, sigmoid=True)
    assert float(buffer[2]) == counted


def test_a_sigmoid_router_whose_gate_starts_at_zero_is_read_and_not_refused(tmp_path):
    """Every logit 0.0 on every step, 32 tokens: uniform scores, read as ln(8), not refused."""
    records, _, _ = _run(tmp_path, {"gate": tensorquill.Router(E, 2, scoring="sigmoid")}, steps=4, every=2,
                         flat_from=(0, 0.0))
    assert all("token_entropy_refused" not in r for r in records)
    assert all(abs(r["token_entropy"]["gate"]["mean"] - math.log(E)) <= 1e-6 for r in records)


def test_a_sigmoid_routers_logits_at_init_scale_are_not_refused(tmp_path):
    """Logits of a freshly made gate (`nn.Linear`, about +-0.5) hold negative values on some token of every step, so
    the guard for sigmoid scores does not refuse them: 32 tokens a step, 8 experts."""
    records, _, _ = _run(tmp_path, {"gate": tensorquill.Router(E, 2, scoring="sigmoid")})
    assert all("token_entropy_refused" not in r for r in records)
    assert all(r["token_entropy"]["gate"]["tokens"] == 32 for r in records)
