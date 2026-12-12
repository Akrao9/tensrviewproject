"""The frozen-parameter check on a real PEFT LoRA model (row 126, Dec 12, 2026): a small Llama with tied embeddings and
LoRA adapters on its attention projections, trained on CPU. The adapter trains without a frozen-base alert; an
adapter merge into the base weights that nobody declared is seen and named, and the monitor's verdict is held against
an exact copy of every frozen tensor taken in this small test only; a merge declared with `session.frozen_change`
raises nothing; and a merged copy made out of place, as TRL's `_merge_lora` does for vLLM (it adds each adapter's
product to a clone of the base weight and leaves the module as it was), leaves the base weights unchanged.
"""

from __future__ import annotations

import pytest
import torch

import tensorquill
from tensorquill.capture_frozen import sample_positions

peft = pytest.importorskip("peft", reason="peft is not installed")
transformers = pytest.importorskip("transformers", reason="transformers is not installed")

KIND = "frozen_weights_changed"


def lora_model():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                                      tie_word_embeddings=True)
    base = transformers.LlamaForCausalLM(config)
    lora = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                           init_lora_weights=True)
    return peft.get_peft_model(base, lora)


def lora_layers(model):
    return [m for m in model.modules() if isinstance(m, peft.tuners.lora.LoraLayer)]


def train(tmp_path, model, at=None, steps=12):
    path = tmp_path / "lora.jsonl"
    session = tensorquill.init(model, run_id="lora", capture="full", every=4, weights=2, frozen_check=True,
                               sink=tensorquill.JsonlSink(path))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    g = torch.Generator().manual_seed(0)
    for step in range(steps):
        ids = torch.randint(0, 64, (4, 16), generator=g)
        optimizer.zero_grad()
        model(input_ids=ids, labels=ids).loss.backward()
        optimizer.step()
        if at is not None:
            at(step, session)
    session.close()
    return tensorquill.load_records(path), session


def frozen_copy(model):
    return {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}


def test_the_adapter_trains_and_the_frozen_base_raises_no_alert(tmp_path):
    model = lora_model()
    adapters = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    before = frozen_copy(model)
    records, session = train(tmp_path, model)
    assert any(not torch.equal(adapters[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters() if not p.requires_grad)
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"][KIND]
    assert check["value"] == "checked" and not [i for i in evidence["incidents"] if i["kind"] == KIND]
    watched = session._frozen_watch.entries
    names = [e.name for e in watched]
    assert not any("lora_" in n for n in names)
    [embed] = [e for e in watched if e.name.endswith("embed_tokens.weight")]
    assert [a for a in embed.aliases] == ["base_model.model.lm_head.weight"]
    assert check["coverage"]["watched"] == len(watched) == len(before)


def fold_in(model):
    """Each adapter's product added to its base weight in place, the module left unmerged so that it trains on: the
    persistent change an in-place merge makes, with nothing declared."""
    with torch.no_grad():
        for layer in lora_layers(model):
            layer.get_base_layer().weight.add_(layer.get_delta_weight("default"))


def agree_with_exact(model, copies, incident):
    """The tensors an exact comparison finds changed, and the check that the monitor named exactly those changed at
    a position it samples, and no tensor the exact comparison finds unchanged."""
    exact = {name for name, p in model.named_parameters() if not p.requires_grad and not torch.equal(copies[name], p)}
    at_samples = set()
    for name in exact:
        now = dict(model.named_parameters())[name].detach().reshape(-1)
        then = copies[name].reshape(-1)
        if any(now[i].view(torch.int32) != then[i].view(torch.int32) for i in sample_positions(name, now.numel(), 64)):
            at_samples.add(name)
    flagged = set() if incident is None else (
        set(incident["parameters"]) | {p for later in incident.get("later", ()) for p in later["parameters"]})
    assert at_samples <= flagged <= exact, (at_samples, flagged, exact)
    return exact, at_samples, flagged


def test_an_undeclared_merge_is_seen_and_agrees_with_an_exact_copy_at_the_positions_it_sampled(tmp_path):
    model = lora_model()
    copies = {}

    def merge(step, session):
        if step == 4:
            copies.update(frozen_copy(model))
            fold_in(model)

    records, session = train(tmp_path, model, at=merge)
    evidence = tensorquill.build_evidence(records)
    [incident] = [i for i in evidence["incidents"] if i["kind"] == KIND]
    assert (incident["since_step"], incident["step"]) == (3, 5)
    exact, at_samples, flagged = agree_with_exact(model, copies, incident)
    assert len(exact) == 4 and all(n.endswith(("q_proj.base_layer.weight", "v_proj.base_layer.weight")) for n in exact)
    assert at_samples == flagged == exact and incident["parameters_total"] == 4


def test_an_undeclared_merge_and_unmerge_is_judged_as_an_exact_copy_judges_it_at_the_sampled_positions(tmp_path):
    """PEFT's in-place merge and unmerge add and subtract the adapter's product, which can leave rounding drift in
    the base weight. Whatever drift there is, the monitor names a tensor only when an exact copy finds it changed,
    and names every tensor the exact copy finds changed at a sampled position."""
    model = lora_model()
    copies = {}

    def round_trip(step, session):
        if step == 4:
            copies.update(frozen_copy(model))
            for layer in lora_layers(model):
                layer.merge()
                layer.unmerge()

    records, _ = train(tmp_path, model, at=round_trip)
    evidence = tensorquill.build_evidence(records)
    found = [i for i in evidence["incidents"] if i["kind"] == KIND]
    agree_with_exact(model, copies, found[0] if found else None)
    assert evidence["kind_checks"][KIND]["value"] == "checked"


def test_a_declared_merge_and_a_declared_fold_raise_nothing(tmp_path):
    model = lora_model()

    def merge(step, session):
        if step == 4:
            with session.frozen_change("adapter merge"):
                for layer in lora_layers(model):
                    layer.merge()
                    layer.unmerge()
        if step == 8:
            with session.frozen_change("adapter folded in"):
                fold_in(model)

    records, _ = train(tmp_path, model, at=merge)
    evidence = tensorquill.build_evidence(records)
    assert not [i for i in evidence["incidents"] if i["kind"] == KIND]
    declared = [r["frozen_weights"].get("baselined_why") for r in records if "frozen_weights" in r]
    watched = declared[0]["first baseline"]
    assert {"declared: adapter merge": watched} in declared and {"declared: adapter folded in": watched} in declared


def test_a_merged_copy_made_out_of_place_leaves_the_base_unchanged(tmp_path):
    model = lora_model()
    exported = {}

    def export(step, session):
        if step in (4, 8):
            with torch.no_grad():
                for name, layer in [(n, m) for n, m in model.named_modules()
                                    if isinstance(m, peft.tuners.lora.LoraLayer)]:
                    weight = layer.get_base_layer().weight
                    delta = layer.get_delta_weight("default")
                    exported[name] = weight.data.clone() + delta

    before = frozen_copy(model)
    records, _ = train(tmp_path, model, at=export)
    assert len(exported) == 4
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters() if not p.requires_grad)
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert not [i for i in evidence["incidents"] if i["kind"] == KIND]
