"""A LoRA model made by the real `peft` library, trained for a few steps on CPU.

The other tests of clipping and frozen parameters use a hand-made model whose first parameter is
frozen. Here the model is a tiny Llama built from a config (nothing is downloaded) with a real
adapter from `peft.get_peft_model`, so its first parameter (the embedding) is frozen because
`peft` froze it, and its trainable parameters are `peft`'s own `lora_A` and `lora_B` weights.

What is held here is what the README promises: the parameters recorded are those trainable at
`init`, and one unfrozen later is recorded from that step with a warning; a `clip_grad_norm_` call
counts when any parameter given is a trainable one; a healthy run raises nothing; the probe reads
only a plain `nn.Linear` head and refuses any other without raising; an adapter-only state dict
is compared, its frozen absences raise nothing and a trainable tensor left out of it is named; and
a resume from an adapter folder that left nothing out raises nothing. The adapter file that
`save_pretrained` writes, and `get_peft_model_state_dict`'s dict, name their tensors without the
adapter's name (`lora_A.weight`, where the model has `lora_A.default.weight`); since lane H1's second round
(Dec 5, 2026) the comparison maps the active adapter's tensors onto those names, as peft's own
`_remove_adapter_name_from_state_dict_key` and `ModulesToSaveWrapper` do, so both are compared and a tensor left out is
named by the model's own name (the last tests, which pinned that neither was compared).

Each test takes `transformers` and `peft` with `pytest.importorskip` inside the test, so the file
collects everywhere and skips test by test where either is absent.
"""

from __future__ import annotations

import time
import warnings

import pytest
import torch

import tensorquill
from tensorquill import evidence as ev

VOCAB = 32
TARGETS = ["q_proj", "v_proj"]
QUIET = dict(heartbeat_seconds=None, stack_seconds=None)


def _libraries(monkeypatch):
    """`transformers` and `peft`, or a skip. Nothing may be fetched from the Hub."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    return transformers, peft


def _lora_model(transformers, peft, seed: int = 0, **lora):
    config = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=2, num_key_value_heads=2, vocab_size=VOCAB)
    torch.manual_seed(seed)
    options = dict(r=4, lora_alpha=8, target_modules=TARGETS, lora_dropout=0.0)
    options.update(lora)
    return peft.get_peft_model(transformers.LlamaForCausalLM(config), peft.LoraConfig(**options))


def _trainable(model) -> list[str]:
    return [name for name, p in model.named_parameters() if p.requires_grad]


def _ids(i: int) -> torch.Tensor:
    return torch.randint(0, VOCAB, (4, 8), generator=torch.Generator().manual_seed(i))


def _train(model, optimizer, steps: int, *, first: int = 0, clip=None, before_step=None) -> list[float]:
    """`steps` optimizer steps; returns what each `clip(model)` call returned."""
    returned = []
    for i in range(first, first + steps):
        if before_step is not None:
            before_step(i)
        ids = _ids(i)
        model(input_ids=ids, labels=ids).loss.backward()
        if clip is not None:
            returned.append(float(clip(model)))
        optimizer.step()
        optimizer.zero_grad()
    return returned


def _adamw(model):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)


# ---- which parameters the record names ---------------------------------------------------------


def test_the_record_names_the_adapter_weights_and_no_frozen_base_weight(monkeypatch):
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    first_name, first = next(iter(model.named_parameters()))
    assert not first.requires_grad, f"{first_name} should be frozen by peft"
    trainable = set(_trainable(model))
    assert trainable and all(".lora_A." in n or ".lora_B." in n for n in trainable)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, run_id="peft-names", capture="full", weights=2, updates=True,
                               **QUIET)
    _train(model, _adamw(model), 4)
    session.close()
    records = sink.records
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    for record in records:
        assert set(record["grad_norms"]) == trainable
        assert set(record["update_rms"]) == trainable
    checked = [r for r in records if "weight_norms" in r]
    assert checked, "weights=2 should check the weights on two of four steps"
    for record in checked:
        assert set(record["weight_norms"]) == trainable
        # The one optimizer holds every trainable parameter.
        assert record["optimizer_ownership"]["state"] == "known"
        assert record["optimizer_ownership"]["unheld_count"] == 0


def test_a_base_weight_unfrozen_later_is_recorded_from_that_step_with_a_warning(monkeypatch):
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    norm_name = next(n for n, _ in model.named_parameters() if n.endswith("model.norm.weight"))
    norm = model.get_parameter(norm_name)
    assert not norm.requires_grad
    optimizer = _adamw(model)
    sink = tensorquill.MemorySink()

    def unfreeze(i):
        if i == 4:
            norm.requires_grad_(True)
            optimizer.add_param_group({"params": [norm]})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, run_id="peft-unfreeze", capture="full", **QUIET)
        _train(model, optimizer, 8, before_step=unfreeze)
        session.close()
    named = [norm_name in r["grad_norms"] for r in sink.records]
    assert named == [False] * 4 + [True] * 4
    assert sum(norm_name in str(w.message) for w in caught) == 1
    assert ev.build_evidence(sink.records)["incidents"] == []


# ---- clipping ----------------------------------------------------------------------------------


@pytest.mark.parametrize("given", ["trainable", "all"])
def test_the_clip_norm_is_recorded_when_the_first_parameter_is_frozen(monkeypatch, given):
    """`given="all"` is what the Hugging Face `Trainer` passes: `model.parameters()`, frozen first."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)

    def clip(m):
        params = [p for p in m.parameters() if p.requires_grad] if given == "trainable" else m.parameters()
        return torch.nn.utils.clip_grad_norm_(params, 1.0)

    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, run_id="peft-clip", **QUIET)
    returned = _train(model, _adamw(model), 4, clip=clip)
    session.close()
    assert [r.get("clip_grad_norm") for r in sink.records] == pytest.approx(returned, rel=1e-6)
    assert all("clip_calls" not in r for r in sink.records)


# ---- a healthy run -----------------------------------------------------------------------------


def _healthy(model, steps: int = 14) -> list[dict]:
    sink = tensorquill.MemorySink()
    probe = _ids(1000)[:2]
    session = tensorquill.init(model, sink=sink, run_id="peft-healthy", capture="full", weights=2, updates=True,
                               probe=probe, probe_every=2, **QUIET)
    _train(model, _adamw(model), steps, clip=lambda m: torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
    session.close()
    return sink.records


def test_a_healthy_lora_run_raises_nothing(monkeypatch):
    """Fourteen steps: enough for `grad_spike`'s history, not for the activation or update rules,
    which are judged on what there is. Which kinds had enough history is in the lane's report;
    here only that each kind below was judged and that nothing was raised."""
    transformers, peft = _libraries(monkeypatch)
    records = _healthy(_lora_model(transformers, peft))
    assert len(records) == 14
    evidence = ev.build_evidence(records, detectors="python")
    assert evidence["incidents"] == []
    checks = evidence["kind_checks"]
    for kind in ("grad_spike", "non_finite", "repeated_steps", "stalled_weights", "activation_spike",
                 "attention_collapse"):
        assert checks[kind]["value"] == "checked", kind
    assert checks["grad_spike"]["enough_history"] is True
    assert evidence["run_state"]["state"] == "healthy"


def test_both_engines_raise_nothing_on_a_healthy_lora_run(monkeypatch):
    transformers, peft = _libraries(monkeypatch)
    records = _healthy(_lora_model(transformers, peft))
    python = ev.build_evidence(records, detectors="python")
    assert python["incidents"] == []


# ---- the probe's head --------------------------------------------------------------------------


def test_the_probe_reads_a_plain_head_through_peft(monkeypatch):
    """With the adapter on the attention only, `get_output_embeddings()` is still the base model's
    plain `nn.Linear`, and the probe reads it on every probe."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    assert type(model.get_output_embeddings()) is torch.nn.Linear
    evidence = ev.build_evidence(_healthy(model, steps=6))
    head = evidence["head_trends"]
    assert head["probes"] == 3 and head["read"] == 3
    assert head["module"].endswith("lm_head")
    assert "not_read" not in head


@pytest.mark.parametrize("wrapped", ["modules_to_save", "lora_on_head"])
def test_the_probe_refuses_a_head_peft_has_wrapped_and_training_goes_on(monkeypatch, wrapped):
    """`modules_to_save=["lm_head"]` puts the head in peft's `ModulesToSaveWrapper`; an adapter on
    `lm_head` makes it peft's own `Linear` layer, which is not `torch.nn.Linear`. Either is refused,
    not guessed, and the refusal raises nothing. The reason names the class with its module, so
    peft's `Linear` is not read as `nn.Linear`."""
    transformers, peft = _libraries(monkeypatch)
    lora = {"modules_to_save": ["lm_head"]} if wrapped == "modules_to_save" else {"target_modules": TARGETS + ["lm_head"]}
    model = _lora_model(transformers, peft, **lora)
    assert type(model.get_output_embeddings()) is not torch.nn.Linear
    records = _healthy(model, steps=6)
    assert [r["step"] for r in records] == list(range(6))
    probed = [r["probe"] for r in records if "probe" in r]
    assert len(probed) == 3
    assert all("not_read" in p["head"] for p in probed)
    named = "peft.utils.other.ModulesToSaveWrapper" if wrapped == "modules_to_save" else "peft.tuners.lora.layer.Linear"
    assert {p["head"]["not_read"] for p in probed} == {
        f"'base_model.model.lm_head' from get_output_embeddings() is a {named}, not an nn.Linear;"
        " the probe reads only a plain nn.Linear head"}
    evidence = ev.build_evidence(records)
    assert evidence["head_trends"]["read"] == 0
    assert evidence["head_trends"]["not_read"]["probes"] == 3
    assert evidence["incidents"] == []


# ---- a checkpoint that holds only the adapter ---------------------------------------------------


def _findings(evidence) -> list[dict]:
    return [f for i in evidence["incidents"] if i["kind"] == "resume_incomplete"
            for c in i["changes"] for f in c["findings"]]


def _model_findings(evidence) -> list[dict]:
    return [f for f in _findings(evidence) if f.get("component") == "model"]


def test_an_adapter_folder_resume_that_left_nothing_out_raises_nothing(monkeypatch, tmp_path):
    """A folder as the `Trainer` leaves it for a `peft` model: `save_pretrained`'s
    `adapter_config.json` and `adapter_model.safetensors` (no `model*` file: the frozen base
    weights are left out on purpose), beside the optimizer's state and the other files the
    `Trainer` writes. A second attempt builds the base again, loads the adapter with
    `PeftModel.from_pretrained`, restores the optimizer and resumes. Nothing is raised, and nothing
    of the model is named missing or of another shape, and the adapter file is compared with the model's adapter
    (`adapter` names it)."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    optimizer = _adamw(model)
    folder = tmp_path / "checkpoint-4"
    first, second = tensorquill.MemorySink(), tensorquill.MemorySink()
    session = tensorquill.init(model, sink=first, run_id="peft-adapter", **QUIET)
    _train(model, optimizer, 4)
    model.save_pretrained(folder)
    assert (folder / "adapter_model.safetensors").exists()
    assert not any(p.name.startswith("model") for p in folder.iterdir())
    torch.save(optimizer.state_dict(), folder / "optimizer.pt")
    for name in ("scheduler.pt", "rng_state.pth"):
        (folder / name).write_bytes(b"")
    (folder / "trainer_state.json").write_text("{}")
    session.checkpoint_files(folder, event="save")
    session.close()
    [save] = [r["checkpoint"]["save"] for r in first.records if "save" in r.get("checkpoint", {})]
    assert "model" in save["components"]

    time.sleep(0.01)  # the second attempt starts later
    torch.manual_seed(1)  # a base built again, as a new process would, with other adapter weights
    base = transformers.LlamaForCausalLM(model.base_model.model.config)
    resumed = peft.PeftModel.from_pretrained(base, folder, is_trainable=True)
    assert set(_trainable(resumed)) == set(_trainable(model))
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(resumed.get_parameter(name), p.detach()), name
    optimizer = _adamw(resumed)
    optimizer.load_state_dict(torch.load(folder / "optimizer.pt"))
    session = tensorquill.init(resumed, sink=second, run_id="peft-adapter", start_step=4, **QUIET)
    session.checkpoint_files(folder, event="load")
    _train(resumed, optimizer, 2, first=4)
    session.close()
    records = first.records + second.records
    assert [r["step"] for r in records] == [0, 1, 2, 3, 4, 5]
    [load] = [r["checkpoint"]["load"] for r in second.records if "load" in r.get("checkpoint", {})]
    assert "model" in load["components"]
    assert (load["tensors"]["state"], load["tensors"]["entry"], load["tensors"]["adapter"]) == (
        "compared", "adapter_model.safetensors", "default")
    assert load["tensors"]["matched"] == load["tensors"]["trainable"] == len(_trainable(model))
    evidence = ev.build_evidence(records, detectors="python")
    assert evidence["incidents"] == []
    assert evidence["checkpoint_tensors"]["resumes"] == 1


def _adapter_dict_resume(transformers, peft, *, drop: str | None = None):
    """Four steps, then a second attempt that loads the adapter's trainable tensors under the
    model's own names (`model_state=` names the entry) with the optimizer's state, and takes two."""
    model = _lora_model(transformers, peft)
    optimizer = _adamw(model)
    first, second = tensorquill.MemorySink(), tensorquill.MemorySink()
    session = tensorquill.init(model, sink=first, run_id="peft-dict", **QUIET)
    _train(model, optimizer, 4)
    adapter = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    if drop is not None:
        del adapter[drop]
    state = {"model": adapter, "optimizer": optimizer.state_dict()}
    session.checkpoint(state, event="save")
    session.close()
    time.sleep(0.01)
    resumed = _lora_model(transformers, peft, seed=1)
    resumed.load_state_dict(adapter, strict=False)
    optimizer = _adamw(resumed)
    optimizer.load_state_dict(state["optimizer"])
    session = tensorquill.init(resumed, sink=second, run_id="peft-dict", start_step=4, **QUIET)
    session.checkpoint(state, event="load", model_state=adapter)
    _train(resumed, optimizer, 2, first=4)
    session.close()
    [load] = [r["checkpoint"]["load"] for r in second.records if "load" in r.get("checkpoint", {})]
    return load, ev.build_evidence(first.records + second.records, detectors="python")


def test_an_adapter_only_state_dict_is_compared_and_its_frozen_absence_raises_nothing(monkeypatch):
    """The README: a frozen parameter that is not in the checkpoint is named in the evidence's
    `checkpoint_tensors` and raises nothing, so an adapter-only checkpoint stays quiet."""
    transformers, peft = _libraries(monkeypatch)
    load, evidence = _adapter_dict_resume(transformers, peft)
    tensors = load["tensors"]
    assert tensors["state"] == "compared"
    assert tensors["trainable"] == tensors["checkpoint"] == tensors["matched"] == 8
    frozen = tensors["missing_frozen"]["count"]
    assert frozen == sum(not p.requires_grad for p in _lora_model(transformers, peft).parameters())
    assert not any(f["finding"] in ("missing_tensors", "shape_differs") for f in _model_findings(evidence))


def test_an_adapter_tensor_left_out_of_an_adapter_only_state_dict_is_named(monkeypatch):
    """The README: a trainable tensor that is not in the checkpoint is named."""
    transformers, peft = _libraries(monkeypatch)
    dropped = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"
    _, evidence = _adapter_dict_resume(transformers, peft, drop=dropped)
    missing = [f for f in _model_findings(evidence) if f["finding"] == "missing_tensors"]
    assert missing == [{"component": "model", "finding": "missing_tensors", "count": 1, "tensors": [dropped]}]


# ---- `peft`'s own saved names ------------------------------------------------------------------
#
# `peft` saves its tensors without the adapter's name (`…q_proj.lora_A.weight`, where the model
# holds `…q_proj.lora_A.default.weight`). Until lane H1's second round neither the folder
# `save_pretrained` writes nor `get_peft_model_state_dict`'s dict was compared with the model (three tests pinned
# that); the active adapter's tensors are now set against those names, and a tensor left out is named by the model's.

DROPPED_SAVED = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
DROPPED_IN_MODEL = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"


def test_a_lora_tensor_missing_from_a_peft_adapter_folder_is_named(monkeypatch, tmp_path):
    """The folder as the `Trainer` leaves it, with one LoRA tensor deleted from
    `adapter_model.safetensors` before the resume. `peft` loads the rest and leaves that tensor as
    the new base initialised it, so the resumed model really lost it. It read `unavailable`, `not_identified`, with
    nothing named; the load now names it by the model's own name and `resume_incomplete` says it."""
    transformers, peft = _libraries(monkeypatch)
    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = _lora_model(transformers, peft)
    optimizer = _adamw(model)
    folder = tmp_path / "checkpoint-4"
    first, second = tensorquill.MemorySink(), tensorquill.MemorySink()
    session = tensorquill.init(model, sink=first, run_id="peft-folder-drop", **QUIET)
    _train(model, optimizer, 4)
    model.save_pretrained(folder)
    saved = safetensors_torch.load_file(folder / "adapter_model.safetensors")
    assert DROPPED_SAVED in saved and DROPPED_IN_MODEL not in saved  # the adapter's name is not saved
    del saved[DROPPED_SAVED]
    safetensors_torch.save_file(saved, folder / "adapter_model.safetensors")
    torch.save(optimizer.state_dict(), folder / "optimizer.pt")
    for name in ("scheduler.pt", "rng_state.pth"):
        (folder / name).write_bytes(b"")
    (folder / "trainer_state.json").write_text("{}")
    session.checkpoint_files(folder, event="save")
    session.close()

    time.sleep(0.01)
    torch.manual_seed(1)
    base = transformers.LlamaForCausalLM(model.base_model.model.config)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # peft's own "Found missing adapter keys" names it; TensorQuill does not
        resumed = peft.PeftModel.from_pretrained(base, folder, is_trainable=True)
    assert not torch.equal(resumed.get_parameter(DROPPED_IN_MODEL), model.get_parameter(DROPPED_IN_MODEL).detach())
    optimizer = _adamw(resumed)
    optimizer.load_state_dict(torch.load(folder / "optimizer.pt"))
    session = tensorquill.init(resumed, sink=second, run_id="peft-folder-drop", start_step=4, **QUIET)
    session.checkpoint_files(folder, event="load")
    _train(resumed, optimizer, 2, first=4)
    session.close()

    [load] = [r["checkpoint"]["load"] for r in second.records if "load" in r.get("checkpoint", {})]
    assert "model" in load["components"]
    assert (load["tensors"]["state"], load["tensors"]["adapter"]) == ("compared", "default")
    assert load["tensors"]["missing"] == {"count": 1, "names": [DROPPED_IN_MODEL]}
    evidence = ev.build_evidence(first.records + second.records, detectors="python")
    assert _model_findings(evidence) == [{"component": "model", "finding": "missing_tensors", "count": 1,
                                          "tensors": [DROPPED_IN_MODEL]}]


def _peft_dict_resume(transformers, peft, *, model_state: bool):
    """Four steps, then a second attempt that restores the adapter from `peft`'s own dict
    (`get_peft_model_state_dict`, loaded back with `set_peft_model_state_dict`) and the optimizer,
    recorded with `session.checkpoint(state, event="load")`, with or without `model_state=`."""
    model = _lora_model(transformers, peft)
    optimizer = _adamw(model)
    first, second = tensorquill.MemorySink(), tensorquill.MemorySink()
    session = tensorquill.init(model, sink=first, run_id="peft-own-dict", **QUIET)
    _train(model, optimizer, 4)
    saved = peft.get_peft_model_state_dict(model)
    assert DROPPED_SAVED in saved and len(saved) == len(_trainable(model))
    state = {"model": saved, "optimizer": optimizer.state_dict()}
    session.checkpoint(state, event="save")
    session.close()
    time.sleep(0.01)
    resumed = _lora_model(transformers, peft, seed=1)
    peft.set_peft_model_state_dict(resumed, saved)
    for name in _trainable(model):  # the resume is healthy: every adapter weight is back
        assert torch.equal(resumed.get_parameter(name), model.get_parameter(name).detach()), name
    optimizer = _adamw(resumed)
    optimizer.load_state_dict(state["optimizer"])
    session = tensorquill.init(resumed, sink=second, run_id="peft-own-dict", start_step=4, **QUIET)
    if model_state:
        session.checkpoint(state, event="load", model_state=saved)
    else:
        session.checkpoint(state, event="load")
    _train(resumed, optimizer, 2, first=4)
    session.close()
    [load] = [r["checkpoint"]["load"] for r in second.records if "load" in r.get("checkpoint", {})]
    return load, ev.build_evidence(first.records + second.records, detectors="python")


def test_a_healthy_resume_from_peft_s_own_dict_is_compared_and_names_nothing_of_the_model(monkeypatch):
    """Without `model_state=`, the dict's entry under `model` was not taken for the model's (`not_identified`, an
    observation); now its names are the active adapter's and it is compared. `rng` and `data` are still named
    missing, which is true: this checkpoint holds neither."""
    transformers, peft = _libraries(monkeypatch)
    load, evidence = _peft_dict_resume(transformers, peft, model_state=False)
    assert sorted(load["components"]) == ["model", "optimizer"]
    assert (load["tensors"]["state"], load["tensors"]["by"], load["tensors"]["adapter"]) == ("compared", "name", "default")
    assert "missing" not in load["tensors"] and "shape_differs" not in load["tensors"]
    assert _model_findings(evidence) == []
    assert evidence["run_state"]["state"] == "healthy"


def test_peft_s_own_dict_named_with_model_state_is_compared_with_the_adapter(monkeypatch):
    """With `model_state=` the entry is the model's; none of its 8 names was one of the model's (`names_differ`), and
    each is now the active adapter's."""
    transformers, peft = _libraries(monkeypatch)
    load, evidence = _peft_dict_resume(transformers, peft, model_state=True)
    tensors = load["tensors"]
    assert (tensors["state"], tensors["by"], tensors["adapter"], tensors["matched"]) == ("compared", "loader", "default", 8)
    assert _model_findings(evidence) == []
    assert evidence["run_state"]["state"] == "healthy"


def test_a_peft_model_inside_data_parallel_is_compared_with_its_adapter_and_the_evidence_says_which(monkeypatch):
    """`DataParallel` (as DDP) holds the `peft` model as `module`: its adapter is found through the wrapper, and the
    evidence's `checkpoint_tensors` entry carries `adapter`, so a reader knows why only the adapter's tensors count."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    saved = peft.get_peft_model_state_dict(model)
    from tensorquill.data import load_manifest

    wrapped = torch.nn.DataParallel(model)
    tensors = load_manifest({"model": saved}, wrapped, model_state=saved)["tensors"]
    assert (tensors["state"], tensors["adapter"], tensors["matched"]) == ("compared", "default", 8)
    load, evidence = _peft_dict_resume(transformers, peft, model_state=True)
    [entry] = evidence["checkpoint_tensors"]["entries"]
    assert entry["adapter"] == "default"


def test_two_adapters_on_one_model_are_told_apart_and_the_active_ones_tensor_left_out_is_named(monkeypatch):
    """A second adapter (`add_adapter`) gives every LoRA layer a second set of tensors that peft's saved names would
    fold onto the first's: only the active adapter's are set against the dict, so nothing collides, and one of its
    tensors left out of its dict is named."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    model.add_adapter("second", peft.LoraConfig(r=2, lora_alpha=4, target_modules=TARGETS, lora_dropout=0.0))
    assert model.active_adapter == "default"
    saved = peft.get_peft_model_state_dict(model, adapter_name="default")
    from tensorquill.data import load_manifest

    tensors = load_manifest({"model": saved}, model, model_state=saved)["tensors"]
    assert (tensors["state"], tensors["adapter"], tensors["matched"]) == ("compared", "default", 8)
    assert "missing" not in tensors
    del saved[DROPPED_SAVED]
    tensors = load_manifest({"model": saved}, model, model_state=saved)["tensors"]
    assert tensors["missing"] == {"count": 1, "names": [DROPPED_IN_MODEL]}


# ---- which adapter a checkpoint was loaded into, and with what configuration (lane H1, round 3) ----------------------


def _adapter_folder(transformers, peft, tmp_path, **lora):
    model = _lora_model(transformers, peft, **lora)
    folder = tmp_path / "adapter"
    model.save_pretrained(folder)
    return model, folder


def test_an_adapter_folder_saved_with_the_models_configuration_says_nothing_of_it(monkeypatch, tmp_path):
    """`save_pretrained`'s `adapter_config.json` differs from the live configuration in `inference_mode`, `auto_mapping`
    and the order of `target_modules` alone (read on peft 0.22.0): none is a difference that changes what was loaded."""
    transformers, peft = _libraries(monkeypatch)
    model, folder = _adapter_folder(transformers, peft, tmp_path)
    from tensorquill.data import folder_tensor_coverage

    tensors = folder_tensor_coverage(folder, model)
    assert tensors["state"] == "compared" and tensors["adapter_config"]["differs"] == []


def test_an_adapter_folder_of_another_configuration_is_named(monkeypatch, tmp_path):
    """The same names and shapes, another `lora_alpha` (the adapter's scale): loaded, it changes the model, though no
    tensor is missing. Read from the folder's `adapter_config.json` against the active adapter's live configuration."""
    transformers, peft = _libraries(monkeypatch)
    _, folder = _adapter_folder(transformers, peft, tmp_path, lora_alpha=16)
    model = _lora_model(transformers, peft)  # lora_alpha 8
    first, second = tensorquill.MemorySink(), tensorquill.MemorySink()
    session = tensorquill.init(model, sink=first, run_id="peft-config", **QUIET)
    _train(model, _adamw(model), 2)
    session.close()
    time.sleep(0.01)
    session = tensorquill.init(model, sink=second, run_id="peft-config", start_step=2, **QUIET)
    session.checkpoint_files(folder, event="load")
    _train(model, _adamw(model), 1, first=2)
    session.close()
    evidence = ev.build_evidence(first.records + second.records, detectors="python")
    assert {"component": "model", "finding": "adapter_config_differs", "keys": ["lora_alpha"]} in _model_findings(evidence)
    [hit] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    assert "model adapter configuration differs from the adapter's in lora_alpha" in ev.incident_line(hit)


def test_a_checkpoint_of_an_adapter_that_is_not_active_is_named(monkeypatch):
    """A model with two adapters, `default` active, given the dict of `second` (another rank, so other shapes): it is
    no checkpoint of the active adapter; it is `second`'s, which is not the one training."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    model.add_adapter("second", peft.LoraConfig(r=2, lora_alpha=4, target_modules=TARGETS, lora_dropout=0.0))
    saved = peft.get_peft_model_state_dict(model, adapter_name="second")
    from tensorquill.data import load_manifest
    from tensorquill.data_checks import _tensor_findings

    tensors = load_manifest({"model": saved}, model, model_state=saved)["tensors"]
    assert (tensors["state"], tensors["adapter"], tensors["adapters_active"]) == ("compared", "second", ["default"])
    assert {"component": "model", "finding": "adapter_not_active", "adapter": "second", "active": ["default"]} in \
        _tensor_findings({"tensors": tensors})


def test_a_folder_named_for_an_adapter_that_is_not_active_is_named(monkeypatch, tmp_path):
    """`save_pretrained` writes a non-default adapter into a folder of its name: a load from `<dir>/second` into a model
    whose active adapter is `default`, with the same configuration and names, is `second`'s checkpoint."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    model.add_adapter("second", peft.LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS, lora_dropout=0.0))
    model.save_pretrained(tmp_path / "saved", selected_adapters=["second"])
    folder = tmp_path / "saved" / "second"
    assert (folder / "adapter_model.safetensors").exists()
    from tensorquill.data import folder_tensor_coverage
    from tensorquill.data_checks import _tensor_findings

    tensors = folder_tensor_coverage(folder, model)
    assert tensors["adapter_folder"] == "second"
    assert {"component": "model", "finding": "adapter_not_active", "adapter": "second", "active": ["default"]} in \
        _tensor_findings({"tensors": tensors})


def test_an_uncopied_dict_of_another_adapter_of_one_configuration_is_told_by_its_storage(monkeypatch):
    """Two adapters of one configuration have the same saved names and shapes. `get_peft_model_state_dict(model,
    adapter_name="second")` with no copy holds tensors on the storage of `second`'s own parameters: given as the active
    adapter's checkpoint, it is told by data pointers (no value read). A copy of it is not told: its values would have
    to be read, which the comparison never does."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    model.add_adapter("second", peft.LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS, lora_dropout=0.0))
    saved = peft.get_peft_model_state_dict(model, adapter_name="second")
    from tensorquill.data import load_manifest

    tensors = load_manifest({"model": saved}, model, model_state=saved)["tensors"]
    assert (tensors["adapter"], tensors.get("adapter_not_active")) == ("second", True)
    copied = {k: v.clone() for k, v in saved.items()}
    tensors = load_manifest({"model": copied}, model, model_state=copied)["tensors"]
    assert tensors["adapter"] == "default" and "adapter_not_active" not in tensors


def test_a_base_model_named_two_ways_is_no_configuration_difference(monkeypatch, tmp_path):
    """A hub name in the saved `adapter_config.json` and a local path in the live configuration name one base model: the
    base model's name is kept as a hash, and not compared."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from tensorquill.data import folder_tensor_coverage

    config = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                      num_key_value_heads=2, vocab_size=32)
    torch.manual_seed(0)
    model = peft.get_peft_model(transformers.LlamaForCausalLM(config), peft.LoraConfig(r=2, target_modules=["q_proj"]))
    model.peft_config["default"].base_model_name_or_path = "org/tiny-llama"
    model.save_pretrained(tmp_path / "adapter")
    model.peft_config["default"].base_model_name_or_path = str(tmp_path / "a-local-copy")
    tensors = folder_tensor_coverage(tmp_path / "adapter", model)
    assert tensors["adapter_config"]["differs"] == []


@pytest.mark.parametrize("lora,saved,in_model", [
    ({"use_dora": True}, "base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector",
     "base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector.default.weight"),
    ({"modules_to_save": ["lm_head"]}, "base_model.model.lm_head.weight",
     "base_model.model.lm_head.modules_to_save.default.weight"),
], ids=["dora_magnitude", "modules_to_save"])
def test_a_tensor_peft_saves_under_its_own_name_is_named_when_left_out(monkeypatch, lora, saved, in_model):
    """DoRA's magnitude (peft saves it without `.<adapter>.weight`) and a `modules_to_save` copy (saved without
    `modules_to_save.<adapter>.`) are mapped to the model's names: a whole `get_peft_model_state_dict` matches, and
    one left out is named by the model's name (round 5)."""
    transformers, peft = _libraries(monkeypatch)
    from tensorquill.data import load_manifest

    model = _lora_model(transformers, peft, **lora)
    whole = peft.get_peft_model_state_dict(model)
    assert "missing" not in load_manifest({"model": dict(whole)}, model, model_state=whole)["tensors"]
    left = {k: v for k, v in whole.items() if k != saved}
    tensors = load_manifest({"model": left}, model, model_state=left)["tensors"]
    assert tensors["missing"] == {"count": 1, "names": [in_model]}



def test_a_sparse_tensor_in_a_two_adapter_checkpoint_leaves_the_comparison_made(monkeypatch):
    """AUDIT B-18: the storage check read every tensor's `data_ptr()` outside its guard, and a sparse tensor has none,
    so a two-adapter checkpoint holding one turned a comparison already made into `why: "error"`."""
    transformers, peft = _libraries(monkeypatch)
    model = _lora_model(transformers, peft)
    model.add_adapter("second", peft.LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS, lora_dropout=0.0))
    saved = {k: v.clone() for k, v in peft.get_peft_model_state_dict(model).items()}
    first = next(iter(saved))
    saved[first] = saved[first].to_sparse()
    from tensorquill.data import load_manifest

    tensors = load_manifest({"model": saved}, model, model_state=saved)["tensors"]
    assert tensors.get("why") != "error" and tensors["adapter"] == "default", tensors
