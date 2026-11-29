"""Which entry of a checkpoint is the model's state (`data._model_state`): a mapping of tensors is the model
component only when it looks like a model's state dict, so a mapping of cached tensors cannot stand in for
the model; and `grads_not_read` is a note, not a series `first_divergence` lists as not compared.
"""

from __future__ import annotations

import sys

import pytest
import torch

from tensorquill import manifest as mf
from tensorquill.data import checkpoint_manifest
from tensorquill.divergence import first_divergence


# --------------------------------------------------------------------------------------------------
# Lane Y6 (wave Y): the run manifest and checkpoint and comparison metadata.
#
# - XC9: a mapping of tensors is the model component only when it looks like a model's state
#   dict (its key names a model, or its entries are parameter paths), so a mapping of cached
#   tensors cannot stand in for the model; and `grads_not_read` is a note, not a series that
#   `first_divergence` lists as not compared.
# --------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_tracker(monkeypatch):
    for name in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_NAME", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "SLURM_STEP_ID",
                 "RANK", "LOCAL_RANK", "WORLD_SIZE", mf.PROJECT_ENV, mf.NAME_ENV, "TENSORQUILL_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)


# --- XC9: what a checkpoint's model component is -----------------------------------------------


def test_xc9_a_mapping_of_cached_tensors_is_not_the_model():
    manifest = checkpoint_manifest({
        "embedding_cache": {"cached_embedding": torch.zeros(4)},
        "optimizer": {"state": {}, "param_groups": [{}]},
    })
    assert "model" not in manifest["components"]
    assert manifest["other"] == ["embedding_cache.cached_embedding"]


@pytest.mark.parametrize("key", ["embedding_cache", "cache", "model_cache", "weights_cache", "ema_cache", "module_cache",
                                 "state", "dict", "cache_state_dict"])
def test_xc9_a_cache_is_not_the_model_whatever_word_its_name_holds(key):
    manifest = checkpoint_manifest({key: {"cached_embedding": torch.zeros(4), "cached_keys": torch.zeros(4)}})
    assert "model" not in manifest["components"]


def test_xc9_a_mapping_of_cached_tensors_beside_the_model_is_not_listed_as_the_model():
    model = torch.nn.Linear(2, 2)
    manifest = checkpoint_manifest({
        "model": model.state_dict(),
        "cache": {"cached_embedding": torch.zeros(4), "cached_keys": torch.zeros(4)},
    })
    assert manifest["components"]["model"]["keys"] == ["model"]
    assert manifest["components"]["model"]["tensors"] == 2


def test_xc9_a_resume_whose_checkpoint_holds_only_cached_tensors_finds_the_model_missing():
    from tensorquill import data_checks

    first = {"checkpoint": {"load": checkpoint_manifest({
        "embedding_cache": {"cached_embedding": torch.zeros(4)},
        "optimizer": {"state": {0: {"step": 3}}, "param_groups": [{}]},
    })}}
    findings, _, checked = data_checks._state_findings(first, 3, 3, None, False, None, None)
    # Wave AB (STEP_AND_EVIDENCE_CONTRACT.md, section 4): not found is `not_identified`, not `missing`.
    assert checked and {"component": "model", "finding": "not_identified"} in findings


class _Batched(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)
        self.norm = torch.nn.BatchNorm1d(2)


class _OnlyCache(torch.nn.Module):
    """A model whose state dict is a single buffer named like a cache."""

    def __init__(self):
        super().__init__()
        self.register_buffer("cached_embedding", torch.zeros(4))


def _ddp_keys(module: torch.nn.Module) -> dict:
    return {f"module.{k}": v for k, v in module.state_dict().items()}


def _compiled_keys(module: torch.nn.Module) -> dict:
    return {f"_orig_mod.{k}": v for k, v in module.state_dict().items()}


@pytest.mark.parametrize("key, state, tensors", [
    ("model", torch.nn.Linear(2, 2).state_dict(), 2),  # weight, bias
    ("state_dict", torch.nn.Linear(2, 2).state_dict(), 2),  # Lightning
    ("ema", torch.nn.BatchNorm1d(2).state_dict(), 5),  # running_mean, running_var, num_batches_tracked
    ("generator", torch.nn.LSTM(2, 2).state_dict(), 4),  # weight_ih_l0, ...
    ("teacher", torch.nn.MultiheadAttention(4, 2).state_dict(), 4),  # in_proj_weight, out_proj.weight
    ("net", _ddp_keys(_Batched()), 7),  # DistributedDataParallel's `module.` prefix
    ("weights", _compiled_keys(_Batched()), 7),  # torch.compile's `_orig_mod.` prefix
    ("model", _OnlyCache().state_dict(), 1),  # named a model by its key
    ("model_state_dict", _OnlyCache().state_dict(), 1),
    ("student_model", _OnlyCache().state_dict(), 1),
    ("model_ema", _OnlyCache().state_dict(), 1),
    ("model_state", _OnlyCache().state_dict(), 1),
    ("models", _OnlyCache().state_dict(), 1),
    ("teacher_net", _OnlyCache().state_dict(), 1),
])
def test_xc9_a_model_state_dict_is_still_the_model(key, state, tensors):
    manifest = checkpoint_manifest({key: state})
    assert manifest["components"]["model"]["keys"] == [key]
    assert manifest["components"]["model"]["tensors"] == tensors


def test_xc9_a_model_in_a_nested_or_listed_entry_is_still_the_model():
    model = torch.nn.Linear(2, 2)
    nested = checkpoint_manifest({"training": {"model": model.state_dict()}})
    assert nested["components"]["model"]["keys"] == ["training.model"]
    listed = checkpoint_manifest({"models": [model.state_dict(), model.state_dict()]})
    assert listed["components"]["model"]["count"] == 2


def test_xc9_an_empty_model_entry_is_still_not_the_model():
    assert "model" not in checkpoint_manifest({"model": {}})["components"]


# --- XC9: `grads_not_read` is a note to `first_divergence` -------------------------------------


def _run(run_id: str, *, note_on: bool = True, extra: dict | None = None) -> list[dict]:
    rows = [{"schema_version": 1, "run_id": run_id, "rank": 0, "step": step,
             "scalars": {"loss": 1.0 / (step + 1)}, "grad_norm": 0.5} for step in range(40)]
    if note_on:
        rows[0]["grads_not_read"] = {"w": "the gradient is on the meta device"}
    if extra:
        rows[0].update(extra)
    return rows


def test_xc9_grads_not_read_on_both_runs_is_not_a_series_not_compared():
    result = first_divergence(_run("a"), _run("b"))
    assert result["answer"] == "no_divergence"
    assert result["left_out"]["not_compared"] == []


def test_xc9_grads_not_read_on_one_run_only_is_not_a_series_not_compared():
    result = first_divergence(_run("a"), _run("b", note_on=False))
    assert result["answer"] == "no_divergence"
    assert result["left_out"]["not_compared"] == []


def test_xc9_a_key_that_is_not_known_is_still_listed_as_not_compared():
    result = first_divergence(_run("a", extra={"mystery": [1, 2]}), _run("b"))
    assert result["left_out"]["not_compared"] == ["mystery"]


# --------------------------------------------------------------------------------------------------
# Lane Z6 (wave SDK-22): the small fixes of OPEN_BUGS L23 in `sink.py`, `manifest.py` and `data.py`.
#
# - The model-state rule (`data._model_state`): what it gets wrong today, and the one part closed.
#
# Each test that fails on the base (89bef4e) says so in a "Fail before" line; the others pin
# behaviour that held already and must keep holding.
# --------------------------------------------------------------------------------------------------


# --- 3. The model-state rule ----------------------------------------------------------------
#
# The rule (`data._model_state`): a mapping of tensors is the model when its entry's name says
# so or one of its keys is a parameter path. Two misses in L23. The Rust twin
# (`server/src/detect/data.rs`) holds no copy of this rule: it reads the `components` the SDK
# wrote into the record, so a change here changes both engines' verdicts alike.

T = torch.zeros(2)


def test_z6_known_limit_a_custom_model_with_only_unusual_names_under_a_plain_key_is_not_the_model():
    """KNOWN LIMIT, not closed (today's behaviour, pinned). A model whose only parameters are
    registered at its top level under names no PyTorch module uses (`cls_token`, `pos_embed`),
    saved under a key that names no model (`generator`), is a mapping of tensors with nothing
    that tells it from a cache: it goes to `other`, and a resume from it reads the model as
    missing. Closing it from the dict alone would flip the pinned "a cache is not the model"
    cases (`state`, `dict`, `cache`); the way to close it is to compare the entry's keys with
    the live model's (`capture.py`, not this lane's file)."""

    class Generator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cls_token = torch.nn.Parameter(torch.zeros(1, 4))
            self.pos_embed = torch.nn.Parameter(torch.zeros(8, 4))

    for key in ("generator", "g", "backbone"):
        manifest = checkpoint_manifest({key: Generator().state_dict()})
        assert "model" not in manifest["components"], key
        assert manifest["other"] == [f"{key}.cls_token", f"{key}.pos_embed"]


@pytest.mark.parametrize("key, entries", [
    ("cache", {"layers.0.k": T, "layers.0.v": T}),  # dotted
    ("kv_cache", {"attn_weight": T}),  # a `_weight` suffix
    ("embedding_cache", {"emb_weight": T, "emb_bias": T}),
    ("cache", {"weight": T}),  # a PyTorch parameter name
    ("model_cache", {"blocks.0.weight": T}),  # the last word is `cache`
    ("cache_state_dict", {"layers.0.k": T}),  # `state_dict` set aside, as for a model's name
    ("caches", {"weight_ih_l0": T}),
])
def test_z6_a_cache_with_parameter_like_keys_is_not_the_model(key, entries):
    """Fail before: any dotted or `*_weight` key made a cache the model, though its name said it
    was a cache. Now an entry whose name's last word is `cache`/`caches` (once a trailing
    `state`/`states`/`dict` is set aside) is never the model, whatever its keys."""
    manifest = checkpoint_manifest({key: entries, "optimizer": {"state": {}, "param_groups": [{}]}})
    assert "model" not in manifest["components"]
    assert manifest["other"] == [f"{key}.{k}" for k in entries]


def test_z6_a_cache_beside_the_model_is_not_listed_with_it():
    """Fail before: the cache was listed as a second model key (`keys == ["model", "kv_cache"]`)."""
    manifest = checkpoint_manifest({"model": torch.nn.Linear(2, 2).state_dict(),
                                    "kv_cache": {"layers.0.k": T, "layers.0.v": T}})
    assert manifest["components"]["model"]["keys"] == ["model"]
    assert manifest["components"]["model"]["tensors"] == 2


def test_z6_a_resume_from_a_checkpoint_holding_only_a_dotted_cache_finds_the_model_missing():
    """Fail before: the cache stood in for the model, so a resume that restored no model said
    nothing about it."""
    from tensorquill import data_checks

    first = {"checkpoint": {"load": checkpoint_manifest({
        "kv_cache": {"layers.0.k": T, "layers.0.v": T},
        "optimizer": {"state": {0: {"step": 3}}, "param_groups": [{}]},
    })}}
    findings, _, checked = data_checks._state_findings(first, 3, 3, None, False, None, None)
    # Wave AB (STEP_AND_EVIDENCE_CONTRACT.md, section 4): not found is `not_identified`, not `missing`.
    assert checked and {"component": "model", "finding": "not_identified"} in findings


@pytest.mark.parametrize("key, entries", [
    ("buffers", {"layers.0.k": T}),
    ("stats", {"loss_weight": T}),
    ("history", {"grad_norm.mean": T}),
    ("model", {"cached_embedding": T}),  # stored under a model's name
])
def test_z6_known_limit_a_cache_under_a_name_that_is_not_cache_is_still_the_model(key, entries):
    """KNOWN LIMIT, not closed (today's behaviour, pinned). Only a name that says `cache` vetoes
    the key evidence; a mapping of non-parameter tensors under any other name with a dotted or
    `*_weight` key, or under a model's name, is still the model. Narrowing the dotted rule (a
    dotted key counting only when its last part is a parameter name) was not tried: it would
    close `layers.0.k` but miss a model whose every key is a custom name in a submodule
    (`blocks.0.scale`). `loss_weight` cannot be told from a custom `pos_weight` parameter by
    its name. (Real `torch.nn` modules have other keys that qualify, so neither change would
    flip the module sweep below; that is not measured.)"""
    assert checkpoint_manifest({key: entries})["components"]["model"]["keys"] == [key]


def _modules() -> list[tuple[str, torch.nn.Module]]:
    nn = torch.nn
    return [
        ("Linear", nn.Linear(2, 2)), ("Bilinear", nn.Bilinear(2, 2, 2)), ("Embedding", nn.Embedding(4, 2)),
        ("EmbeddingBag", nn.EmbeddingBag(4, 2)), ("Conv2d", nn.Conv2d(1, 1, 1)), ("LayerNorm", nn.LayerNorm(2)),
        ("GroupNorm", nn.GroupNorm(1, 2)), ("BatchNorm1d", nn.BatchNorm1d(2)), ("PReLU", nn.PReLU()),
        ("LSTM", nn.LSTM(2, 2)), ("GRU", nn.GRU(2, 2, bidirectional=True)), ("RNN", nn.RNN(2, 2)),
        ("MultiheadAttention", nn.MultiheadAttention(4, 2)),
        ("MultiheadAttention-kdim", nn.MultiheadAttention(4, 2, kdim=3, vdim=3)),
        ("TransformerEncoderLayer", nn.TransformerEncoderLayer(4, 2, dim_feedforward=8)),
        ("Sequential", nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2))),
    ]


@pytest.mark.parametrize("label, module", _modules(), ids=[label for label, _ in _modules()])
@pytest.mark.parametrize("key", ["generator", "teacher", "encoder", "model", "state"])
def test_z6_a_real_modules_state_dict_is_the_model_under_any_name_but_a_cache(label, module, key):
    """Held before too: the cache veto changes nothing for an entry not named a cache. Every
    module here is the model under a plain key by its keys alone."""
    state = module.state_dict()
    manifest = checkpoint_manifest({key: state})
    assert manifest["components"]["model"]["keys"] == [key], label
    assert manifest["components"]["model"]["tensors"] == len(state)


@pytest.mark.parametrize("label, module", _modules(), ids=[label for label, _ in _modules()])
def test_z6_a_real_modules_state_dict_under_a_cache_name_is_not_the_model(label, module):
    """Fail before (each module): a model's state dict saved under a name whose last word is
    `cache` was the model. This is the price of the veto, a call for the author: a checkpoint
    that keeps its model under `model_cache` now reads as missing its model."""
    assert "model" not in checkpoint_manifest({"model_cache": module.state_dict()})["components"], label
