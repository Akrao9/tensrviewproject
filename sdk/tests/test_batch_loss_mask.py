"""Tests for batch and loss-mask diagnostics (0.1.0 scope).

Covers:
1. Real Hugging Face `Trainer` (SFT-style causal LM with `ForCausalLMLoss`) across 2 accumulated
   microbatches:
   - Planted assistant-mask bug in mb 0 (real input tokens, 0 effective targets after causal
     shifting because only position 0 is non-`-100`) beside valid assistant targets in mb 1:
     identifies mb 0, preserves nonzero step total, retrieves batch ref + dataset revision when
     enabled, and exposes counts + incident via MCP.
   - Separate opt-in discipline: `batch_stats=False` (default) leaves Trainer untouched;
     `batch_stats=True, batch_refs=False` records counts without sample indices.
   - Valid long answer (short prompt, >98% supervised fraction): records fractions with zero
     incidents (no false alert).
   - Padding-only microbatch (`attention_mask` all zeros, `non_pad_tokens == 0`): records
     `padding_only_batches` without falsely firing `loss_mask_empty`.
2. Target counting conventions (`causal_lm_shifted`, `shift_labels`, `unshifted`, `loss_mask`),
   4D packed attention masks, dataset fingerprint extraction, and >16 microbatch truncation.
3. Strict coverage rules for `entire_update_empty` (single-rank complete vs incomplete microbatch
   coverage vs multi-rank partial/unjudged/complete cross-rank coverage).
4. Plain PyTorch `session.watch_loader(..., batch_stats=True, batch_refs=True)` with accumulation.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

import tensorquill
from tensorquill import evidence as ev
from tensorquill import mcp_server
from tensorquill.data import (
    MAX_MICROBATCHES_RECORDED,
    DataStep,
    batch_reference,
    batch_token_stats,
    dataset_info,
)
from tensorquill.evidence_all_ranks import combine_rank_evidence


# --- Helpers ----------------------------------------------------------------------------------


def _mcp_call(source: mcp_server.Source, tool: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
    reply = mcp_server.call_tool(source, 1, {"name": tool, "arguments": arguments})
    res = reply["result"]
    text = res["content"][0]["text"]
    return bool(res["isError"]), (text if res["isError"] else json.loads(text))


class _ListDataset(Dataset):
    def __init__(self, items: list[dict[str, torch.Tensor]], *, fingerprint: str = "fp-sft-001") -> None:
        self._items = items
        self._fingerprint = fingerprint
        self.info = SimpleNamespace(dataset_name="demo-sft", config_name="default", version="1.0.0")
        self.split = "train"

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._items[idx]


def _tiny_causal_lm():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.GPT2Config(
        vocab_size=64, n_positions=128, n_embd=32, n_layer=1, n_head=2, pad_token_id=0,
    )
    torch.manual_seed(0)
    return transformers.GPT2LMHeadModel(cfg)


def _run_trainer(
    tmp_path: Path,
    items: list[dict[str, torch.Tensor]],
    *,
    grad_accum: int = 2,
    batch_stats: bool = True,
    batch_refs: bool = True,
    dataset_revision: str | None = None,
    fingerprint: str = "fp-sft-rev1",
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    transformers = pytest.importorskip("transformers")
    from tensorquill.huggingface import TensorQuillCallback

    model = _tiny_causal_lm()
    ds = _ListDataset(items, fingerprint=fingerprint)
    capture_path = tmp_path / "trainer.jsonl"

    def collate(features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {k: torch.stack([f[k] for f in features]) for k in features[0]}

    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        learning_rate=1e-3,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=0,
    )
    cb_kwargs: dict[str, Any] = {
        "batch_stats": batch_stats,
        "batch_refs": batch_refs,
        "every": 1,
        "sink": tensorquill.JsonlSink(capture_path),
        "run_id": "sft-check",
        "heartbeat_seconds": None,
        "stack_seconds": None,
    }
    if dataset_revision is not None:
        cb_kwargs["dataset_revision"] = dataset_revision
    cb = TensorQuillCallback(**cb_kwargs)

    class _NoShuffleTrainer(transformers.Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(train_dataset or self.train_dataset)

    trainer = _NoShuffleTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collate,
        callbacks=[cb],
    )
    trainer.train()
    records = tensorquill.load_records(capture_path)
    evidence = tensorquill.build_evidence(records)
    return capture_path, records, evidence


# --- 1. Real Trainer / SFT-style end-to-end confidence tests ---------------------------------


def test_trainer_accumulated_step_catches_causal_shift_empty_mb0_with_valid_mb1_and_mcp_retrieval(tmp_path):
    """Real Trainer update with 2 accumulated microbatches:
    - mb 0: real input tokens (6), labels=[1, -100, -100, -100, -100, -100] -> 0 effective targets
      after causal shifting (position 0 is shifted out by ForCausalLMLoss!).
    - mb 1: real input tokens (6), labels=[-100, -100, 3, 4, 5, 6] -> 4 effective targets.
    TensorQuill must identify mb 0, preserve nonzero step total (4), not claim entire update empty,
    and retrieve the exact batch reference and dataset revision via MCP.
    """
    mb0 = {
        "input_ids": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "labels": torch.tensor([1, -100, -100, -100, -100, -100], dtype=torch.long),
    }
    mb1 = {
        "input_ids": torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "labels": torch.tensor([-100, -100, 12, 13, 14, 15], dtype=torch.long),
    }
    path, records, evidence = _run_trainer(
        tmp_path, [mb0, mb1], grad_accum=2, batch_stats=True, batch_refs=True, fingerprint="sft-fp-abc",
    )
    assert len(records) == 1
    data = records[0]["data"]
    assert data["batches"] == 2
    assert data["batches_counted"] == 2
    assert data["input_tokens"] == 12
    assert data["pad_tokens"] == 0
    assert data["non_pad_tokens"] == 12
    assert data["loss_tokens"] == 4
    assert data["min_loss_tokens"] == 0
    assert data["max_loss_tokens"] == 4
    assert data["zero_loss_batches"] == 1
    assert data["label_convention"] == "causal_lm_shifted"
    assert data["dataset_revision"] == "sft-fp-abc"
    assert data["dataset"]["name"] == "demo-sft"
    assert data["dataset"]["split"] == "train"
    assert len(data["microbatches"]) == 2
    assert data["microbatches"][0]["mb"] == 0
    assert data["microbatches"][0]["loss_tokens"] == 0
    assert data["microbatches"][0]["empty"] is True
    assert data["microbatches"][0]["ref"]["indices"] == [0]
    assert data["microbatches"][0]["ref"]["batch_index"] == 0
    assert data["microbatches"][1]["mb"] == 1
    assert data["microbatches"][1]["loss_tokens"] == 4
    assert data["microbatches"][1]["ref"]["indices"] == [1]

    # Detector identifies offending microbatch, rank, step, and nonzero step total.
    hits = [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]
    assert len(hits) == 1
    hit = hits[0]
    assert hit["step"] == 0
    assert hit["rank"] == 0
    assert hit["scope"] == "microbatch"
    assert hit["coverage_complete"] is True
    assert hit["all_microbatches_empty"] is False
    assert hit["entire_update_empty"] is False
    assert hit["step_loss_tokens"] == 4
    assert hit["zero_loss_batches"] == 1
    assert hit["dataset_revision"] == "sft-fp-abc"
    assert len(hit["microbatches"]) == 1
    assert hit["microbatches"][0]["mb"] == 0
    assert hit["microbatches"][0]["ref"]["indices"] == [0]

    # Retrievable through MCP: list_incidents, get_incident, and get_series.
    src = mcp_server.Source(path)
    err, listed = _mcp_call(src, "list_incidents", {})
    assert not err, listed
    lm_entry = next(i for i in listed["incidents"] if i["kind"] == "loss_mask_empty")
    assert lm_entry["where"]["microbatches"] == [0]
    assert lm_entry["where"]["dataset_revision"] == "sft-fp-abc"

    err, detail = _mcp_call(src, "get_incident", {"id": lm_entry["id"]})
    assert not err, detail
    assert detail["incident"]["microbatches"][0]["ref"]["indices"] == [0]
    assert detail["incident"]["step_loss_tokens"] == 4

    err, loss_series = _mcp_call(src, "get_series", {"name": "loss_tokens", "kind": "scalar"})
    assert not err, loss_series
    assert loss_series["values"]["value"] == [4]
    err, min_series = _mcp_call(src, "get_series", {"name": "min_loss_tokens", "kind": "scalar"})
    assert not err, min_series
    assert min_series["values"]["value"] == [0]
    err, z_series = _mcp_call(src, "get_series", {"name": "zero_loss_batches", "kind": "scalar"})
    assert not err, z_series
    assert z_series["values"]["value"] == [1]


def test_trainer_valid_long_answer_over_98_percent_raises_no_incident(tmp_path):
    """A short prompt (1 token) followed by a long valid answer (63 tokens) gives loss_frac > 0.98
    and must raise NO incident while still recording the supervised fraction for investigation."""
    seq = torch.arange(1, 65, dtype=torch.long) % 60 + 1
    labels = seq.clone()
    labels[0] = -100  # 1-token prompt; positions 1..63 are all valid assistant targets (63 / 64 = 0.984375)
    sample = {"input_ids": seq, "attention_mask": torch.ones(64, dtype=torch.long), "labels": labels}
    path, records, evidence = _run_trainer(tmp_path, [sample, sample], grad_accum=2, batch_stats=True, batch_refs=False)

    assert not [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]
    assert evidence["kind_checks"]["loss_mask_empty"]["value"] == "checked"
    data = records[0]["data"]
    assert data["loss_tokens"] == 126
    assert data["loss_frac"] == pytest.approx(126 / 128)
    assert data["min_loss_frac"] > 0.98
    # batch_refs=False must not store sample refs even when batch_stats=True.
    assert all("ref" not in mb for mb in data["microbatches"])

    src = mcp_server.Source(path)
    err, frac = _mcp_call(src, "get_series", {"name": "loss_frac", "kind": "scalar"})
    assert not err, frac
    assert frac["values"]["value"][0] > 0.98


def test_trainer_padding_only_microbatch_does_not_fire_loss_mask_empty(tmp_path):
    """A padding-only microbatch (`attention_mask` all zeros, `non_pad_tokens == 0`) has no real
    input tokens to supervise and must not falsely fire `loss_mask_empty`."""
    pad_only = {
        "input_ids": torch.zeros(6, dtype=torch.long),
        "attention_mask": torch.zeros(6, dtype=torch.long),
        "labels": torch.full((6,), -100, dtype=torch.long),
    }
    valid = {
        "input_ids": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "labels": torch.tensor([-100, -100, 3, 4, 5, 6], dtype=torch.long),
    }
    _, records, evidence = _run_trainer(tmp_path, [pad_only, valid], grad_accum=2, batch_stats=True, batch_refs=True)
    data = records[0]["data"]
    assert data["input_tokens"] == 12
    assert data["pad_tokens"] == 6
    assert data["non_pad_tokens"] == 6
    assert data["loss_tokens"] == 4
    assert data["zero_loss_batches"] == 0
    assert data["padding_only_batches"] == 1
    assert data["microbatches"][0]["padding_only"] is True
    assert "empty" not in data["microbatches"][0]
    assert not [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]


def test_trainer_callback_defaults_are_opt_in(tmp_path):
    """By default (`batch_stats=False, batch_refs=False`), TensorQuillCallback records no batch
    stats or sample references."""
    sample = {
        "input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long),
        "attention_mask": torch.ones(4, dtype=torch.long),
        "labels": torch.tensor([1, -100, -100, -100], dtype=torch.long),
    }
    _, records, evidence = _run_trainer(tmp_path, [sample, sample], grad_accum=2, batch_stats=False, batch_refs=False)
    assert "data" not in records[0]
    assert evidence["kind_checks"]["loss_mask_empty"]["value"] == "not_configured"


# --- 2. Target alignment conventions, 4D masks, dataset info, and truncation ------------------


def test_batch_token_stats_respects_loss_conventions_and_4d_masks():
    # Causal LM shifted: position 0 non-(-100) only -> 0 effective targets.
    b_causal = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[1, -100, -100, -100]]),
    }
    s_shifted = batch_token_stats(b_causal, shift_labels=True)
    assert s_shifted["loss_tokens"] == 0 and s_shifted["empty"] is True and s_shifted["convention"] == "causal_lm_shifted"
    # Same batch under unshifted convention (e.g. encoder-decoder / MLM): position 0 counts!
    s_unshifted = batch_token_stats(b_causal, shift_labels=False)
    assert s_unshifted["loss_tokens"] == 1 and s_unshifted["empty"] is False and s_unshifted["convention"] == "unshifted"

    # Pre-shifted `shift_labels` (padding-free collator): counted directly without shifting again.
    b_preshift = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "shift_labels": torch.tensor([[2, -100, -100, -100]]),
    }
    s_pre = batch_token_stats(b_preshift, shift_labels=True)
    assert s_pre["loss_tokens"] == 1 and s_pre["convention"] == "shift_labels" and "pad_tokens" not in s_pre

    # Explicit `loss_mask` (Megatron-LM / torchtune): counted unshifted.
    b_mask = {
        "tokens": torch.tensor([[1, 2, 3, 4]]),
        "loss_mask": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    }
    s_mask = batch_token_stats(b_mask, shift_labels=True)
    assert s_mask["loss_tokens"] == 1 and s_mask["convention"] == "loss_mask" and s_mask["input_tokens"] == 4

    # 4D block-diagonal packed mask must NOT be miscounted as padding zeros!
    b_4d = {
        "input_ids": torch.tensor([[1, 2, 3, 0]]),
        "attention_mask": torch.tril(torch.ones(1, 1, 4, 4)),
        "labels": torch.tensor([[-100, 2, 3, -100]]),
    }
    s_4d_nopad = batch_token_stats(b_4d, shift_labels=True)
    assert "pad_tokens" not in s_4d_nopad and s_4d_nopad["loss_tokens"] == 2
    s_4d_padid = batch_token_stats(b_4d, shift_labels=True, pad_token_id=0)
    assert s_4d_padid["pad_tokens"] == 1 and s_4d_padid["non_pad_tokens"] == 3


def test_dataset_info_unwraps_subset_and_preserves_explicit_override():
    base = _ListDataset([], fingerprint="hf-fp-999")
    sub = Subset(base, [])
    info = dataset_info(sub)
    assert info == {"revision": "hf-fp-999", "name": "demo-sft", "config": "default", "split": "train"}
    over = dataset_info(sub, revision="explicit-rev", name="custom-ds")
    assert over["revision"] == "explicit-rev" and over["name"] == "custom-ds"


def test_many_healthy_microbatches_never_evict_an_empty_microbatch():
    step = DataStep()
    healthy = {"input_tokens": 8, "pad_tokens": 0, "non_pad_tokens": 8, "loss_tokens": 4,
               "loss_frac": 0.5, "convention": "causal_lm_shifted", "padding_only": False, "empty": False}
    empty = {"input_tokens": 8, "pad_tokens": 0, "non_pad_tokens": 8, "loss_tokens": 0,
             "loss_frac": 0.0, "convention": "causal_lm_shifted", "padding_only": False, "empty": True}
    for i in range(MAX_MICROBATCHES_RECORDED + 4):
        is_bad = (i == MAX_MICROBATCHES_RECORDED + 2)
        step.add([i], {}, token_stats=empty if is_bad else healthy, batch_ref=batch_reference([i], batch_index=i))
    rec = step.record()
    assert rec["batches"] == MAX_MICROBATCHES_RECORDED + 4
    assert rec["zero_loss_batches"] == 1
    assert rec["microbatches_truncated"] == MAX_MICROBATCHES_RECORDED + 4
    kept_empty = [m for m in rec["microbatches"] if m.get("empty")]
    assert len(kept_empty) == 1
    assert kept_empty[0]["mb"] == MAX_MICROBATCHES_RECORDED + 2
    assert kept_empty[0]["ref"]["indices"] == [MAX_MICROBATCHES_RECORDED + 2]


# --- 3. Coverage discipline for `entire_update_empty` -----------------------------------------


def _make_step_record(
    *, step: int = 0, rank: int = 0, batches: int = 2, batches_counted: int = 2,
    zero_loss_batches: int = 2, loss_tokens: int = 0, world_size: int | None = 1,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "batches": batches, "batches_counted": batches_counted,
        "input_tokens": 8 * batches, "pad_tokens": 0, "non_pad_tokens": 8 * batches,
        "loss_tokens": loss_tokens, "min_loss_tokens": 0 if zero_loss_batches else 4,
        "max_loss_tokens": 0 if loss_tokens == 0 else 4,
        "zero_loss_batches": zero_loss_batches,
        "label_convention": "causal_lm_shifted",
        "microbatches": [
            {"mb": 0, "input_tokens": 8, "pad_tokens": 0, "non_pad_tokens": 8, "loss_tokens": 0, "empty": True}
        ] if zero_loss_batches else [
            {"mb": 0, "input_tokens": 8, "pad_tokens": 0, "non_pad_tokens": 8, "loss_tokens": 4}
        ],
    }
    if world_size is not None:
        data["world_size"] = world_size
    return {"run_id": "cov", "rank": rank, "attempt": 1, "step": step, "ts": float(step), "data": data}


def test_entire_update_empty_requires_complete_microbatch_and_rank_coverage():
    # Single-rank with complete microbatch coverage -> entire_update_empty True.
    ev_full = tensorquill.build_evidence([_make_step_record(batches=2, batches_counted=2, zero_loss_batches=2, loss_tokens=0, world_size=1)])
    inc = ev_full["incidents"][0]
    assert inc["kind"] == "loss_mask_empty"
    assert inc["coverage_complete"] is True
    assert inc["all_microbatches_empty"] is True
    assert inc["entire_update_empty"] is True
    assert inc["scope"] == "update"

    # Incomplete microbatch coverage (batches=2, batches_counted=1) -> entire_update_empty False!
    ev_partial = tensorquill.build_evidence([_make_step_record(batches=2, batches_counted=1, zero_loss_batches=1, loss_tokens=0, world_size=1)])
    inc_p = ev_partial["incidents"][0]
    assert inc_p["coverage_complete"] is False
    assert inc_p["all_microbatches_empty"] is False
    assert inc_p["entire_update_empty"] is False
    assert inc_p["scope"] == "microbatch"

    # Multi-rank (world_size=2): a single rank's report NEVER claims entire_update_empty!
    r0 = tensorquill.build_evidence([_make_step_record(rank=0, batches=2, batches_counted=2, zero_loss_batches=2, loss_tokens=0, world_size=2)])
    assert r0["incidents"][0]["all_microbatches_empty"] is True
    assert r0["incidents"][0]["entire_update_empty"] is False
    assert r0["incidents"][0]["scope"] == "rank_step"

    # All-ranks with rank 1 unjudged -> still NOT entire_update_empty!
    comb_missing = combine_rank_evidence({0: r0}, unknown_ranks={1: "not judged"})
    assert comb_missing["incident_groups"][0]["incident"]["entire_update_empty"] is False

    # All-ranks with rank 1 healthy -> NOT entire_update_empty!
    r1_ok = tensorquill.build_evidence([_make_step_record(rank=1, batches=2, batches_counted=2, zero_loss_batches=0, loss_tokens=8, world_size=2)])
    comb_mixed = combine_rank_evidence({0: r0, 1: r1_ok})
    assert comb_mixed["incident_groups"][0]["incident"]["entire_update_empty"] is False

    # All-ranks with BOTH ranks judged, complete microbatch coverage, and all empty -> promoted to entire_update_empty!
    r1_empty = tensorquill.build_evidence([_make_step_record(rank=1, batches=2, batches_counted=2, zero_loss_batches=2, loss_tokens=0, world_size=2)])
    comb_both = combine_rank_evidence({0: r0, 1: r1_empty})
    grp_inc = comb_both["incident_groups"][0]["incident"]
    assert grp_inc["entire_update_empty"] is True
    assert grp_inc["scope"] == "update"
    assert grp_inc["ranks_covered"] == 2


# --- 4. Plain PyTorch `session.watch_loader` with accumulation --------------------------------


def test_watch_loader_records_microbatch_stats_and_refs_without_hiding_bad_microbatch(tmp_path):
    items = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long),
            "attention_mask": torch.ones(4, dtype=torch.long),
            "labels": torch.tensor([1, -100, -100, -100], dtype=torch.long),  # 0 effective targets after shift
        },
        {
            "input_ids": torch.tensor([5, 6, 7, 8], dtype=torch.long),
            "attention_mask": torch.ones(4, dtype=torch.long),
            "labels": torch.tensor([-100, 6, 7, 8], dtype=torch.long),  # 3 effective targets after shift
        },
    ]
    loader = DataLoader(_ListDataset(items, fingerprint="plain-ds-v1"), batch_size=1, shuffle=False)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    path = tmp_path / "plain.jsonl"

    with tensorquill.init(
        model, run_id="plain-lm", every=1, sink=tensorquill.JsonlSink(path),
        heartbeat_seconds=None, stack_seconds=None,
    ) as session:
        watched = session.watch_loader(loader, batch_stats=True, batch_refs=True)
        opt.zero_grad()
        for batch in watched:
            loss = model(batch["input_ids"].float()).pow(2).mean()
            loss.backward()
        opt.step()

    records = tensorquill.load_records(path)
    assert len(records) == 1
    assert records[0]["data"]["dataset_revision"] == "plain-ds-v1"
    assert records[0]["data"]["loss_tokens"] == 3
    assert records[0]["data"]["zero_loss_batches"] == 1
    assert records[0]["data"]["microbatches"][0]["ref"]["indices"] == [0]
    evidence = tensorquill.build_evidence(records)
    hits = [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]
    assert len(hits) == 1 and hits[0]["microbatches"][0]["mb"] == 0 and hits[0]["step_loss_tokens"] == 3


def test_trainer_llama_multi_step_accumulation_attributes_exact_step_and_sample_ref(tmp_path):
    """Real LlamaForCausalLM (loss_type='ForCausalLM', _loss_shifts_labels=True, num_items_in_batch
    scaling) across 2 optimizer steps (4 microbatches): step 0 has 2 valid microbatches [0], [1];
    step 1 has empty mb 0 ([2]) followed by valid mb 1 ([3]). Verifies exact step & ref attribution
    across accumulated and prefetched steps."""
    transformers = pytest.importorskip("transformers")
    from tensorquill.huggingface import TensorQuillCallback

    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, pad_token_id=0,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg)
    good = lambda base: {
        "input_ids": torch.tensor([base, base + 1, base + 2, base + 3, base + 4, base + 5], dtype=torch.long),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "labels": torch.tensor([-100, -100, base + 2, base + 3, base + 4, base + 5], dtype=torch.long),
    }
    bad = {
        "input_ids": torch.tensor([20, 21, 22, 23, 24, 25], dtype=torch.long),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "labels": torch.tensor([20, -100, -100, -100, -100, -100], dtype=torch.long),
    }
    ds = _ListDataset([good(1), good(10), bad, good(30)], fingerprint="llama-sft-v3")
    capture_path = tmp_path / "llama.jsonl"

    def collate(features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {k: torch.stack([f[k] for f in features]) for k in features[0]}

    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"), max_steps=2, per_device_train_batch_size=1,
        gradient_accumulation_steps=2, learning_rate=1e-3, logging_steps=1, save_strategy="no",
        report_to="none", use_cpu=True, dataloader_num_workers=0, remove_unused_columns=False, seed=0,
    )
    cb = TensorQuillCallback(
        batch_stats=True, batch_refs=True, every=1, sink=tensorquill.JsonlSink(capture_path),
        run_id="llama-sft", heartbeat_seconds=None, stack_seconds=None,
    )

    class _NoShuffleTrainer(transformers.Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(train_dataset or self.train_dataset)

    trainer = _NoShuffleTrainer(model=model, args=args, train_dataset=ds, data_collator=collate, callbacks=[cb])
    assert trainer._loss_shifts_labels is True
    trainer.train()

    records = tensorquill.load_records(capture_path)
    assert len(records) == 2
    assert records[0]["data"]["loss_tokens"] == 8 and records[0]["data"]["zero_loss_batches"] == 0
    assert [m["ref"]["indices"] for m in records[0]["data"]["microbatches"]] == [[0], [1]]
    assert records[1]["data"]["loss_tokens"] == 4 and records[1]["data"]["zero_loss_batches"] == 1
    assert [m["ref"]["indices"] for m in records[1]["data"]["microbatches"]] == [[2], [3]]

    evidence = tensorquill.build_evidence(records)
    hits = [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]
    assert len(hits) == 1
    assert hits[0]["step"] == 1
    assert hits[0]["microbatches"][0]["mb"] == 0
    assert hits[0]["microbatches"][0]["ref"]["indices"] == [2]
    assert hits[0]["step_loss_tokens"] == 4
    assert hits[0]["entire_update_empty"] is False
    assert hits[0]["dataset_revision"] == "llama-sft-v3"
