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
    from tensorquill.integrations.huggingface import TensorQuillCallback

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

    err, loss_series = _mcp_call(src, "get_series", {"name": "loss_tokens", "kind": "data"})
    assert not err, loss_series
    assert loss_series["values"]["value"] == [4]
    err, min_series = _mcp_call(src, "get_series", {"name": "min_loss_tokens", "kind": "data"})
    assert not err, min_series
    assert min_series["values"]["value"] == [0]
    err, z_series = _mcp_call(src, "get_series", {"name": "zero_loss_batches", "kind": "data"})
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
    err, frac = _mcp_call(src, "get_series", {"name": "loss_frac", "kind": "data"})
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
    from tensorquill.integrations.huggingface import TensorQuillCallback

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


# --- 6. Min/max loss_frac reference retention past 16 microbatches ----------------------------


def test_retention_past_max_microbatches_preserves_min_max_loss_frac_and_empty_refs():
    # User repro: 18 microbatches where mb 16 has the highest loss_frac (0.875) and
    # mb 17 has the lowest loss_frac (0.125). Both extrema and their refs must be kept.
    step = DataStep()
    for i in range(18):
        if i == 16:
            loss = 7  # 0.875
        elif i == 17:
            loss = 1  # 0.125
        else:
            loss = 4  # 0.5
        stats = {
            "input_tokens": 8, "pad_tokens": 0, "non_pad_tokens": 8, "loss_tokens": loss,
            "loss_frac": loss / 8, "convention": "causal_lm_shifted", "padding_only": False, "empty": False,
        }
        step.add([i], {}, token_stats=stats, batch_ref=batch_reference([i], batch_index=i))

    rec = step.record()
    assert rec["batches"] == 18
    assert rec["microbatches_truncated"] == 18
    assert rec["min_loss_frac"] == pytest.approx(0.125)
    assert rec["max_loss_frac"] == pytest.approx(0.875)
    mbs = rec["microbatches"]
    assert len(mbs) == MAX_MICROBATCHES_RECORDED
    assert [m["mb"] for m in mbs] == sorted(m["mb"] for m in mbs)
    by_mb = {m["mb"]: m for m in mbs}
    assert 17 in by_mb and by_mb[17]["loss_frac"] == pytest.approx(0.125) and by_mb[17]["ref"]["indices"] == [17]
    assert 16 in by_mb and by_mb[16]["loss_frac"] == pytest.approx(0.875) and by_mb[16]["ref"]["indices"] == [16]

    # Combined: empty microbatch at mb 19 + max_loss_frac at mb 18 -> both kept with refs.
    step2 = DataStep()
    for i in range(20):
        if i == 18:
            loss, empty = 19, False
        elif i == 19:
            loss, empty = 0, True
        else:
            loss, empty = 10, False
        stats = {
            "input_tokens": 20, "pad_tokens": 0, "non_pad_tokens": 20, "loss_tokens": loss,
            "loss_frac": loss / 20, "convention": "causal_lm_shifted", "padding_only": False, "empty": empty,
        }
        step2.add([i], {}, token_stats=stats, batch_ref=batch_reference([i], batch_index=i))

    rec2 = step2.record()
    assert len(rec2["microbatches"]) == MAX_MICROBATCHES_RECORDED
    by_mb2 = {m["mb"]: m for m in rec2["microbatches"]}
    assert 19 in by_mb2 and by_mb2[19]["empty"] is True and by_mb2[19]["ref"]["indices"] == [19]
    assert 18 in by_mb2 and by_mb2[18]["loss_frac"] == pytest.approx(0.95) and by_mb2[18]["ref"]["indices"] == [18]


# --- 7. Zero-sync deferred batch token counting (blocking & pinned flush) ---------------------


def test_batch_token_stats_defers_non_cpu_meta_tensors_without_calling_item():
    """On any non-CPU device (demonstrated with `meta`, where `.item()` raises immediately),
    `defer_device=True` returns 0-d `int64` device tensors without touching host memory."""
    meta_batch = {
        "input_ids": torch.empty((2, 6), dtype=torch.long, device="meta"),
        "attention_mask": torch.empty((2, 6), dtype=torch.long, device="meta"),
        "labels": torch.empty((2, 6), dtype=torch.long, device="meta"),
    }
    stats = batch_token_stats(meta_batch, shift_labels=True, defer_device=True)
    assert stats is not None and stats["deferred"] is True
    assert stats["input_tokens"] == 12
    assert isinstance(stats["pad_tokens"], torch.Tensor) and stats["pad_tokens"].device.type == "meta"
    assert stats["pad_tokens"].dtype == torch.int64 and stats["pad_tokens"].ndim == 0
    assert isinstance(stats["loss_tokens"], torch.Tensor) and stats["loss_tokens"].device.type == "meta"
    assert stats["loss_tokens"].dtype == torch.int64 and stats["loss_tokens"].ndim == 0
    assert stats["convention"] == "causal_lm_shifted"


def test_trainer_batch_watch_defers_non_cpu_batches_on_both_paths():
    """Both `_on_batch_samples` and the `_on_training_step` fallback defer non-CPU batches
    without calling `.item()` (verified with `meta` tensors that crash on `.item()`)."""
    pytest.importorskip("transformers")
    from tensorquill.integrations.huggingface import _TrainerBatchWatch

    recorded: list[dict[str, Any]] = []

    class _FakeSession:
        def data(self, indices=None, **kwargs):
            recorded.append({"indices": indices, **kwargs})

    watch = _TrainerBatchWatch(
        _FakeSession(),
        SimpleNamespace(),
        train_dataloader=None,
        model=None,
        batch_stats=True,
        batch_refs=True,
        shift_labels=True,
        ignore_index=-100,
        pad_token_id=0,
        dataset_revision=None,
        dataset_name=None,
        ids=None,
    )
    meta_batch_1 = {
        "input_ids": torch.empty((1, 4), dtype=torch.long, device="meta"),
        "attention_mask": torch.empty((1, 4), dtype=torch.long, device="meta"),
        "labels": torch.empty((1, 4), dtype=torch.long, device="meta"),
    }
    watch._on_batch_samples([meta_batch_1])
    watch._on_training_step(meta_batch_1)

    # Fallback path: batch arrives directly at training_step without get_batch_samples.
    meta_batch_2 = {
        "input_ids": torch.empty((1, 4), dtype=torch.long, device="meta"),
        "labels": torch.empty((1, 4), dtype=torch.long, device="meta"),
    }
    watch._on_training_step(meta_batch_2)

    assert len(recorded) == 2
    for call in recorded:
        ts = call["token_stats"]
        assert ts is not None and ts["deferred"] is True
        assert isinstance(ts["loss_tokens"], torch.Tensor) and ts["loss_tokens"].device.type == "meta"


def test_session_data_defers_non_cpu_batch_tensors():
    """Direct `Session.data(batch=...)` and `Session.data(loss_tokens=...)` defer non-CPU tensors."""
    meta_batch_1 = {
        "input_ids": torch.empty((1, 4), dtype=torch.long, device="meta"),
        "attention_mask": torch.empty((1, 4), dtype=torch.long, device="meta"),
        "labels": torch.empty((1, 4), dtype=torch.long, device="meta"),
    }
    model = torch.nn.Linear(2, 2)
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=4, heartbeat_seconds=None, stack_seconds=None)
    try:
        session.data([0], batch=meta_batch_1, batch_ref=True)
        session.data([1], input_tokens=8, loss_tokens=torch.empty((), dtype=torch.long, device="meta"))
        assert session._data_step is not None and session._data_step.has_deferred()
        deferred = session._data_step.deferred_tensors()
        assert len(deferred) == 3  # mb0 pad_tokens, mb0 loss_tokens, mb1 loss_tokens
        assert all(t.device.type == "meta" and t.dtype == torch.int64 for _, _, t in deferred)
        # Clear before close since meta tensors have no backing storage to transfer to CPU.
        session._data_step = None
    finally:
        session.close()


def test_deferred_batch_token_stats_no_sync_during_step_and_materializes_on_flush():
    """Deferred token stats do zero tensor host reads during `session.data()` and `opt.step()`
    on non-flush steps, then materialize exact counts on blocking flush / close."""
    import threading

    read_names = ("item", "tolist", "cpu", "numpy", "__float__", "__int__", "__bool__")
    saved = {name: getattr(torch.Tensor, name) for name in read_names}
    step_reads: list[str] = []
    recording = False
    here = threading.get_ident()

    def _wrap(name):
        real = saved[name]

        def wrapped(self, *args, **kwargs):
            if recording and threading.get_ident() == here:
                step_reads.append(name)
            return real(self, *args, **kwargs)

        return wrapped

    bad_batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[1, -100, -100, -100]]),
    }
    good_batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0]]),
        "labels": torch.tensor([[-100, 2, 3, -100]]),
    }

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=4, heartbeat_seconds=None, stack_seconds=None)

    for name in read_names:
        setattr(torch.Tensor, name, _wrap(name))
    try:
        # Steps 0, 1, 2 do not fill the ring (every=4): zero tensor host reads permitted!
        recording = True
        for step_idx in range(3):
            opt.zero_grad()
            for mb_idx, batch in enumerate((bad_batch if step_idx == 1 else good_batch, good_batch)):
                stats = batch_token_stats(batch, shift_labels=True, defer_device="always")
                session.data(
                    [step_idx * 2 + mb_idx],
                    token_stats=stats,
                    batch_ref=True,
                    batch_index=step_idx * 2 + mb_idx,
                )
            model(torch.randn(2, 4)).pow(2).mean().backward()
            opt.step()
        recording = False
        session.close()
    finally:
        for name, real in saved.items():
            setattr(torch.Tensor, name, real)

    assert step_reads == [], f"unexpected host tensor reads during non-flush steps: {step_reads}"
    records = [r for r in sink.records if "step" in r]
    assert len(records) == 3
    assert records[0]["data"]["loss_tokens"] == 4 and records[0]["data"]["pad_tokens"] == 2
    assert records[0]["data"]["zero_loss_batches"] == 0
    assert records[1]["data"]["loss_tokens"] == 2 and records[1]["data"]["pad_tokens"] == 1
    assert records[1]["data"]["zero_loss_batches"] == 1
    assert records[1]["data"]["microbatches"][0]["empty"] is True
    assert records[1]["data"]["microbatches"][0]["ref"]["indices"] == [2]

    ev = tensorquill.build_evidence(records)
    hits = [i for i in ev["incidents"] if i["kind"] == "loss_mask_empty"]
    assert len(hits) == 1 and hits[0]["step"] == 1 and hits[0]["microbatches"][0]["ref"]["indices"] == [2]


def test_deferred_batch_token_stats_zero_training_thread_reads_on_pinned_flush(monkeypatch):
    """On `pinned_flush=True`, deferred token stats perform ZERO tensor host reads on the
    training thread across steps, ring flushes (including `hold_newest`), AND `close()`;
    the writer thread settles them and writes identical records to the blocking path."""
    import threading
    from tensorquill import capture

    class _FakeEvent:
        def __init__(self, staging: torch.Tensor, host: torch.Tensor, training_tid: int) -> None:
            self.staging, self.host, self.training_tid = staging, host, training_tid

        def synchronize(self) -> None:
            assert threading.get_ident() != self.training_tid
            self.host[: self.staging.numel()].copy_(self.staging)

    class _FakeCopier:
        def __init__(self, training_tid: int) -> None:
            self.training_tid = training_tid

        def buffer(self, nbytes: int) -> torch.Tensor:
            return torch.full((nbytes,), 0xFF, dtype=torch.uint8)

        def copy(self, staging: torch.Tensor, host: torch.Tensor) -> _FakeEvent:
            return _FakeEvent(staging, host, self.training_tid)

    read_names = ("item", "tolist", "cpu", "numpy", "__float__", "__int__", "__bool__")
    saved = {name: getattr(torch.Tensor, name) for name in read_names}
    training_reads: list[str] = []
    here = threading.get_ident()

    def _run(pinned: bool) -> list[dict[str, Any]]:
        if pinned:
            monkeypatch.setattr(capture, "_pinned_backend", lambda device: _FakeCopier(here))
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(
            model, sink=sink, every=2, pinned_flush=pinned, heartbeat_seconds=None, stack_seconds=None
        )
        bad_batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "labels": torch.tensor([[1, -100, -100, -100]]),
        }
        good_batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0]]),
            "labels": torch.tensor([[-100, 2, 3, -100]]),
        }
        training_reads.clear()
        for name in read_names:
            real = saved[name]

            def _wrapped(self, *args, _name=name, _real=real, **kwargs):
                if threading.get_ident() == here:
                    training_reads.append(_name)
                return _real(self, *args, **kwargs)

            setattr(torch.Tensor, name, _wrapped)
        try:
            for step_idx in range(5):
                opt.zero_grad()
                for mb_idx, batch in enumerate((bad_batch if step_idx == 2 else good_batch, good_batch)):
                    stats = batch_token_stats(batch, shift_labels=True, defer_device="always")
                    session.data(
                        [step_idx * 2 + mb_idx],
                        token_stats=stats,
                        batch_ref=True,
                        batch_index=step_idx * 2 + mb_idx,
                    )
                model(torch.randn(2, 4)).pow(2).mean().backward()
                opt.step()
            session.close()
        finally:
            for name, real in saved.items():
                setattr(torch.Tensor, name, real)
        return [r["data"] for r in sink.records if "step" in r]

    blocking_data = _run(pinned=False)
    assert training_reads  # blocking path reads on the training thread at flush
    pinned_data = _run(pinned=True)
    assert training_reads == [], f"training thread performed host reads on pinned path: {training_reads}"
    assert pinned_data == blocking_data
    assert len(pinned_data) == 5
    assert pinned_data[2]["zero_loss_batches"] == 1
    assert pinned_data[2]["microbatches"][0]["ref"]["indices"] == [4]


# --- 8. Real TRL SFTTrainer & DataCollatorForLanguageModeling validation on CPU ---------------


def test_real_trl_sft_trainer_detects_shifted_empty_microbatch_long_answer_and_padding_only(tmp_path):
    """End-to-end validation through TRL's real `SFTTrainer`, `SFTConfig`, `DataCollatorForLanguageModeling`,
    and Hugging Face `datasets.Dataset` on CPU:
    1. Accumulated update (2 microbatches, padded via `pad_to_multiple_of=8`): mb 0 has real tokens
       with 0 effective targets after causal shift, mb 1 has 4 valid targets -> identifies mb 0,
       preserves nonzero step total (4), captures real Dataset fingerprint, retrieves exact batch ref.
    2. Valid long assistant answer (`prompt`/`completion` + `completion_only_loss=True`, >95% loss_frac)
       -> zero false `loss_mask_empty` incidents.
    3. Padding-only microbatch (`attention_mask` all zeros) -> zero false `loss_mask_empty` incidents.
    """
    trl = pytest.importorskip("trl")
    datasets = pytest.importorskip("datasets")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    vocab = {"<pad>": 0, "<eos>": 1, "q": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    hf_tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")

    def _tiny_model():
        torch.manual_seed(0)
        return transformers.GPT2LMHeadModel(
            transformers.GPT2Config(
                vocab_size=len(vocab), n_positions=64, n_embd=16, n_layer=1, n_head=2,
                pad_token_id=0, bos_token_id=1, eos_token_id=1,
            )
        )

    # Case 1: Real TRL DataCollatorForLanguageModeling with pad_to_multiple_of=8 + 2 accumulated mbs.
    ds_bug = datasets.Dataset.from_dict({
        "input_ids": [[2, 3, 4], [2, 3, 4, 5, 3]],
        "labels": [[2, -100, -100], [-100, 3, 4, 5, 3]],
    })
    sink_bug = tensorquill.MemorySink()
    cfg_bug = trl.SFTConfig(
        output_dir=str(tmp_path / "trl_bug"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=1,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        shuffle_dataset=False,
        pad_to_multiple_of=8,
    )
    cb_bug = TensorQuillCallback(
        sink=sink_bug, every=1, batch_stats=True, batch_refs=True,
        run_id="trl-sft-bug", heartbeat_seconds=None, stack_seconds=None,
    )
    trl.SFTTrainer(
        model=_tiny_model(), args=cfg_bug, train_dataset=ds_bug, processing_class=hf_tok, callbacks=[cb_bug]
    ).train()

    recs_bug = [r for r in sink_bug.records if "step" in r]
    assert len(recs_bug) == 1
    data_bug = recs_bug[0]["data"]
    assert data_bug["batches"] == 2 and data_bug["batches_counted"] == 2
    assert data_bug["input_tokens"] == 16 and data_bug["pad_tokens"] == 8 and data_bug["non_pad_tokens"] == 8
    assert data_bug["loss_tokens"] == 4 and data_bug["zero_loss_batches"] == 1
    assert data_bug["label_convention"] == "causal_lm_shifted"
    assert isinstance(data_bug.get("dataset_revision"), str) and len(data_bug["dataset_revision"]) > 0
    assert data_bug["microbatches"][0]["mb"] == 0 and data_bug["microbatches"][0]["empty"] is True
    assert data_bug["microbatches"][0]["ref"]["indices"] == [0]
    assert data_bug["microbatches"][1]["mb"] == 1 and data_bug["microbatches"][1]["loss_tokens"] == 4

    ev_bug = tensorquill.build_evidence(sink_bug.records)
    hits_bug = [i for i in ev_bug["incidents"] if i["kind"] == "loss_mask_empty"]
    assert len(hits_bug) == 1
    assert hits_bug[0]["scope"] == "microbatch"
    assert hits_bug[0]["entire_update_empty"] is False
    assert hits_bug[0]["step_loss_tokens"] == 4
    assert hits_bug[0]["microbatches"][0]["mb"] == 0
    assert hits_bug[0]["microbatches"][0]["ref"]["indices"] == [0]

    # Case 2: Valid long answer via real TRL prompt/completion + completion_only_loss=True (>95% loss_frac).
    long_ans = " ".join(["a", "b", "c", "d", "e"] * 8)
    ds_long = datasets.Dataset.from_dict({"prompt": ["q", "q"], "completion": [long_ans, long_ans]})
    sink_long = tensorquill.MemorySink()
    cfg_long = trl.SFTConfig(
        output_dir=str(tmp_path / "trl_long"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=1,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        shuffle_dataset=False,
        completion_only_loss=True,
    )
    cb_long = TensorQuillCallback(
        sink=sink_long, every=1, batch_stats=True, batch_refs=True,
        run_id="trl-sft-long", heartbeat_seconds=None, stack_seconds=None,
    )
    trl.SFTTrainer(
        model=_tiny_model(), args=cfg_long, train_dataset=ds_long, processing_class=hf_tok, callbacks=[cb_long]
    ).train()

    recs_long = [r for r in sink_long.records if "step" in r]
    assert len(recs_long) == 1
    assert recs_long[0]["data"]["loss_frac"] > 0.95
    assert recs_long[0]["data"]["zero_loss_batches"] == 0
    ev_long = tensorquill.build_evidence(sink_long.records)
    assert [i for i in ev_long["incidents"] if i["kind"] == "loss_mask_empty"] == []

    # Case 3: Padding-only microbatch through real TRL SFTTrainer -> zero false alerts.
    ds_pad = datasets.Dataset.from_dict({
        "input_ids": [[0, 0, 0, 0], [2, 3, 4, 5]],
        "attention_mask": [[0, 0, 0, 0], [1, 1, 1, 1]],
        "labels": [[-100, -100, -100, -100], [-100, 3, 4, 5]],
    })
    sink_pad = tensorquill.MemorySink()
    cfg_pad = trl.SFTConfig(
        output_dir=str(tmp_path / "trl_pad"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=1,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        shuffle_dataset=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    cb_pad = TensorQuillCallback(
        sink=sink_pad, every=1, batch_stats=True, batch_refs=True,
        run_id="trl-sft-pad", heartbeat_seconds=None, stack_seconds=None,
    )
    trl.SFTTrainer(
        model=_tiny_model(),
        args=cfg_pad,
        train_dataset=ds_pad,
        processing_class=hf_tok,
        data_collator=transformers.default_data_collator,
        callbacks=[cb_pad],
    ).train()

    recs_pad = [r for r in sink_pad.records if "step" in r]
    assert len(recs_pad) == 1
    assert recs_pad[0]["data"]["padding_only_batches"] == 1
    assert recs_pad[0]["data"]["zero_loss_batches"] == 0
    assert recs_pad[0]["data"]["loss_tokens"] == 3
    ev_pad = tensorquill.build_evidence(sink_pad.records)
    assert [i for i in ev_pad["incidents"] if i["kind"] == "loss_mask_empty"] == []


# --- 9. Regression tests for the seven batch-diagnostics review bugs --------------------------


def test_bug1_trainer_mid_epoch_checkpoint_resume_records_exact_epoch_batch_index_and_sample_ids(tmp_path):
    """Bug 1: After a mid-epoch checkpoint resume (Trainer stops after sample 0 of epoch 1 and
    resumes to consume samples 1 and 2 in epoch 1, then samples 0..2 in epoch 2), recorded
    `epoch`, `batch_index`, and sample `indices` must match what actually entered `training_step`."""
    transformers = pytest.importorskip("transformers")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    # 3 distinct samples: tag token 0 with (10 + idx) so we verify the exact tensor entering training_step.
    items = [
        {
            "input_ids": torch.tensor([10 + idx, 2, 3, 4], dtype=torch.long),
            "attention_mask": torch.ones(4, dtype=torch.long),
            "labels": torch.tensor([-100, 2, 3, 4], dtype=torch.long),
        }
        for idx in range(3)
    ]
    ds = _ListDataset(items, fingerprint="resume-fp")

    def collate(features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {k: torch.stack([f[k] for f in features]) for k in features[0]}

    out_dir = tmp_path / "ckpt_out"

    class _ObservedNoShuffleTrainer(transformers.Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seen_sample_ids: list[int] = []

        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(train_dataset or self.train_dataset)

        def training_step(self, model, inputs, num_items_in_batch=None):
            self.seen_sample_ids.append(int(inputs["input_ids"][0, 0].item()) - 10)
            return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

    # Phase 1: train 4 steps (epoch 0: samples 0, 1, 2; epoch 1: sample 0) and save checkpoint-4.
    args1 = transformers.TrainingArguments(
        output_dir=str(out_dir),
        max_steps=4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        logging_steps=1,
        save_strategy="steps",
        save_steps=4,
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=0,
    )
    trainer1 = _ObservedNoShuffleTrainer(
        model=_tiny_causal_lm(), args=args1, train_dataset=ds, data_collator=collate,
    )
    trainer1.train()
    assert trainer1.seen_sample_ids == [0, 1, 2, 0]
    ckpt = out_dir / "checkpoint-4"
    assert ckpt.is_dir()

    # Phase 2: resume from checkpoint-4 for 3 more steps (samples 1, 2 in epoch 1, then sample 0 in epoch 2).
    capture_path = tmp_path / "resumed.jsonl"
    args2 = transformers.TrainingArguments(
        output_dir=str(out_dir),
        max_steps=7,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=0,
    )
    cb2 = TensorQuillCallback(
        batch_stats=True,
        batch_refs=True,
        every=1,
        sink=tensorquill.JsonlSink(capture_path),
        run_id="resume-check",
        heartbeat_seconds=None,
        stack_seconds=None,
    )
    trainer2 = _ObservedNoShuffleTrainer(
        model=_tiny_causal_lm(), args=args2, train_dataset=ds, data_collator=collate, callbacks=[cb2],
    )
    trainer2.train(resume_from_checkpoint=str(ckpt))
    assert trainer2.seen_sample_ids == [1, 2, 0]

    records = tensorquill.load_records(capture_path)
    assert len(records) == 3
    got = [
        (r["step"], r["data"]["epoch"], r["data"]["microbatches"][0]["ref"]["batch_index"], r["data"]["microbatches"][0]["ref"]["indices"])
        for r in records
    ]
    assert got == [
        (4, 1, 1, [1]),
        (5, 1, 2, [2]),
        (6, 2, 0, [0]),
    ]


def test_bug2_distributed_fully_empty_update_detected_even_after_earlier_partial_incident():
    """Bug 2: Both ranks are completely empty at step 1, while rank 0 had an earlier partial
    empty microbatch at step 0. Combined all-ranks report must still recognize step 1 as a
    fully empty update across BOTH ranks `[0, 1]`."""
    r0_recs = [
        _make_step_record(step=0, rank=0, batches=2, batches_counted=2, zero_loss_batches=1, loss_tokens=4, world_size=2),
        _make_step_record(step=1, rank=0, batches=2, batches_counted=2, zero_loss_batches=2, loss_tokens=0, world_size=2),
    ]
    r1_recs = [
        _make_step_record(step=0, rank=1, batches=2, batches_counted=2, zero_loss_batches=0, loss_tokens=8, world_size=2),
        _make_step_record(step=1, rank=1, batches=2, batches_counted=2, zero_loss_batches=2, loss_tokens=0, world_size=2),
    ]
    ev0 = tensorquill.build_evidence(r0_recs)
    ev1 = tensorquill.build_evidence(r1_recs)

    assert ev0["incidents"][0]["step"] == 0
    assert ev0["incidents"][0]["all_empty_steps"] == [1]
    assert ev0["incidents"][0]["first_all_empty_step"] == 1
    assert ev1["incidents"][0]["step"] == 1
    assert ev1["incidents"][0]["all_empty_steps"] == [1]

    combined = combine_rank_evidence({0: ev0, 1: ev1})
    step1_groups = [g for g in combined["incident_groups"] if g["kind"] == "loss_mask_empty" and g["step"] == 1]
    assert len(step1_groups) == 1
    grp = step1_groups[0]
    assert grp["ranks"] == [0, 1]
    assert grp["on_all_judged_ranks"] is True
    assert grp["incident"]["entire_update_empty"] is True
    assert grp["incident"]["scope"] == "update"
    assert grp["incident"]["ranks_covered"] == 2

    # Also verify when BOTH ranks had partial incidents at step 0 and both were completely empty at step 1.
    r1_both_partial = [
        _make_step_record(step=0, rank=1, batches=2, batches_counted=2, zero_loss_batches=1, loss_tokens=4, world_size=2),
        _make_step_record(step=1, rank=1, batches=2, batches_counted=2, zero_loss_batches=2, loss_tokens=0, world_size=2),
    ]
    ev1_p = tensorquill.build_evidence(r1_both_partial)
    combined2 = combine_rank_evidence({0: ev0, 1: ev1_p})
    step1_g2 = [g for g in combined2["incident_groups"] if g["kind"] == "loss_mask_empty" and g["step"] == 1]
    assert len(step1_g2) == 1
    assert step1_g2[0]["ranks"] == [0, 1]
    assert step1_g2[0]["incident"]["entire_update_empty"] is True
    assert step1_g2[0]["incident"]["scope"] == "update"
    assert step1_g2[0]["incident"]["ranks_covered"] == 2


def test_bug3_bad_microbatch_keeps_its_own_dataset_revision_when_followed_by_other_revision():
    """Bug 3: Bad microbatch from revision A followed by healthy microbatch from revision B must
    record revision A alongside the offending microbatch's reference and point the incident to A."""
    bad_stats = batch_token_stats(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "labels": torch.tensor([[1, -100, -100, -100]]),
        },
        shift_labels=True,
    )
    good_stats = batch_token_stats(
        {
            "input_ids": torch.tensor([[5, 6, 7, 8]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "labels": torch.tensor([[-100, 6, 7, 8]]),
        },
        shift_labels=True,
    )
    step = DataStep()
    step.add(
        [10], {}, token_stats=bad_stats,
        batch_ref=batch_reference([10], batch_index=0),
        dataset={"revision": "rev-A", "name": "ds-a"},
        world_size=1,
    )
    step.add(
        [20], {}, token_stats=good_stats,
        batch_ref=batch_reference([20], batch_index=1),
        dataset={"revision": "rev-B", "name": "ds-b"},
        world_size=1,
    )
    data = step.record()
    assert data["microbatches"][0]["dataset_revision"] == "rev-A"
    assert data["microbatches"][0]["ref"]["dataset_revision"] == "rev-A"
    assert data["microbatches"][1]["dataset_revision"] == "rev-B"
    assert data["microbatches"][1]["ref"]["dataset_revision"] == "rev-B"
    assert "dataset_revision" not in data  # ambiguous at step level across mixed revisions
    assert data["dataset_revisions"] == ["rev-A", "rev-B"]

    rec = {"run_id": "rev-test", "rank": 0, "attempt": 1, "step": 0, "ts": 0.0, "data": data}
    evidence = tensorquill.build_evidence([rec])
    hits = [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]
    assert len(hits) == 1
    assert hits[0]["dataset_revision"] == "rev-A"
    assert hits[0]["microbatches"][0]["dataset_revision"] == "rev-A"
    assert hits[0]["microbatches"][0]["ref"]["dataset_revision"] == "rev-A"
    assert hits[0]["microbatches"][0]["ref"]["indices"] == [10]


def test_bug4_partial_supervision_coverage_does_not_dilute_loss_frac_or_claim_checked():
    """Bug 4: One batch with 2 supervised tokens out of 4 (`0.5`) plus another with 4 inputs and
    unknown supervision must report `0.5` for the measured batch, expose partial coverage, leave
    whole-step `loss_frac` unknown, and NOT mark `loss_mask_empty` as `checked`."""
    measured = batch_token_stats(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "labels": torch.tensor([[-100, -100, 3, 4]]),
        },
        shift_labels=True,
    )
    unknown_sup = batch_token_stats(
        {
            "input_ids": torch.tensor([[5, 6, 7, 8]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        },
        shift_labels=True,
    )
    step = DataStep()
    step.add([0], {}, token_stats=measured, world_size=1)
    step.add([1], {}, token_stats=unknown_sup, world_size=1)
    data = step.record()

    assert data["batches"] == 2
    assert data["batches_counted"] == 1
    assert data["coverage_complete"] is False
    assert data["uncounted_batches"] == 1
    assert data["microbatches"][0]["loss_frac"] == pytest.approx(0.5)
    assert data["min_loss_frac"] == pytest.approx(0.5)
    assert data["max_loss_frac"] == pytest.approx(0.5)
    assert data["counted_loss_frac"] == pytest.approx(0.5)
    assert "loss_frac" not in data  # whole-step fraction is unknown!

    rec = {"run_id": "partial-cov", "rank": 0, "attempt": 1, "step": 0, "ts": 0.0, "data": data}
    evidence = tensorquill.build_evidence([rec])
    assert any(nc.get("check") == "loss_mask_coverage" for nc in evidence["not_checked"])
    kc = evidence["kind_checks"]["loss_mask_empty"]
    assert kc["value"] == "unavailable"
    assert kc["check"] == "loss_mask_coverage"


def test_bug5_additive_and_ambiguous_attention_masks_handled_correctly_on_cpu_and_deferred():
    """Bug 5: Additive `0`/`-inf` attention masks count negative entries as padding (never counting
    `0.0` attend positions as pads), binary float/bool masks count `0`/`False` as padding, and
    ambiguous masks report padding as unknown (on both eager CPU and deferred device paths)."""
    # Additive 0/-inf mask with 1 padded position and 2 supervised tokens -> pad=1, non_pad=3, loss_frac=2/3.
    b_add = {
        "input_ids": torch.tensor([[1, 2, 3, 0]]),
        "attention_mask": torch.tensor([[0.0, 0.0, 0.0, float("-inf")]]),
        "labels": torch.tensor([[-100, 2, 3, -100]]),
    }
    s_add = batch_token_stats(b_add, shift_labels=True)
    assert s_add["pad_tokens"] == 1
    assert s_add["non_pad_tokens"] == 3
    assert s_add["loss_tokens"] == 2
    assert s_add["loss_frac"] == pytest.approx(2 / 3)

    # Same additive mask on deferred path produces identical counts after materialization.
    step_def = DataStep()
    step_def.add([0], {}, token_stats=batch_token_stats(b_add, shift_labels=True, defer_device="always"))
    rec_def = step_def.record()
    assert rec_def["pad_tokens"] == 1 and rec_def["non_pad_tokens"] == 3 and rec_def["loss_frac"] == pytest.approx(2 / 3)

    # Binary float 0/1 mask and bool mask still count 0/False as padding.
    b_bin_f = {
        "input_ids": torch.tensor([[1, 2, 3, 0]]),
        "attention_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
        "labels": torch.tensor([[-100, 2, 3, -100]]),
    }
    s_bin_f = batch_token_stats(b_bin_f, shift_labels=True)
    assert s_bin_f["pad_tokens"] == 1 and s_bin_f["non_pad_tokens"] == 3

    b_bool = {
        "input_ids": torch.tensor([[1, 2, 3, 0]]),
        "attention_mask": torch.tensor([[True, True, True, False]]),
        "labels": torch.tensor([[-100, 2, 3, -100]]),
    }
    s_bool = batch_token_stats(b_bool, shift_labels=True)
    assert s_bool["pad_tokens"] == 1 and s_bool["non_pad_tokens"] == 3

    # Ambiguous masks (all-zero float, mixed positive & negative, small negative bias) -> padding unknown.
    for mask in (
        torch.tensor([[0.0, 0.0, 0.0, 0.0]]),
        torch.tensor([[1.0, 0.0, 0.0, float("-inf")]]),
        torch.tensor([[0.0, -0.5, -1.0, 0.0]]),
        torch.tensor([[float("nan"), 1.0, 1.0, 0.0]]),
    ):
        b_amb = {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": mask,
            "labels": torch.tensor([[-100, 2, 3, -100]]),
        }
        s_amb = batch_token_stats(b_amb, shift_labels=True)
        assert "pad_tokens" not in s_amb and "non_pad_tokens" not in s_amb
        assert s_amb["loss_tokens"] == 2 and s_amb["loss_frac"] == pytest.approx(0.5)

        # Deferred path resolves the -1 sentinel back to unknown padding too.
        ds_amb = DataStep()
        ds_amb.add([0], {}, token_stats=batch_token_stats(b_amb, shift_labels=True, defer_device="always"))
        rec_amb = ds_amb.record()
        assert "pad_tokens" not in rec_amb and "non_pad_tokens" not in rec_amb and rec_amb["loss_tokens"] == 2


def test_bug6_mcp_separates_captured_data_metrics_from_user_logged_scalars(tmp_path):
    """Bug 6: A user scalar named `loss_tokens` (e.g. `99` on step 0) must never mix with
    captured `data.loss_tokens` (`[2, 3]` on steps 0 and 1). Both remain cleanly retrievable."""
    path = tmp_path / "collision.jsonl"
    records = [
        {
            "schema_version": 1, "run_id": "mcp-mix", "rank": 0, "attempt": 1, "step": 0, "ts": 0.0,
            "scalars": {"loss_tokens": 99},
            "data": {"batches": 1, "batches_counted": 1, "input_tokens": 4, "loss_tokens": 2, "zero_loss_batches": 0},
        },
        {
            "schema_version": 1, "run_id": "mcp-mix", "rank": 0, "attempt": 1, "step": 1, "ts": 1.0,
            "data": {"batches": 1, "batches_counted": 1, "input_tokens": 4, "loss_tokens": 3, "zero_loss_batches": 0},
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    src = mcp_server.Source(path)

    # Captured batch metric via kind="data" -> [2, 3] across steps [0, 1].
    err, data_series = _mcp_call(src, "get_series", {"name": "loss_tokens", "kind": "data"})
    assert not err, data_series
    assert data_series["kind"] == "data"
    assert data_series["steps"] == [0, 1]
    assert data_series["values"]["value"] == [2, 3]

    # User-logged scalar via kind="scalar" -> [99] on step [0] only (never mixed with step 1's 3!).
    err, scalar_series = _mcp_call(src, "get_series", {"name": "loss_tokens", "kind": "scalar"})
    assert not err, scalar_series
    assert scalar_series["kind"] == "scalar"
    assert scalar_series["steps"] == [0]
    assert scalar_series["values"]["value"] == [99]

    # Ambiguous lookup without `kind` refuses to guess/mix and tells the caller to specify `kind=`.
    err, msg = _mcp_call(src, "get_series", {"name": "loss_tokens"})
    assert err and "kind=" in msg


def test_bug7_one_shot_iterator_with_batch_ref_preserves_both_ref_and_batch_hash():
    """Bug 7: Passing `iter([7, 9])` with `batch_ref=True` must read the iterator once and use
    the same IDs for both `microbatches[0]["ref"]["indices"]` and `batch_hash`."""
    from tensorquill.data import batch_hash

    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, stack_seconds=None) as session:
        opt.zero_grad()
        session.data(iter([7, 9]), batch_ref=True, batch_index=0)
        model(torch.randn(2, 4)).pow(2).mean().backward()
        opt.step()

    records = [r for r in sink.records if "step" in r]
    assert len(records) == 1
    data = records[0]["data"]
    assert data["batch_hash"] == batch_hash([7, 9])
    assert data["microbatches"][0]["ref"]["indices"] == [7, 9]


@pytest.mark.parametrize("bad_name", ["stream-A", None])
def test_unknown_bad_batch_provenance_stays_unknown(bad_name):
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, stack_seconds=None) as session:
        session.data([10], input_tokens=4, pad_tokens=0, loss_tokens=0, batch_ref=True, dataset_name=bad_name)
        session.data([20], input_tokens=4, pad_tokens=0, loss_tokens=3, batch_ref=True,
                     dataset_name="dataset-B", dataset_revision="rev-B")
        model(torch.ones(1, 2)).sum().backward()
        opt.step()

    records = [r for r in sink.records if "step" in r]
    data = records[0]["data"]
    hit = next(i for i in tensorquill.build_evidence(records)["incidents"] if i["kind"] == "loss_mask_empty")
    assert "dataset_revision" not in hit
    assert "dataset_revisions" not in hit
    assert hit.get("dataset") == ({"name": bad_name} if bad_name else None)
    assert hit["microbatches"][0]["ref"]["indices"] == [10]
    assert "dataset_revision" not in data
    assert data["dataset_revisions"] == ["rev-B"]
    assert "dataset" not in data
    assert {"name": "dataset-B", "revision": "rev-B"} in data["datasets"]


@pytest.mark.parametrize("empty_on_rank1", [{1, 4, 5, 7, 8}, {2}])
def test_cross_rank_empty_update_survives_recent_step_limit(monkeypatch, empty_on_rank1):
    from tensorquill import data_checks

    monkeypatch.setattr(data_checks, "EMPTY_RANK_STEPS_LIMIT", 3)
    reports = {}
    for rank, empty_steps in enumerate(({1, 3, 4, 5, 7, 8}, empty_on_rank1)):
        records = []
        for step in range(9):
            empty = 2 if step in empty_steps else int(step == 0)
            records.append(_make_step_record(step=step, rank=rank, world_size=2,
                                             zero_loss_batches=empty, loss_tokens=4 * (2 - empty)))
        reports[rank] = tensorquill.build_evidence(records)

    groups = combine_rank_evidence(reports)["incident_groups"]
    updates = [g for g in groups if g["kind"] == "loss_mask_empty" and g["incident"]["entire_update_empty"]]
    if empty_on_rank1 == {2}:
        assert updates == []
    else:
        update, = updates
        assert update["ranks"] == [0, 1]
        assert update["step"] == 1
        assert update["incident"]["steps_affected"] == 5
        assert update["incident"]["all_empty_steps"] == [5, 7, 8]
        assert update["incident"]["all_empty_step_ranges"] == [[1, 1], [4, 5], [7, 8]]


def test_old_step_only_dataset_applies_only_to_single_batch():
    for batches in (1, 2):
        record = _make_step_record(batches=batches, batches_counted=batches, zero_loss_batches=1,
                                   loss_tokens=0 if batches == 1 else 4)
        data = record["data"]
        data.update(dataset={"name": "last", "revision": "r"}, dataset_revision="r")
        hit, = tensorquill.build_evidence([record])["incidents"]
        if batches == 1:
            assert hit["dataset"] == data["dataset"]
            assert hit["dataset_revision"] == "r"
        else:
            assert "dataset" not in hit and "dataset_revision" not in hit


def test_legacy_rank_report_retains_its_first_empty_step_after_truncation():
    reports = {}
    for rank in (0, 1):
        records = [_make_step_record(step=0, rank=rank, world_size=2, zero_loss_batches=1, loss_tokens=4),
                   _make_step_record(step=1, rank=rank, world_size=2)]
        reports[rank] = tensorquill.build_evidence(records)
    # Historical rank 0 reports stored the first full step apart from the recent list.
    old_incident, = reports[0]["incidents"]
    old_incident["all_empty_steps"] = [8, 9]
    old_incident["through_step"] = 9
    assert old_incident["first_all_empty_step"] == 1

    updates = [g for g in combine_rank_evidence(reports)["incident_groups"] if g["incident"]["entire_update_empty"]]
    update, = updates
    assert update["ranks"] == [0, 1]
    assert update["incident"]["all_empty_steps"] == [1]
