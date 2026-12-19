"""Row 29 through a real Hugging Face `Trainer`: a collator that supplies labels which mask only each reply's
terminator, while every other reply token stays a target, trains a tiny GPT-2 on CPU, and
`TensorQuillCallback(reply_endings=...)` finds it at the step and microbatch; the healthy twin, whose collator trains
the terminator, stays clean.

The batches the `Trainer` sees hold `input_ids`, `attention_mask` and `labels` only (as TRL's collator gives them,
trl/trainer/sft_trainer.py at 88640499 drops `assistant_masks` once it has built the labels), so the replies are found
by the template's declared assistant header (`reply_start`), and once by the sequence's end (`sequence_end`).
"""

from __future__ import annotations

import pytest
import torch

import tensorquill
from tensorquill.reply_endings import ReplyEndings

transformers = pytest.importorskip("transformers")

START, ASSISTANT, USER, EOT, PAD = 5, 6, 8, 7, 0
I = -100
KIND = "reply_terminator_masked"


def conversation(mask_terminator):
    ids = [START, USER, 20, 21, EOT, START, ASSISTANT, 30, 31, 32, EOT]
    labels = [I] * 7 + [30, 31, 32, I if mask_terminator else EOT]
    return {"input_ids": ids, "labels": labels}


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(features):
    width = max(len(f["input_ids"]) for f in features) + 1
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        pad = width - len(f["input_ids"])
        out["input_ids"].append(f["input_ids"] + [PAD] * pad)
        out["attention_mask"].append([1] * len(f["input_ids"]) + [0] * pad)
        out["labels"].append(f["labels"] + [I] * pad)
    return {k: torch.tensor(v) for k, v in out.items()}


def run(tmp_path, rows, spec, name):
    from tensorquill.integrations.huggingface import TensorQuillCallback

    config = transformers.GPT2Config(vocab_size=64, n_positions=32, n_embd=16, n_layer=1, n_head=2, pad_token_id=PAD)
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(config)
    path = tmp_path / f"{name}.jsonl"
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / name), max_steps=2, per_device_train_batch_size=2, gradient_accumulation_steps=2,
        learning_rate=1e-3, logging_steps=1, save_strategy="no", report_to="none", use_cpu=True,
        dataloader_num_workers=0, remove_unused_columns=False, seed=0)
    callback = TensorQuillCallback(reply_endings=spec, every=1, sink=tensorquill.JsonlSink(path), run_id=name,
                                   heartbeat_seconds=None, stack_seconds=None)

    class InOrder(transformers.Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(train_dataset or self.train_dataset)

    InOrder(model=model, args=args, train_dataset=Rows(rows), data_collator=collate, callbacks=[callback]).train()
    records = tensorquill.load_records(path)
    return records, tensorquill.build_evidence(records)


HEADER = ReplyEndings(EOT, reply_start=[START, ASSISTANT], require=True, pad_token_id=PAD)


def test_supplied_labels_that_mask_only_the_terminator_are_found_at_their_step(tmp_path):
    rows = [conversation(False)] * 6 + [conversation(True)] + [conversation(False)]
    records, evidence = run(tmp_path, rows, HEADER, "masked")
    assert [r["data"]["reply_endings"]["masked"] for r in records] == [0, 1]
    [hit] = [i for i in evidence["incidents"] if i["kind"] == KIND]
    assert (hit["step"], hit["first_microbatch"], hit["masked"], hit["eligible"]) == (1, 1, 1, 4)
    assert not [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]


def test_the_healthy_twin_stays_clean(tmp_path):
    records, evidence = run(tmp_path, [conversation(False)] * 8, HEADER, "healthy")
    assert [r["data"]["reply_endings"]["supervised"] for r in records] == [4, 4]
    assert not [i for i in evidence["incidents"] if i["kind"] == KIND]
    assert evidence["kind_checks"][KIND]["value"] == "checked"


def test_the_sequence_end_policy_on_the_same_run(tmp_path):
    spec = ReplyEndings(EOT, sequence_end=True, require=True, pad_token_id=PAD)
    rows = [conversation(False)] * 6 + [conversation(True)] + [conversation(False)]
    _, evidence = run(tmp_path, rows, spec, "ends")
    [hit] = [i for i in evidence["incidents"] if i["kind"] == KIND]
    assert hit["step"] == 1 and hit["boundary"] == "sequence_end"
