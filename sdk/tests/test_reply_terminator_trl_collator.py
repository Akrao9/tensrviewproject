"""Row 29's counts on the batches TRL's own collator makes (TRL 1.19.0 in the project's environment, Dec 12, 2026).

`trl.trainer.sft_trainer.DataCollatorForLanguageModeling` keeps labels it is given as they are, pads them with -100 and
returns `input_ids`, `attention_mask` and `labels` only (`SFTTrainer` builds the labels from the assistant or
completion mask and drops the mask before the collator); padding-free and packed batches get `position_ids` instead of
the attention mask, with each row's padding as one sequence of its own and the first label of every sequence set to
-100. So a `Trainer` batch is read with `reply_start=` (the template's assistant header) or `sequence_end=True`,
and these tests feed the collator's real output to `reply_ending_counts`: padded, padding-free, packed, and with the
pad id equal to the end-of-turn id.
"""

from __future__ import annotations

import pytest

pytest.importorskip("trl")
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from tensorquill.reply_endings import COUNT_FIELDS, ReplyEndings, reply_ending_counts

START, USER, ASSISTANT, EOT, PAD = 5, 8, 6, 7, 0
I = -100


def conversation(reply, *, mask_terminator):
    """A user turn and an assistant reply, labelled as SFTTrainer labels them from the assistant mask."""
    ids = [START, USER, 20, 21, EOT, START, ASSISTANT, *reply, EOT]
    labels = [I] * 7 + list(reply) + [I if mask_terminator else EOT]
    return {"input_ids": ids, "labels": labels}


def counts(batch, spec):
    got = reply_ending_counts(batch, spec)
    assert got["unavailable"] is None, got
    return {field: got["counts"][field] for field in COUNT_FIELDS}


HEADER = ReplyEndings(EOT, reply_start=[START, ASSISTANT], require=True, pad_token_id=PAD)


@pytest.mark.parametrize("padding_free", [False, True])
def test_the_collators_padded_and_padding_free_batches(padding_free):
    collator = DataCollatorForLanguageModeling(pad_token_id=PAD, padding_free=padding_free)
    examples = [conversation([30, 31, 32], mask_terminator=False), conversation([33], mask_terminator=True)]
    batch = collator(examples)
    assert ("attention_mask" in batch) is not padding_free
    got = counts(batch, HEADER)
    assert (got["replies"], got["eligible"], got["supervised"], got["masked"]) == (2, 2, 1, 1)
    assert got["unknown"] == got["truncated"] == got["missing"] == 0
    healthy = collator([conversation([30, 31, 32], mask_terminator=False), conversation([33], mask_terminator=False)])
    assert counts(healthy, HEADER)["masked"] == 0 and counts(healthy, HEADER)["supervised"] == 2


def test_packed_examples_keep_their_sequences_apart():
    first = conversation([30, 31], mask_terminator=False)
    second = conversation([32], mask_terminator=True)
    packed = {"input_ids": first["input_ids"] + second["input_ids"], "labels": first["labels"] + second["labels"],
              "seq_lengths": [len(first["input_ids"]), len(second["input_ids"])]}
    single = conversation([33], mask_terminator=False)
    single["seq_lengths"] = [len(single["input_ids"])]
    batch = DataCollatorForLanguageModeling(pad_token_id=PAD)([packed, single])
    assert "position_ids" in batch and "attention_mask" not in batch
    got = counts(batch, HEADER)
    assert (got["replies"], got["eligible"], got["supervised"], got["masked"]) == (3, 3, 2, 1)


def test_pad_equal_to_the_end_of_turn_id_in_a_padding_free_batch():
    spec = ReplyEndings(EOT, reply_start=[START, ASSISTANT], require=True, pad_token_id=EOT)
    collator = DataCollatorForLanguageModeling(pad_token_id=EOT, padding_free=True, pad_to_multiple_of=32)
    batch = collator([conversation([30, 31], mask_terminator=True), conversation([33], mask_terminator=False)])
    assert int((batch["input_ids"] == EOT).sum()) > 4
    got = counts(batch, spec)
    assert (got["eligible"], got["supervised"], got["masked"]) == (2, 1, 1)


def test_completion_only_sequences_under_the_sequence_end_policy():
    spec = ReplyEndings(EOT, sequence_end=True, require=True, pad_token_id=PAD)
    prompt = [START, USER, 20, 21]
    kept = {"input_ids": prompt + [30, 31, EOT], "labels": [I] * 4 + [30, 31, EOT]}
    masked = {"input_ids": prompt + [32, EOT], "labels": [I] * 4 + [32, I]}
    batch = DataCollatorForLanguageModeling(pad_token_id=PAD)([kept, masked])
    got = counts(batch, spec)
    assert (got["eligible"], got["supervised"], got["masked"]) == (2, 1, 1)
