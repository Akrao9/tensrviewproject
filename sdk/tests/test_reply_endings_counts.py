"""Reply-ending counts (`tensorquill.reply_endings`): each reply's terminator read at the target position the loss
uses, and every ending that cannot be judged counted under its own reason, never as supervised.

Holds row 29's second half (Dec 12, 2026): left and right padding, pad equal to EOS, several EOS ids and a distinct
end-of-turn id, packed rows, multi-turn conversations, completion-only labels, a custom ignore index, labels shifted
by the caller and by the model, truncation, a terminator outside the assistant mask, an empty microbatch, a turn left
out of the loss on purpose, and metadata that cannot say where a reply ends. Pure torch: no tokenizer is needed.
"""

from __future__ import annotations

import pytest
import torch

from tensorquill.reply_endings import COUNT_FIELDS, ReplyEndings, reply_ending_counts

EOS, EOT, PAD, START, ASSISTANT, USER = 2, 7, 0, 5, 6, 8
I = -100


def t(rows):
    return torch.tensor(rows, dtype=torch.long)


def counts(batch, spec, **kw):
    got = reply_ending_counts(batch, spec, **kw)
    assert got["unavailable"] is None, got
    out = {k: int(v) for k, v in got["counts"].items()}
    assert set(out) == set(COUNT_FIELDS)
    return out


def only(got, **expected):
    """Every count is 0 except the ones named."""
    assert got == {k: expected.get(k, 0) for k in COUNT_FIELDS}


MASK = ReplyEndings(EOS, reply_mask="assistant_masks", require=True)


def test_a_supervised_terminator_at_the_end_of_the_assistant_mask():
    batch = {"input_ids": t([[10, 11, 12, EOS, PAD, PAD]]), "attention_mask": t([[1, 1, 1, 1, 0, 0]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 0]]), "labels": t([[I, 11, 12, EOS, I, I]])}
    only(counts(batch, MASK), replies=1, eligible=1, supervised=1)


def test_only_the_terminator_masked_while_the_content_is_trained():
    batch = {"input_ids": t([[10, 11, 12, EOS, PAD, PAD]]), "attention_mask": t([[1, 1, 1, 1, 0, 0]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 0]]), "labels": t([[I, 11, 12, I, I, I]])}
    only(counts(batch, MASK), replies=1, eligible=1, masked=1)


def test_left_padding():
    batch = {"input_ids": t([[PAD, PAD, 10, 11, 12, EOS]]), "attention_mask": t([[0, 0, 1, 1, 1, 1]]),
             "assistant_masks": t([[0, 0, 0, 1, 1, 1]]), "labels": t([[I, I, I, 11, 12, I]])}
    only(counts(batch, MASK), replies=1, eligible=1, masked=1)
    batch["labels"] = t([[I, I, I, 11, 12, EOS]])
    only(counts(batch, MASK), replies=1, eligible=1, supervised=1)


def test_pad_equal_to_eos_is_told_from_the_terminator_by_the_attention_mask():
    spec = ReplyEndings(EOS, reply_mask="assistant_masks", require=True, pad_token_id=EOS)
    batch = {"input_ids": t([[10, 11, 12, EOS, EOS, EOS]]), "attention_mask": t([[1, 1, 1, 1, 0, 0]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 0]]), "labels": t([[I, 11, 12, EOS, I, I]])}
    only(counts(batch, spec), replies=1, eligible=1, supervised=1)
    batch["labels"] = t([[I, 11, 12, I, I, I]])
    only(counts(batch, spec), replies=1, eligible=1, masked=1)


def test_pad_equal_to_eos_without_an_attention_mask():
    """Inside the assistant mask the terminator is the reply's own. Where the boundary comes from the ids alone
    (`sequence_end`, `reply_start`), the first id of a trailing run of pad ids may be the terminator or padding, so
    that ending is unknown, also when the pad id was not said (it may then be any terminator)."""
    spec = ReplyEndings(EOS, reply_mask="assistant_masks", require=True, pad_token_id=EOS)
    batch = {"input_ids": t([[10, 11, 12, EOS, EOS, EOS]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 0]]), "labels": t([[I, 11, 12, I, I, I]])}
    only(counts(batch, spec), replies=1, eligible=1, masked=1)
    plain = {"input_ids": batch["input_ids"], "labels": batch["labels"]}
    only(counts(plain, ReplyEndings(EOS, sequence_end=True, require=True, pad_token_id=EOS)), replies=1, unknown=1)
    only(counts(plain, ReplyEndings(EOS, sequence_end=True, require=True)), replies=1, unknown=1)
    head = ReplyEndings(EOS, reply_start=[START, ASSISTANT], require=True)
    only(counts({"input_ids": t([[START, ASSISTANT, 11, 12, EOS, EOS]]), "labels": t([[I, I, 11, 12, I, I]])}, head),
         replies=1, unknown=1)


def test_the_only_terminator_after_a_reply_is_padding():
    spec = ReplyEndings(EOS, reply_mask="assistant_masks", require=True, pad_token_id=EOS)
    batch = {"input_ids": t([[10, 11, 12, 13, EOS, EOS]]), "attention_mask": t([[1, 1, 1, 1, 0, 0]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 0]]), "labels": t([[I, 11, 12, 13, I, I]])}
    only(counts(batch, spec), replies=1, pad_only=1)


def test_several_eos_ids_and_a_distinct_end_of_turn_id():
    spec = ReplyEndings([EOS, EOT], reply_mask="assistant_masks", require=True)
    batch = {"input_ids": t([[10, 11, EOT, PAD], [10, 12, EOS, PAD]]), "attention_mask": t([[1, 1, 1, 0], [1, 1, 1, 0]]),
             "assistant_masks": t([[0, 1, 1, 0], [0, 1, 1, 0]]), "labels": t([[I, 11, I, I], [I, 12, EOS, I]])}
    only(counts(batch, spec), replies=2, eligible=2, supervised=1, masked=1)
    eos_only = ReplyEndings(EOS, reply_mask="assistant_masks", require=True)
    only(counts(batch, eos_only), replies=2, eligible=1, supervised=1, truncated=1)


def test_packed_rows_split_by_position_ids():
    batch = {"input_ids": t([[10, 11, 12, EOS, 20, 21, 22, 23]]), "position_ids": t([[0, 1, 2, 3, 0, 1, 2, 3]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 1, 1, 1]]), "labels": t([[I, 11, 12, I, I, 21, 22, 23]])}
    only(counts(batch, MASK), replies=2, eligible=1, masked=1, truncated=1)


def test_two_packed_sequences_with_touching_masks_are_two_replies():
    batch = {"input_ids": t([[10, 11, EOS, 20, 21, EOS]]), "position_ids": t([[0, 1, 2, 0, 1, 2]]),
             "assistant_masks": t([[1, 1, 1, 1, 1, 1]]), "labels": t([[I, 11, EOS, I, 21, I]])}
    only(counts(batch, MASK), replies=2, eligible=2, supervised=1, masked=1)


def test_multi_turn_with_one_terminator_masked():
    batch = {"input_ids": t([[10, 11, 12, EOS, 13, 14, 15, EOS]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 0, 1, 1]]), "labels": t([[I, 11, 12, I, I, I, 15, EOS]])}
    only(counts(batch, MASK), replies=2, eligible=2, supervised=1, masked=1)


def test_a_turn_left_out_of_the_loss_on_purpose_is_excluded():
    batch = {"input_ids": t([[10, 11, 12, EOS, 13, 14, 15, EOS]]),
             "assistant_masks": t([[0, 1, 1, 1, 0, 0, 1, 1]]), "labels": t([[I, I, I, I, I, I, 15, EOS]])}
    only(counts(batch, MASK), replies=2, eligible=1, supervised=1, excluded=1)


def test_a_terminator_just_outside_the_assistant_mask_is_read_there():
    batch = {"input_ids": t([[10, 11, 12, EOS, 13]]),
             "assistant_masks": t([[0, 1, 1, 0, 0]]), "labels": t([[I, 11, 12, I, I]])}
    only(counts(batch, MASK), replies=1, eligible=1, masked=1)
    batch["labels"] = t([[I, 11, 12, EOS, I]])
    only(counts(batch, MASK), replies=1, eligible=1, supervised=1)


def test_a_reply_closed_before_its_sequence_ends_without_a_terminator_is_missing():
    batch = {"input_ids": t([[10, 11, 12, 13, 14]]),
             "assistant_masks": t([[0, 1, 1, 0, 0]]), "labels": t([[I, 11, 12, I, I]])}
    only(counts(batch, MASK), replies=1, missing=1)


def test_truncation_is_its_own_reason():
    batch = {"input_ids": t([[10, 11, 12, 13]]), "attention_mask": t([[1, 1, 1, 1]]),
             "assistant_masks": t([[0, 1, 1, 1]]), "labels": t([[I, 11, 12, 13]])}
    only(counts(batch, MASK), replies=1, truncated=1)


def test_an_empty_microbatch_is_left_to_loss_mask_empty():
    batch = {"input_ids": t([[10, 11, 12, EOS]]), "assistant_masks": t([[0, 1, 1, 1]]), "labels": t([[I, I, I, I]])}
    only(counts(batch, MASK), replies=1, empty_batch=1)


def test_a_row_with_no_reply_is_counted_as_prompt_only():
    batch = {"input_ids": t([[10, 11, 12, EOS], [10, 11, 12, EOS]]),
             "assistant_masks": t([[0, 0, 0, 0], [0, 1, 1, 1]]), "labels": t([[I, I, I, I], [I, 11, 12, EOS]])}
    only(counts(batch, MASK), replies=1, eligible=1, supervised=1, rows_without_reply=1)


def test_custom_ignore_index():
    spec = ReplyEndings(EOS, reply_mask="assistant_masks", require=True, ignore_index=-1)
    batch = {"input_ids": t([[10, 11, 12, EOS]]), "assistant_masks": t([[0, 1, 1, 1]]), "labels": t([[-1, 11, 12, -1]])}
    only(counts(batch, spec), replies=1, eligible=1, masked=1)
    batch["labels"] = t([[-1, 11, 12, -100]])
    only(counts(batch, spec), replies=1, eligible=1, supervised=1)


def test_labels_shifted_by_the_caller():
    spec = ReplyEndings(EOS, reply_mask="assistant_masks", require=True, shift="caller")
    ids = [[10, 11, 12, EOS]]
    batch = {"input_ids": t(ids), "assistant_masks": t([[0, 1, 1, 1]]), "labels": t([[11, 12, EOS, I]])}
    only(counts(batch, spec), replies=1, eligible=1, supervised=1)
    batch["labels"] = t([[11, 12, I, I]])
    only(counts(batch, spec), replies=1, eligible=1, masked=1)
    model_shift = ReplyEndings(EOS, reply_mask="assistant_masks", require=True)
    only(counts({**batch, "labels": t([[11, 12, EOS, I]])}, model_shift), replies=1, eligible=1, masked=1)


def test_a_shift_labels_tensor_is_read_as_already_shifted():
    batch = {"input_ids": t([[10, 11, 12, EOS]]), "assistant_masks": t([[0, 1, 1, 1]]),
             "shift_labels": t([[11, 12, I, I]]), "labels": t([[I, 11, 12, EOS]])}
    only(counts(batch, MASK), replies=1, eligible=1, masked=1)


def test_an_explicit_loss_mask_is_read_with_the_labels():
    batch = {"input_ids": t([[10, 11, 12, EOS]]), "assistant_masks": t([[0, 1, 1, 1]]),
             "labels": t([[I, 11, 12, EOS]]), "loss_mask": t([[0, 1, 1, 0]])}
    only(counts(batch, MASK), replies=1, eligible=1, masked=1)
    only(counts({k: v for k, v in batch.items() if k != "labels"}, MASK), replies=1, eligible=1, masked=1)


def test_a_terminator_at_position_zero_has_no_target():
    batch = {"input_ids": t([[EOS, 11, 12]]), "assistant_masks": t([[1, 0, 0]]), "labels": t([[EOS, 11, 12]])}
    only(counts(batch, MASK), replies=1, unknown=1)


HEADER = ReplyEndings([EOS, EOT], reply_start=[START, ASSISTANT], require=True, pad_token_id=PAD)


def test_reply_start_policy_on_a_multi_turn_conversation():
    ids = [[START, USER, 10, EOT, START, ASSISTANT, 11, 12, EOT, START, USER, 13, EOT, START, ASSISTANT, 14, EOT]]
    labels = [[I, I, I, I, I, I, 11, 12, I, I, I, I, I, I, I, 14, EOT]]
    only(counts({"input_ids": t(ids), "labels": t(labels)}, HEADER), replies=2, eligible=2, supervised=1, masked=1)


def test_reply_start_policy_closes_a_reply_at_the_next_turn():
    ids = [[START, ASSISTANT, 11, 12, START, USER, 13, EOT]]
    labels = [[I, I, 11, 12, I, I, I, I]]
    only(counts({"input_ids": t(ids), "labels": t(labels)}, HEADER), replies=1, missing=1)


def test_reply_start_policy_with_a_truncated_reply_and_right_padding():
    ids = [[START, ASSISTANT, 11, 12, PAD, PAD]]
    batch = {"input_ids": t(ids), "attention_mask": t([[1, 1, 1, 1, 0, 0]]), "labels": t([[I, I, 11, 12, I, I]])}
    only(counts(batch, HEADER), replies=1, truncated=1)


def test_reply_start_policy_on_a_prompt_only_row():
    ids = [[START, USER, 10, EOT, START, ASSISTANT]]
    only(counts({"input_ids": t(ids), "labels": t([[I] * 6])}, HEADER), rows_without_reply=1)


def test_sequence_end_policy_for_completion_only_training():
    spec = ReplyEndings(EOS, sequence_end=True, require=True)
    batch = {"input_ids": t([[10, 11, 12, 13, EOS, PAD], [10, 11, 12, 13, 14, EOS]]),
             "attention_mask": t([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]),
             "labels": t([[I, I, I, 13, I, I], [I, I, I, 13, 14, EOS]])}
    only(counts(batch, spec), replies=2, eligible=2, supervised=1, masked=1)


def test_sequence_end_policy_on_packed_rows():
    spec = ReplyEndings(EOS, sequence_end=True, require=True)
    batch = {"input_ids": t([[10, 11, EOS, 20, 21, 22]]), "position_ids": t([[0, 1, 2, 0, 1, 2]]),
             "labels": t([[I, 11, EOS, I, 21, 22]])}
    only(counts(batch, spec), replies=2, eligible=1, supervised=1, truncated=1)


@pytest.mark.parametrize("batch, words", [
    ({"input_ids": t([[10, EOS]]), "labels": t([[I, EOS]])}, "assistant_masks"),
    ({"input_ids": t([[10, EOS]]), "assistant_masks": t([[1, 1]])}, "labels"),
    ({"labels": t([[I, EOS]]), "assistant_masks": t([[1, 1]])}, "input_ids"),
    ({"input_ids": t([[10, EOS]]), "assistant_masks": t([[1, 1, 1]]), "labels": t([[I, EOS]])}, "shape"),
    ("not a mapping", "mapping"),
])
def test_what_cannot_be_read_is_unavailable_with_a_reason(batch, words):
    got = reply_ending_counts(batch, MASK)
    assert got["counts"] is None
    assert words in got["unavailable"]


def test_counts_on_a_device_stay_tensors_until_the_flush():
    batch = {"input_ids": t([[10, 11, 12, EOS]]), "assistant_masks": t([[0, 1, 1, 1]]), "labels": t([[I, 11, 12, I]])}
    got = reply_ending_counts(batch, MASK, defer_device="always")
    assert all(isinstance(v, torch.Tensor) and v.dim() == 0 for v in got["counts"].values())
    assert int(got["counts"]["masked"]) == 1


def test_one_dimensional_rows_are_one_sequence():
    batch = {"input_ids": t([10, 11, 12, EOS]), "assistant_masks": t([0, 1, 1, 1]), "labels": t([I, 11, 12, I])}
    only(counts(batch, MASK), replies=1, eligible=1, masked=1)


@pytest.mark.parametrize("kwargs, words", [
    ({}, "exactly one"),
    ({"reply_mask": "m", "sequence_end": True}, "exactly one"),
    ({"reply_mask": "m", "shift": "sideways"}, "shift"),
    ({"reply_mask": "m", "terminators": []}, "terminator"),
    ({"reply_mask": "m", "terminators": [-3]}, "terminator"),
    ({"reply_start": []}, "reply_start"),
])
def test_a_spec_that_cannot_be_read_raises_when_it_is_made(kwargs, words):
    terminators = kwargs.pop("terminators", EOS)
    with pytest.raises(ValueError, match=words):
        ReplyEndings(terminators, **kwargs)


def test_the_spec_records_its_policy_and_no_data():
    block = MASK.describe()
    assert block == {"policy": "require", "boundary": "reply_mask", "mask_key": "assistant_masks", "shift": "model",
                     "terminators": [EOS], "ignore_index": -100}
    assert ReplyEndings([EOT, EOS], sequence_end=True).describe()["policy"] == "observe"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_counting_a_cuda_batch_makes_no_host_wait_and_matches_the_cpu_counts():
    spec = ReplyEndings([EOS, EOT], reply_start=[START, ASSISTANT], require=True, pad_token_id=PAD)
    ids = torch.tensor([[START, USER, 10, EOT, START, ASSISTANT, 11, 12, EOT, PAD],
                        [START, ASSISTANT, 13, EOS, START, ASSISTANT, 14, EOT, PAD, PAD]])
    labels = torch.where(ids == EOT, torch.full_like(ids, I), ids)
    cpu = {"input_ids": ids, "attention_mask": (ids != PAD).long(), "labels": labels}
    gpu = {key: value.cuda() for key, value in cpu.items()}
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = reply_ending_counts(gpu, spec, defer_device=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert got["unavailable"] is None
    assert all(value.device.type == "cuda" and value.dim() == 0 for value in got["counts"].values())
    moved = {field: int(value) for field, value in got["counts"].items()}
    assert moved == reply_ending_counts(cpu, spec)["counts"]
