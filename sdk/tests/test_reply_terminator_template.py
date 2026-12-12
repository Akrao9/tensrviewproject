"""The pre-flight template check of row 29 (`tensorquill.reply_endings.check_template`, and `scan(..., tokenizer=,
reply_endings=)`): a user, assistant, user conversation rendered with `return_assistant_tokens_mask=True`, read for
whether the assistant span ends on a declared terminator.

As TRL's `is_chat_template_stop_token_trained` (trl/chat_template_utils.py, at 88640499) probes, but a failed render, a
template without generation markers, or a span that ends where no declared terminator follows reads `not_checked`,
never `ok` or `found`; `found` needs the declared terminator itself just past the span. It is a template risk (an
observation): what the collator gave the loss is the batch check's to say. The tokenizer is built in memory, so no
download is needed.
"""

from __future__ import annotations

import pytest
from torch import nn

pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from transformers import PreTrainedTokenizerFast  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.reply_endings import ReplyEndings, check_template  # noqa: E402

VOCAB = {"[UNK]": 0, "<pad>": 1, "<|im_start|>": 2, "<|im_end|>": 3, "user": 4, "assistant": 5, "dummy": 6, "\n": 7,
         "<eos>": 8}
IM_END, EOS = 3, 8

GOOD = ("{%- for m in messages %}{%- if m.role == 'user' %}{{- '<|im_start|>user\n' + m.content + '<|im_end|>\n' }}"
        "{%- else %}{{- '<|im_start|>assistant\n' }}{%- generation %}{{- m.content + '<|im_end|>' }}"
        "{%- endgeneration %}{{- '\n' }}{%- endif %}{%- endfor %}")
GLM_STYLE = ("{%- for m in messages %}{%- if m.role == 'user' %}{{- '<|im_start|>user\n' + m.content + '<|im_end|>\n' }}"
             "{%- else %}{{- '<|im_start|>assistant\n' }}{%- generation %}{{- m.content }}{%- endgeneration %}"
             "{{- '<|im_end|>\n' }}{%- endif %}{%- endfor %}")
NO_MARKERS = ("{%- for m in messages %}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}"
              "{%- endfor %}")
RAISES = "{{ raise_exception('probe rejected') }}"


def tokenizer(template=GOOD):
    model = tokenizers.models.WordLevel(vocab=VOCAB, unk_token="[UNK]")
    tok = tokenizers.Tokenizer(model)
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split(
        pattern=tokenizers.Regex(r"<\|im_start\|>|<\|im_end\|>|<eos>|\n|[a-z]+| "), behavior="isolated")
    out = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="<pad>", eos_token="<eos>",
                                  additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    out.chat_template = template
    return out


SPEC = ReplyEndings([EOS, IM_END], reply_start=[2, 5, 7], require=True)


def test_a_template_that_trains_its_end_of_turn_is_ok():
    found = check_template(tokenizer(), SPEC)
    assert (found["check"], found["class"], found["status"]) == ("reply_terminator_template", "observation", "ok")
    assert found["names"] == ["<|im_end|>"]


def test_a_template_that_leaves_its_end_of_turn_outside_the_assistant_span_is_found():
    found = check_template(tokenizer(GLM_STYLE), SPEC)
    assert found["status"] == "found" and found["class"] == "observation"
    assert found["names"] == ["<|im_end|>"]
    assert "template" in found["why"] and "labels" in found["why"]


def test_a_given_template_is_probed_over_the_tokenizers_own():
    assert check_template(tokenizer(GOOD), SPEC, chat_template=GLM_STYLE)["status"] == "found"


@pytest.mark.parametrize("template, words", [(RAISES, "TemplateError"), (NO_MARKERS, "generation")])
def test_a_probe_that_cannot_be_read_is_not_checked(template, words):
    found = check_template(tokenizer(template), SPEC)
    assert found["status"] == "not_checked"
    assert words in found["why"]


def test_a_span_that_ends_with_no_declared_terminator_after_it_is_not_checked():
    found = check_template(tokenizer(GLM_STYLE), ReplyEndings(EOS, sequence_end=True))
    assert found["status"] == "not_checked"
    assert "declared" in found["why"]


def test_something_that_is_not_a_tokenizer_is_not_checked():
    assert check_template(object(), SPEC)["status"] == "not_checked"


def test_scan_adds_the_template_check_only_when_asked():
    model = nn.Linear(2, 2)
    plain = tensorquill.scan(model)
    assert "reply_terminator_template" not in [f["check"] for f in plain]
    asked = tensorquill.scan(model, tokenizer=tokenizer(GLM_STYLE), reply_endings=SPEC)
    assert [f["check"] for f in asked[:-1]] == [f["check"] for f in plain]
    assert asked[-1]["check"] == "reply_terminator_template" and asked[-1]["status"] == "found"
    alone = tensorquill.scan(model, tokenizer=tokenizer())
    assert alone[-1]["status"] == "not_checked" and "reply_endings" in alone[-1]["why"]
