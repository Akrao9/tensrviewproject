"""The README's support table ("What has been verified, and on what"): every row is in one of four states, a row
that says it ran on a GPU names the commit and the date it ran at, and the scope lines are there. Read as text.
"""

from __future__ import annotations

import re
from pathlib import Path

from _reader_helpers import flat, section

SDK = Path(__file__).resolve().parents[1]
README = (SDK / "README.md").read_text(encoding="utf-8")
SUPPORT = section(README, "Support: what is captured, and what has been verified")
STATES = ("Run on a GPU", "Tested on CPU only", "Not run", "Not supported")


def verified_rows() -> list[list[str]]:
    """The cells of each row of the table after "What has been verified, and on what"."""
    table = SUPPORT.split("**What has been verified, and on what**", 1)[1]
    rows = [line for line in table.splitlines() if line.startswith("| ")]
    assert rows[0].startswith("| Model | Framework or loop | Hardware | State | Where |"), rows[0]
    return [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in rows[2:]]


def test_every_row_is_in_one_of_the_four_states():
    rows = verified_rows()
    assert len(rows) >= 20
    for cells in rows:
        assert len(cells) == 5, cells
        assert cells[3].startswith(STATES), cells
    states = {next(state for state in STATES if cells[3].startswith(state)) for cells in rows}
    assert states == set(STATES), states


def test_a_row_run_on_a_gpu_names_its_commit_and_date():
    for cells in verified_rows():
        if cells[3].startswith("Run on a GPU") and "run sections after it" not in cells[4] and "Dense model" not in cells[4]:
            assert re.search(r"`[0-9a-f]{7}`", cells[3]), cells
            assert re.search(r"\b(Nov|Dec) \d{1,2}, 2026\b", cells[3]), cells


def test_the_states_and_the_scope_lines_are_said():
    text = flat(SUPPORT)
    for state in STATES:
        assert f'"{state}" means' in text, state
    for words in ("**PyTorch only.**", "**Reinforcement learning is untested.**", 'session.phase("eval")',
                  "**`nn.DataParallel` is not supported**", "**Sending across machines has not been run.**",
                  "Nothing has run on more than one GPU since then"):
        assert words in text, words
    # The page the GPU rows point at is in the repository.
    assert "(../GPU_RUN_SHEET.md)" in SUPPORT and (SDK.parent / "GPU_RUN_SHEET.md").is_file()


def test_both_pages_state_the_megatron_gradient_limit_as_read_from_its_code():
    """Megatron-LM moves each gradient into `main_grad` and sets `.grad` to None; TensorQuill reads the norm from
    `main_grad` there, except under the distributed optimizer, and a 16-bit `main_grad` keeps the loss scale while a
    float32 one is unscaled and clipped in place: checked
    with a stand-in on CPU, the rest a reading of Megatron's code, not a run, stated beside the support table and in
    the guide's Megatron-LM section."""
    guide = (SDK / "RUN_ON_YOUR_JOB.md").read_text(encoding="utf-8")
    megatron = guide.split("### Megatron-LM", 1)[1].split("\n### ", 1)[0]
    for text in (flat(SUPPORT), flat(megatron)):
        for words in ("adds each parameter's gradient into `param.main_grad` and sets `param.grad` to None after backward",
                      "reads the gradient norm from `main_grad` as", "a `.grad` that is there is",
                      "how many parameters were read", "`session.step()` after `optimizer.step()`",
                      "`zero_grad_buffer()` at the start of the next iteration", "`main_param_sharded`",
                      "partly reduced and partly this rank's own", "loss scale", "the same tensor",
                      "`--grad-reduce-in-bf16`", "read as 0",
                      "not on Megatron, which needs CUDA", "Megatron-LM's code at `4b11b8168`", "not from a run"):
            assert words in text, words
