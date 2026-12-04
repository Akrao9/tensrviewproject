"""Wave AK, the author's sign-off of Nov 24, 2026 ("Yes, sign all"): the README no longer
says the checkpoint folder's section awaits it. The tests that read the contract page itself went on Dec 4, 2026,
when the contract pages stopped being part of the tests.

Pages only: no behaviour is tested here; `test_checkpoint_safetensors.py` tests what the section says.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "sdk" / "README.md").read_text()


def line_with(text: str, start: str) -> str:
    found = [line for line in text.splitlines() if line.startswith(start)]
    assert len(found) == 1, (start, len(found))
    return found[0]


def test_the_readme_no_longer_says_the_section_awaits_sign_off():
    bullet = line_with(README, "  - **A checkpoint folder** (lane AK-2")
    assert "awaits the author's sign-off" not in bullet
    assert "the contract's section 8, signed Nov 24, 2026" in bullet
