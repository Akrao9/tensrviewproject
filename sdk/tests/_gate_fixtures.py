"""`GATE_FIXTURES`: the seven Gate 1 fixtures' records, made by the bake-off's own generator
(`experiments/moe-bakeoff/generate.py`) when this module is imported. Its `artifacts` folder is not in the
repository, so nothing here reads it. Empty when the experiment is not in this checkout.

Importing this module builds Gate 1's held-out records (unseen-1 to unseen-6), so the rule-selection allowlist
(`experiments/rule-selection/allowlist.json`) keeps it off as an import. Not a test module.
"""

from __future__ import annotations

import sys
from pathlib import Path

BAKEOFF = Path(__file__).resolve().parents[2] / "experiments" / "moe-bakeoff"


def gate_fixtures() -> dict[str, list[dict]]:
    """The seven Gate 1 fixtures' records, by fixture name."""
    if not (BAKEOFF / "generate.py").exists():
        return {}
    sys.path.insert(0, str(BAKEOFF))
    try:
        import generate
    finally:
        sys.path.remove(str(BAKEOFF))
    return {name: fixture.records() for name, fixture in generate.BY_NAME.items()}


GATE_FIXTURES = gate_fixtures()
