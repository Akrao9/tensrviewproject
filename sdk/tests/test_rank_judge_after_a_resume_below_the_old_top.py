"""`RankJudge` after a resume below an earlier attempt's last step: the steps the newest attempt writes after it
are judged forward, as they come, through the old attempt's last step and past it; a late row of the replaced
attempt, or a step at or before the newest attempt's last, starts over.

An attempt is newest by when it appears, not by its number (contract 1: an attempt number is an identity, not an
order), so attempt 2 after attempt 3 is the newest too. Until Nov 30, 2026 the same was held for the Rust watcher's
`detect --follow` child; it went with the Rust detectors. Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import json

import pytest

from tensorquill import evidence as ev


def _record(step: int, attempt: int) -> dict:
    return {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
            "grad_norm": 1.0, "grad_norms": {"w": 1.0}}


def _text(evidence: dict) -> str:
    return json.dumps(evidence, sort_keys=True, default=str)


def _full(records: list[dict]) -> str:
    return _text(ev.build_evidence([dict(r) for r in records]))


@pytest.mark.parametrize(("old", "new"), [(1, 2), (3, 2)], ids=["newer-attempt-higher-number", "newer-attempt-lower-number"])
def test_steps_after_a_resume_below_the_old_top_are_judged_forward(old, new):
    records = [_record(s, old) for s in range(101)] + [_record(s, new) for s in range(50, 61)]
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in records]) == "ok"
    assert _text(judge.evidence()) == _full(records)
    for step in range(61, 106):  # through the old attempt's last step (100) and past it
        records.append(_record(step, new))
        assert judge.feed([_record(step, new)]) == "ok", step
        assert _text(judge.evidence()) == _full(records), step
    # A late row of the replaced attempt.
    assert judge.feed([_record(106, old)]) == "start_over"
    assert judge.why == "a row of an attempt that is not the newest"
    assert _text(judge.evidence()) == _full(records), "the evidence stays that of the records judged"


def test_a_step_not_above_the_newest_attempts_last_starts_over():
    records = [_record(s, 1) for s in range(101)] + [_record(s, 2) for s in range(50, 61)]
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in records]) == "ok"
    assert judge.feed([_record(60, 2)]) == "start_over"  # the newest attempt's last step again
    assert judge.why == "a row at or before a step judged"
    fresh = ev.RankJudge()
    assert fresh.feed([*records, _record(60, 2)]) == "ok"
    assert _text(fresh.evidence()) == _full([*records, _record(60, 2)])
