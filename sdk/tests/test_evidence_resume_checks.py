"""What a resume does to the evidence: a resume judged from the loss scale alone is checked, and the batch
hashes of two encodings are not compared across it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import tensorquill
from tensorquill import data_checks as dc
from tensorquill import evidence as ev
from tensorquill import server_detect as sd


# --------------------------------------------------------------------------------------------------
# Lane V3 (wave V): the evidence core's open rows, each held by a test that failed before its fix.
#
# - E3: a resume incident judged from the loss scale alone, while `kind_checks` said the kind was
#   never configured.
# - C16, the Python reader: batch hashes of two encodings were compared with each other.
#
# Most tests need neither `pyarrow` nor the server binary; those that run the Rust detectors are
# skipped without them.
# --------------------------------------------------------------------------------------------------


ROOT = Path(__file__).resolve().parents[2]


def real_binary() -> Path | None:
    named = os.environ.get(sd.BINARY_ENV)
    if named:
        return Path(named)
    target = ROOT / "server" / "target"
    built = [p for p in (target / "debug" / sd.BINARY_NAME, target / "release" / sd.BINARY_NAME) if p.exists()]
    return max(built, key=lambda p: p.stat().st_mtime) if built else None


REAL = real_binary()
try:
    import pyarrow  # noqa: F401

    HAVE_ARROW = True
except ImportError:
    HAVE_ARROW = False
needs_rust = pytest.mark.skipif(REAL is None or not REAL.is_file() or not HAVE_ARROW,
                                reason="needs the server binary and pyarrow")


def moe_records(steps: int = 120) -> list[dict]:
    """One router that collapses at step 60: `moe_imbalance` and `starved_experts` at the defaults."""
    out = []
    for s in range(steps):
        counts = [30, 30, 30, 30] if s < 60 else [118, 1, 1, 0]
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                    "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "moe": {"router": counts},
                    "moe_top_k": {"router": 1}})
    return out


# --- E3: a kind that reports an incident is never `not_configured` ----------------------------------


def scaler_reset() -> list[dict]:
    """The second audit's case: the loss scale goes 64 -> 32, and the resumed attempt starts at 64
    again, with no checkpoint manifest or optimizer snapshot recorded."""
    out = []
    for s in range(10):
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                    "grad_norm": 1.0, "grad_scale": 64.0 if s < 5 else 32.0, "step_skipped": False})
    for s in range(10, 15):
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 2, "step": s, "ts": float(s),
                    "grad_norm": 1.0, "grad_scale": 64.0, "step_skipped": False})
    return out


def _e3_check(evidence: dict) -> None:
    kinds = [i["kind"] for i in evidence["incidents"]]
    assert "resume_incomplete" in kinds
    check = evidence["kind_checks"]["resume_incomplete"]
    assert check["value"] == "checked", check
    # What was reported is not left out of what the evidence says was checked.
    assert "resume_incomplete" not in (ev.kinds_by_value(evidence) or {}).get("not_configured", [])


def test_e3_a_resume_judged_from_the_loss_scale_is_checked_under_the_python_detectors():
    _e3_check(tensorquill.build_evidence(scaler_reset(), detectors="python"))


@needs_rust
def test_e3_a_resume_judged_from_the_loss_scale_is_checked_under_the_rust_detectors():
    _e3_check(tensorquill.build_evidence(scaler_reset(), detectors="rust", server_binary=REAL))


def test_e3_a_kind_without_its_input_and_without_an_incident_stays_not_configured():
    checks = tensorquill.build_evidence(moe_records(), detectors="python")["kind_checks"]
    assert checks["resume_incomplete"]["value"] == "not_configured"


def test_e3_the_loss_scale_is_counted_so_nothing_needs_lifting():
    # E3's count half (lane W3): the loss scale is resume_incomplete's input as well as a checkpoint,
    # so the entry is counted from the records that carry it and is not lifted. Until then it read
    # 0 of 1 records, lifted to checked by the incident with a note saying why.
    records = scaler_reset()
    evidence = tensorquill.build_evidence(records, detectors="python")
    check = evidence["kind_checks"]["resume_incomplete"]
    scaled = sum(1 for r in ev.resolve_attempts(records) if isinstance(r.get("grad_scale"), float))
    assert (check["value"], check["records"], check["records_needed"], check["enough_history"]) == (
        "checked", scaled, 1, True)
    assert "note" not in check
    assert "resume_incomplete" not in ev.kinds_by_value(evidence).get("not_enough_history", {})


def test_e3_a_cross_rank_kind_on_one_ranks_evidence_is_left_as_it_was():
    # The server's status lists duplicate_batches; one rank's evidence cannot compare ranks and
    # keeps calling it not_configured (README, "What was checked"), with the incident listed.
    status = {"schema_version": 1, "summary": "active", "ranks": [{"rank": 0, "state": "active", "last_step": 9}],
              "missing_ranks": [], "duplicate_batches": {"step": 3, "ranks": [0, 1], "duplicated_steps": 1}}
    evidence = tensorquill.build_evidence(moe_records(10), watchdog=status, detectors="python")
    assert "duplicate_batches" in [i["kind"] for i in evidence["incidents"]]
    assert evidence["kind_checks"]["duplicate_batches"]["value"] == "not_configured"


# --- C16: the Python reader compares only batch hashes of one kind --------------------------------

OLD = ["5330bfb822ed0aaf", "cbfa972bd31669cd", "a7e6d0df2f96711a", "59c8f2777acde814", "532459a716ae5134",
       "01ecfdd7d5aceb8e"]
NEW = ["v2:cd09ce7a08834a9e", "v2:a509725585dcb271", "v2:725ba8bc00013ae4", "v2:cfe42ca68a54dd5a",
       "v2:d547b7bb4c4d0e14", "v2:235f294e1bb20aad"]  # the same batches I0..I5, by the writer after C16


def _drawn(attempt: int, steps, hashes) -> list[dict]:
    return [{"schema_version": 1, "run_id": "c16", "rank": 0, "attempt": attempt, "step": s, "ts": float(s),
             "data": {"batches": 1, "batch_hash": h}} for s, h in zip(steps, hashes)]


def test_c16_a_resume_across_the_encoding_change_is_not_compared():
    # The old writer drew I0..I5; the resumed attempt, by the new writer, draws I3..I5 again from step 3.
    records = _drawn(0, range(6), OLD) + _drawn(1, range(3, 6), NEW[3:])
    not_checked: list[dict] = []
    mismatch, _ = dc.detect_resume_state(records, not_checked=not_checked)
    assert mismatch is None  # never a difference
    assert [(i["check"], i["step"]) for i in not_checked] == [("resume_data", 3)]
    assert not_checked[0]["reason"] == "the batch hashes before and after the resume are of different kinds"


def test_c16_a_resume_compares_the_hashes_of_its_own_kind_when_both_are_there():
    # Attempt 0 by the old writer; attempt 1 by the new one ran 3..5 and was cut short; attempt 2
    # resumes at 4 with I4, which attempt 1 drew there in its kind: compared, a match.
    records = _drawn(0, range(6), OLD) + _drawn(1, range(3, 6), NEW[3:]) + _drawn(2, [4, 5], NEW[4:])
    not_checked: list[dict] = []
    mismatch, _ = dc.detect_resume_state(records, not_checked=not_checked)
    assert mismatch is None and [i["step"] for i in not_checked] == [3]
    # And in its kind a different batch is still a difference.
    records = _drawn(0, range(6), OLD) + _drawn(1, range(3, 6), NEW[3:]) + _drawn(2, [4, 5], [NEW[0], NEW[5]])
    mismatch, _ = dc.detect_resume_state(records, not_checked=[])
    assert mismatch is not None and mismatch["changes"][-1]["step"] == 4


@pytest.mark.parametrize("hashes", [OLD, NEW])
def test_c16_hashes_of_one_kind_are_compared_as_before(hashes):
    same = _drawn(0, range(6), hashes) + _drawn(1, range(3, 6), hashes[3:])
    not_checked: list[dict] = []
    assert dc.detect_resume_state(same, not_checked=not_checked)[0] is None and not_checked == []
    other = _drawn(0, range(6), hashes) + _drawn(1, range(3, 6), [hashes[0], *hashes[4:]])
    assert dc.detect_resume_state(other, not_checked=[])[0]["changes"][0]["finding"] == "repeated"


def test_c16_hash_kinds():
    assert dc.hash_kind("5330bfb822ed0aaf") == "" and dc.hash_kind("v2:cd09ce7a08834a9e") == "v2"
    assert dc.hash_kind("v3:x:y") == "v3"


def test_c16_ranks_compared_lists_only_ranks_that_share_a_kind_with_another():
    def rank_rows(rank, hashes):
        return [{**r, "rank": rank} for r in _drawn(0, range(len(hashes)), hashes)]
    # Ranks 0 and 1 by the new writer draw the same batches; rank 2, by the old one, is compared with no one.
    records = rank_rows(0, NEW[:3]) + rank_rows(1, NEW[:3]) + rank_rows(2, OLD[:3])
    found = dc.detect_duplicate_batches(records)
    assert found is not None and found["ranks"] == [0, 1] and found["ranks_compared"] == [0, 1]
    # No two ranks share a kind: nothing is compared, as when no rank has a hash.
    assert dc.detect_duplicate_batches(rank_rows(0, NEW[:3]) + rank_rows(1, OLD[:3])) is None


def test_c16_a_stall_across_kinds_is_a_step_without_a_hash():
    # Three old-writer steps of I0, then the new writer's I0 three times from step 3: the step of
    # the change reads as a step without a hash, so the new writer's stretch starts at step 4.
    records = _drawn(0, range(3), [OLD[0]] * 3) + _drawn(1, range(3, 7), [NEW[0]] * 4)
    found = dc.detect_data_stalled(ev.resolve_attempts(records))
    assert found is None or found["step"] >= 4
    missing = [dict(r, data={"batches": 1}) if r["step"] == 3 else r for r in records]
    assert found == dc.detect_data_stalled(ev.resolve_attempts(missing))


FIXTURE = Path(__file__).parent / "fixtures" / "c16-batch-hash-versions.json"
KINDS_DIFFER = "the batch hashes before and after the resume are of different kinds"


def _without_other_kinds(records: list[dict]) -> list[dict]:
    """`records` with every hash of a kind other than the first hash's taken out: what a reader
    that compares only one kind may see."""
    first = next(r["data"]["batch_hash"] for r in records if (r.get("data") or {}).get("batch_hash"))
    kind = dc.hash_kind(first)
    return [r if dc.hash_kind((r.get("data") or {}).get("batch_hash") or first) == kind
            else {**r, "data": {k: v for k, v in r["data"].items() if k != "batch_hash"}} for r in records]


@pytest.mark.skipif(not FIXTURE.is_file(), reason="lane V2's shared fixture is not in this tree")
def test_c16_the_shared_fixture():
    """Lane V2's fixture, the one both readers are held to: each case's incident, and whether its
    hashes were compared, through `build_evidence(..., detectors="python")` and the rule itself."""
    fixture = json.loads(FIXTURE.read_text())
    assert len(fixture["cases"]) == 11
    for case in fixture["cases"]:
        name, records, detector, want = case["name"], case["records"], case["detector"], case["incident"]
        if detector == "duplicate_batches":
            found = dc.detect_duplicate_batches(ev.resolve_attempts(records))
            compared = bool(dc._ranks_compared(dc._hashed_steps(ev.resolve_attempts(records))))
        else:
            evidence = tensorquill.build_evidence(records, detectors="python")
            hits = [i for i in evidence["incidents"] if i["kind"] == detector]
            assert len(hits) <= 1, name
            found = hits[0] if hits else None
            if detector == "resume_data_mismatch":
                skipped = [i for i in evidence.get("not_checked", ()) if i.get("check") == "resume_data"]
                compared = not any(i.get("reason") == KINDS_DIFFER for i in skipped)
                if not compared:
                    assert skipped == [{"check": "resume_data", "step": skipped[0]["step"], "rank": 0,
                                        "reason": KINDS_DIFFER}], name
                if found is not None:
                    found = {**found, **found["changes"][0]}
            else:
                # Hashes of two kinds are read as missing ones: the verdict is the one-kind reader's.
                one_kind = [i for i in tensorquill.build_evidence(_without_other_kinds(records), detectors="python")
                            ["incidents"] if i["kind"] == detector]
                assert hits == one_kind, name
                compared = all(dc.hash_kind(r["data"]["batch_hash"]) == dc.hash_kind(records[0]["data"]["batch_hash"])
                               for r in records if (r.get("data") or {}).get("batch_hash"))
        assert compared == case["compared"], name
        if want is None:
            assert found is None, name
        else:
            assert found is not None and {k: found.get(k) for k in want} == want, name


def test_c16_a_lone_rank_with_hashes_is_not_listed():
    """Wave AB (STEP_AND_EVIDENCE_CONTRACT.md, section 2): a lone rank was compared with no other
    rank, so it is not among the ranks compared (it was listed before)."""
    lone = [{**r, "rank": 0} for r in _drawn(0, range(3), NEW[:3])]
    assert dc._ranks_compared(dc._hashed_steps(lone)) == []
    assert dc.detect_duplicate_batches(lone) is None
    two_kinds = lone + [{**r, "rank": 1} for r in _drawn(0, range(3), OLD[:3])]
    assert dc._ranks_compared(dc._hashed_steps(two_kinds)) == []
