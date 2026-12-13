"""Lane Y2's tests (Nov 20, 2026), L13: `update_spike` compares only the parameters both of the
records it compares name (Python's `detect_update_spikes`, through `build_evidence`).

Until the Rust detectors were retired these were also run on them and held equal; the values asserted
are unchanged. Nothing here needs the server binary or `pyarrow`.
"""

from __future__ import annotations

import math

import pytest

import tensorquill
from tensorquill import evidence as ev

# --- L13: update_spike over the parameters both records name ---------------------------------

def _row(at: int, sizes: dict[str, float], total: float = 1.0, attempt: int = 1) -> dict:
    return {"schema_version": 1, "run_id": "y2-updates", "rank": 0, "attempt": attempt, "step": at,
            "ts": float(at), "grad_norm": total, "update_rms": sizes}


def _quiet(count: int, start: int = 0, **extra: float) -> list[dict]:
    """The largest update moves 0.001 on every step; `extra` are more parameters, held still."""
    return [_row(at, {"big": 0.010 + 0.001 * (at % 2), "small": 0.002, **extra}) for at in range(start, start + count)]


def _spikes(evidence: dict) -> list[dict]:
    return [i for i in evidence["incidents"] if i["kind"] == "update_spike"]


def _judged(records: list[dict], **options) -> list[tuple[str, list[dict]]]:
    """The update spikes `build_evidence` gives, named by the engine that gave them: the Python detectors."""
    return [("python", _spikes(tensorquill.build_evidence(records, **options)))]


def _appears(window: int) -> list[dict]:
    """`window + 2` quiet records of two parameters, then one that names a third with a far larger
    update, on a step whose gradient norm rose (it now counts the third's gradient too)."""
    return _quiet(window + 2) + [_row(window + 2, {"big": 0.010, "small": 0.002, "late": 0.300}, total=5.0)]


@pytest.mark.parametrize("window", [4, 100])
def test_l13_a_parameter_that_appears_raises_no_update_spike_in_python(window):
    records = _appears(window)
    # Without the third parameter the step is quiet; with it the largest update went 0.011 -> 0.3.
    assert ev.detect_update_spikes(records, window=window) is None
    assert _spikes(tensorquill.build_evidence(records, update_window=window)) == []


def test_l13_a_parameter_that_goes_away_raises_none_either():
    # The records before name a parameter with the largest update, moving 0.001 a step (so the
    # baseline is 0.001 over all of them); this one does not name it.
    records = [_row(at, {"big": 0.010 + 0.001 * (at % 2), "small": 0.002, "late": 0.300 + 0.001 * (at % 2)})
               for at in range(6)]
    records.append(_row(6, {"big": 0.010, "small": 0.002}, total=5.0))
    for engine, found in _judged(records, update_window=4):
        assert found == [], engine


def test_l13_a_spike_on_a_parameter_both_records_name_still_fires():
    # The third parameter appears on the same step as a jump of `small`, which both records name.
    records = _quiet(6) + [_row(6, {"big": 0.010, "small": 0.300, "late": 0.900}, total=5.0)]
    found = _judged(records, update_window=4)
    for engine, spikes in found:
        assert len(spikes) == 1, (engine, spikes)
        hit = spikes[0]
        assert (hit["step"], hit["spike_steps"], hit["spike_count"]) == (6, [6], 1), engine
        # R is the largest update over the two parameters both records name: 0.3, not 0.9.
        assert (hit["update_rms"], hit["previous"]) == (0.3, 0.011), engine
        assert hit["change"] == pytest.approx(0.289) and hit["baseline"] == pytest.approx(0.001), engine
        assert [p["name"] for p in hit["parameters"]] == ["small", "big"], engine


def test_l13_after_it_appears_the_new_parameter_is_compared_like_any_other():
    # From the record after it appeared on, both records name it: a jump of its own is a spike.
    # It moves 0.001 a step, and is then the largest on both sides.
    records = _appears(4) + [_row(at, {"big": 0.010, "small": 0.002, "late": 0.300 + 0.001 * (at % 2)})
                             for at in range(7, 11)]
    records.append(_row(11, {"big": 0.010, "small": 0.002, "late": 0.900}, total=5.0))
    for engine, spikes in _judged(records, update_window=4):
        assert [(s["step"], s["update_rms"], s["previous"]) for s in spikes] == [(11, 0.9, 0.3)], engine
        assert spikes[0]["parameters"][0]["name"] == "late", engine


def test_l13_records_that_share_no_parameter_are_not_compared():
    # A record whose parameters are all new is not judged and adds no change to the baseline;
    # the next record is compared with it.
    records = _quiet(6)
    records.append(_row(6, {"other": 5.0}, total=5.0))
    records.append(_row(7, {"other": 5.001}, total=1.0))  # a change of 0.001 joins the baseline
    records.append(_row(8, {"other": 5.3}, total=5.0))  # 0.299 past a baseline of 0.001: flagged
    for engine, spikes in _judged(records, update_window=4):
        assert [(s["step"], s["previous"]) for s in spikes] == [(8, 5.001)], engine


def _grads_row(at: int, sizes: dict[str, float], grads: dict[str, float], clip: float | None = None) -> dict:
    out = _row(at, sizes, total=math.sqrt(math.fsum(v * v for v in grads.values())))
    out["grad_norms"] = grads
    if clip is not None:
        out["clip_grad_norm"] = clip
    return out


@pytest.mark.parametrize("clipped", [False, True])
def test_l13_a_rise_of_the_gradient_alone_flags_nothing(clipped):
    """Since Dec 13, 2026 the gradient's rise does not decide: R moves by an ordinary 0.001 while the whole
    total rises by about 500, carried by a new parameter, and in the second set by a parameter both records name.
    Neither is an update spike; a large gradient whose update stayed bounded is `grad_spike`'s to report."""
    def quiet_row(at):
        grads = {"big": 0.6, "small": 0.8}
        return _grads_row(at, {"big": 0.010 + 0.001 * (at % 2), "small": 0.002}, grads,
                          clip=10.0 if clipped else None)

    records = [quiet_row(at) for at in range(6)]
    grads = {"big": 0.6, "small": 0.8, "late": 500.0}
    # Clipped to a norm of 1: every gradient scaled by one factor, the total before clipping kept.
    if clipped:
        whole = math.sqrt(math.fsum(v * v for v in grads.values()))
        grads = {name: v / whole for name, v in grads.items()}
    records.append(_grads_row(6, {"big": 0.010, "small": 0.002, "late": 0.010}, grads,
                              clip=10.0 * 500.001 if clipped else None))
    for engine, spikes in _judged(records, update_window=4):
        assert spikes == [], engine
    same = [quiet_row(at) for at in range(6)]
    same.append(_grads_row(6, {"big": 0.010, "small": 0.002}, {"big": 0.6, "small": 500.0},
                           clip=10.0 * 500.0 if clipped else None))
    for engine, spikes in _judged(same, update_window=4):
        assert spikes == [], engine


def test_l13_a_spike_with_a_new_parameter_reports_the_shared_gradient_totals():
    records = [_grads_row(at, {"big": 0.010 + 0.001 * (at % 2), "small": 0.002}, {"big": 0.6, "small": 0.8})
               for at in range(6)]
    # `small` jumps and its own gradient rises (0.8 -> 4.8): the shared total goes 1 -> sqrt(0.36 + 23.04).
    records.append(_grads_row(6, {"big": 0.010, "small": 0.300, "late": 0.010},
                              {"big": 0.6, "small": 4.8, "late": 100.0}))
    found = _judged(records, update_window=4)
    for engine, spikes in found:
        (hit,) = spikes
        assert hit["grad_norm"] == pytest.approx(math.sqrt(0.36 + 23.04), rel=1e-12), engine
        assert hit["grad_norm_before"] == pytest.approx(1.0, rel=1e-12), engine
        assert hit["grad_rise"] == pytest.approx(math.sqrt(0.36 + 23.04) - 1.0, rel=1e-12), engine


def test_l13_without_per_parameter_gradients_the_whole_totals_are_compared():
    # A record with no `grad_norms` (or a norm that is not finite) cannot be split: the whole
    # totals are compared, as before the fix.
    records = _quiet(6) + [_row(6, {"big": 0.010, "small": 0.300, "late": 0.010}, total=500.0)]
    for engine, spikes in _judged(records, update_window=4):
        assert [(s["step"], s["grad_norm"]) for s in spikes] == [(6, 500.0)], engine
    with_nan = [_grads_row(at, {"big": 0.010 + 0.001 * (at % 2), "small": 0.002}, {"big": 0.6, "small": 0.8})
                for at in range(6)]
    with_nan.append(_grads_row(6, {"big": 0.010, "small": 0.300, "late": 0.010},
                               {"big": 0.6, "small": 0.8, "late": 500.0}))
    with_nan[-1]["grad_norms"]["small"] = math.nan
    for engine, spikes in _judged(with_nan, update_window=4):
        assert [(s["step"], s["grad_norm"]) for s in spikes] == [(6, with_nan[-1]["grad_norm"])], engine
