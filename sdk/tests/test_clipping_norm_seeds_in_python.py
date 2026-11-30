"""BUG-09 over thirty generated runs: which gradient series a run is judged on, through the Python detectors alone.

Lane 4H added this file on Nov 30, 2026. `test_evidence_unreadable_fields.py::test_bug09_thirty_seeds_both_engines_agree_on_the_gradient_kinds`
held these thirty runs only as "both engines agree", and is skipped without `TENSORQUILL_SERVER_BIN`. Here each
run's verdict is held to what its own drawing says, as `build_evidence` gave it on Nov 30, 2026 at commit 9cf4507
(where both engines agreed): the one spike is found at the step it was drawn at, no update spike is found, both
kinds are checked, and the gradient trend is read from `clip_grad_norm` exactly when the run clips, with the trend's
values written out (to 1e-12). A null `clip_grad_norm` does not switch a run that does not clip (BUG-09); in a
run that clips it, and a skipped step, each leave one point out of the trend.

Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import random

import pytest

from tensorquill import evidence


def _random_run(seed: int) -> list[dict]:
    """Copied unchanged from test_evidence_unreadable_fields.py (Nov 30, 2026)."""
    draw = random.Random(seed)
    clips = seed % 5 == 4
    spike, null_at = draw.randrange(20, 55), draw.randrange(0, 60) if seed % 3 == 0 else None
    rows = []
    for step in range(60):
        total = (25.0 if step == spike else 1.0) * (1 + draw.uniform(-0.05, 0.05))
        row = {"run_id": "r", "rank": 0, "step": step, "grad_norms": {"w": total * 0.8, "b": total * 0.2},
               "update_rms": {"w": 0.01 * total * (1 + draw.uniform(-0.02, 0.02)), "b": 0.001}, "lr": [0.01]}
        if clips:
            row.update(grad_norm=None, clip_grad_norm=total)
        else:
            row["grad_norm"] = total
        if step == null_at:
            row["clip_grad_norm"] = None
        if step == 40 and seed % 4 == 1:
            row["step_skipped"] = True
        rows.append(row)
    return rows


# Each seed's gradient trend, as build_evidence gave it on Nov 30, 2026: (first, last, growth, per_100_steps).
TREND = {
    0: (1.013284461540786, 1.0054432401216684, 0.9922615793326245, -0.0193460516684388),
    1: (1.0091153435001303, 1.0040109557088386, 0.9949417201669067, -0.012337267885593452),
    2: (0.993462429079618, 0.9857278101077822, 0.9922144826563785, -0.019463793359053988),
    3: (1.0010291216997642, 1.0020600138936886, 1.0010298323710842, 0.002574580927710449),
    4: (0.9824582332818752, 1.0072272908339273, 1.0252113084434253, 0.06302827110856328),
    5: (1.0148974553136925, 0.9993564198420832, 0.984687087951358, -0.03734856597229777),
    6: (1.0051334259046865, 0.9979641666507628, 0.9928673556473651, -0.01783161088158728),
    7: (0.999866105620993, 1.0020167043173036, 1.002150886687948, 0.005377216719870053),
    8: (0.9878390545332667, 0.9947697118394594, 1.007015978234903, 0.017539945587257834),
    9: (0.9952020920450025, 0.992500702029357, 0.9972855864781247, -0.00662052078506163),
    10: (0.994286010286671, 0.9957759796572627, 1.0014985319668352, 0.003746329917088379),
    11: (1.0118543642789042, 1.0094644882252664, 0.9976381225025985, -0.005904693743503714),
    12: (1.0020755915326252, 1.0241686765528046, 1.0220473237816212, 0.05511830945405326),
    13: (1.0155252077559829, 1.0145091959034367, 0.9989995207949675, -0.00244019318300613),
    14: (0.999144352538115, 1.0025824670213612, 1.0034410588164888, 0.008602647041221986),
    15: (0.9963718318465672, 0.9940061295725127, 0.9976256833057292, -0.00593579173567711),
    16: (0.9966975774382312, 0.9905319092688819, 0.9938139027234353, -0.015465243191411734),
    17: (0.9919566424581288, 1.0324447784472126, 1.040816437186964, 0.09955228582186325),
    18: (1.0034788927773817, 0.9997836135401768, 0.9963175316752529, -0.009206170811867547),
    19: (1.0026967147943022, 1.0046627614690538, 1.001960759066768, 0.0049018976669202895),
    20: (0.9771649934273485, 0.9868863393956374, 1.009948520499278, 0.024871301248195147),
    21: (0.9979100472057452, 0.9983172923754386, 1.0004080980754064, 0.000995361159528068),
    22: (0.9939521581803928, 0.9817226538903494, 0.987696083569624, -0.03075979107594004),
    23: (1.0081328239562977, 1.0055979388728957, 0.9974855643788543, -0.006286089052864293),
    24: (0.9991310035729033, 1.0078749996730023, 1.0087516012102822, 0.021879003025705317),
    25: (1.004207325109893, 1.0171096406627371, 1.0128482587511818, 0.03133721646629706),
    26: (1.0064081959752544, 0.9965736889930814, 0.9902281131835945, -0.024429717041013748),
    27: (1.0039923765995962, 1.0057119010542932, 1.0017126867641375, 0.004281716910343624),
    28: (0.997452431341378, 0.9989528025583556, 1.0015042032781052, 0.0037605081952628897),
    29: (0.9919616869360804, 0.9889380135661742, 0.9969518244406741, -0.007434574534941284),
}


@pytest.mark.parametrize("seed", range(30))
def test_bug09_the_drawn_spike_is_found_on_the_series_the_run_records(seed):
    spike = random.Random(seed).randrange(20, 55)
    clips, skipped, null = seed % 5 == 4, seed % 4 == 1, seed % 3 == 0
    built = evidence.build_evidence(_random_run(seed), detectors="python")
    assert [(i["kind"], i["step"]) for i in built["incidents"] if i["kind"] in ("grad_spike", "update_spike")] == [
        ("grad_spike", spike)]
    assert {k: built["kind_checks"][k]["value"] for k in ("grad_spike", "update_spike")} == {
        "grad_spike": "checked", "update_spike": "checked"}
    trend = built["gradient_trend"]
    assert trend["series"] == ("clip_grad_norm" if clips else "grad_norm")
    assert (trend["first_step"], trend["last_step"]) == (0, 59)
    assert trend["points"] == 60 - skipped - (clips and null)
    first, last, growth, per_100_steps = TREND[seed]
    assert (trend["first"], trend["last"], trend["growth"], trend["per_100_steps"]) == (
        pytest.approx(first, rel=1e-12), pytest.approx(last, rel=1e-12), pytest.approx(growth, rel=1e-12),
        pytest.approx(per_100_steps, rel=1e-12))
