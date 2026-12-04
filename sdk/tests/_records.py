"""The hand-written record sets and the comparison the detector tests share.

Moved here from the server comparison tests on Nov 30, 2026, unchanged, so that they keep a
home that needs neither `pyarrow` nor the server binary when the Rust detectors and their tests go.
`test_streamed_record_sets.py` imports every name back, so each `from test_streamed_record_sets import ...`
works as before; `experiments/rule-selection/allowlist.json` names this module for `everything` and
`moe_edges`. Nothing here builds a Gate 1 record.

`PORTED`, `ATTEMPT_KINDS` and `DATA_KINDS` name the kinds the server's Rust detectors had at commit
9cf4507; `reference` is Python's report of those kinds.
"""

from __future__ import annotations

import math

import tensorquill

ATTEMPT_KINDS = {"repeated_steps", "resume_lr_change"}  # these need more than one attempt
# Read from the `data` and `checkpoint` fields; their own fixtures are in test_data_server.py.
DATA_KINDS = {"resume_data_mismatch", "resume_incomplete", "data_stalled", "epoch_order_repeated"}
PORTED = DATA_KINDS | {
    "moe_imbalance", "starved_experts", "grad_spike", "stalled_weights", "loss_scale_trouble", "activation_spike",
    "activation_drift", "dead_activations", "non_finite", "replica_drift",
} | ATTEMPT_KINDS
RUN = "detect"


def differences(python, rust, path="incidents"):
    """Where two JSON values differ. A NaN or Inf in Python's evidence is `null` in the
    server's file, which is strict JSON."""
    # Read back from Parquet, Python has the strings the capture writes for them.
    if (isinstance(python, float) and not math.isfinite(python)) or (isinstance(python, str) and python in ("nan", "inf", "-inf")):
        return [] if rust is None else [f"{path}: {python!r} != {rust!r}"]
    if isinstance(python, bool) or isinstance(rust, bool):
        return [] if python is rust else [f"{path}: {python!r} != {rust!r}"]
    if isinstance(python, (int, float)) and isinstance(rust, (int, float)):
        same = python == rust if isinstance(python, int) and isinstance(rust, int) else math.isclose(
            python, rust, rel_tol=1e-12, abs_tol=0.0
        )
        return [] if same else [f"{path}: {python!r} != {rust!r}"]
    if isinstance(python, dict) and isinstance(rust, dict):
        out = [f"{path}: keys differ by {sorted(set(python) ^ set(rust))}"] if set(python) != set(rust) else []
        return out + [d for key in set(python) & set(rust) for d in differences(python[key], rust[key], f"{path}.{key}")]
    if isinstance(python, (list, tuple)) and isinstance(rust, list):
        if len(python) != len(rust):
            return [f"{path}: {len(python)} items != {len(rust)}"]
        return [d for i, (a, b) in enumerate(zip(python, rust)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if python == rust else [f"{path}: {python!r} != {rust!r}"]


def reference(records):
    """What Python reports for the kinds the server has."""
    return [i for i in tensorquill.build_evidence(records)["incidents"] if i["kind"] in PORTED]


def record(step: int, attempt: int = 1, run: str = RUN, **values) -> dict:
    return {"schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": step, "ts": float(step), **values}


def wobble(step: int, salt: int = 0) -> float:
    """A repeatable value between 0.9 and 1.1."""
    return 0.9 + ((step * 37 + salt * 11) % 21) / 100


def everything(steps: int = 300) -> list[dict]:
    """A run in which each kind that one attempt can show happens once, among the things
    that must not confuse it: a router that is missing on some steps, one that appears late,
    a run that starts clipping after 20 steps, loss-scaler skips, NaN values, a module with
    no statistics, weight checks that find nothing and a replica check within tolerance."""
    out = []
    for step in range(steps):
        # Router a: top-8 of 32. Experts 9-15 take nearly every token from step 60 to 199. They take 996 each, so
        # the counts sum to 8192 with none below 0 (until Dec 4, 2026 they took 1000 and expert 2's count was -16).
        a = [1024] + [231] * 31
        if 60 <= step < 200:
            a = [1024] + [8] * 31
            for expert in range(9, 16):
                a[expert - 1] = 996
        a[1] += 8192 - sum(a)
        moe = {"a": a}
        stats = {}
        # Router b: top-1 of 8. Expert 8 gets one token in 2,101 throughout: starved.
        if step % 17 != 5:
            moe["b"] = [300 + (step * (e + 3)) % 5 for e in range(7)] + [1]
            if step % 3 == 0:
                stats["b"] = {"diversity": 0.875 + (step % 5) / 1000, "entropy": 1.9}
        # Router c appears at step 100; from step 250 one expert takes everything.
        if step >= 100:
            moe["c"] = [1000, 0, 0, 0] if step >= 250 else [250 + (step % 3), 250, 249, 251]
        grad = wobble(step)
        norms = {"w1": 0.6 * wobble(step, 1), "w2": 0.4 * wobble(step, 2)}
        if 147 <= step <= 150:  # w2 builds up to the spike at step 150
            norms["w2"] *= 1.5 ** (step - 146) * 3
        # Step 25 is five steps after clipping began. Python reads the clipped runs' norm
        # from `clip_grad_norm` alone, so it has five values of history there and says
        # nothing; a stream that kept the 20 steps before clipping would call it a spike.
        if step in (25, 150, 151, 220):
            grad *= 8
            norms["w1"] *= 9 if step == 220 else 1
        values = {
            "moe": moe,
            "moe_top_k": {"a": 8, "b": 1, "c": 1},
            "grad_norm": grad,
            "grad_norms": norms,
            "scalars": {"train/loss": 2.0 - step / 1000, "sometimes_nan": float("nan") if step % 7 == 0 else 1.0},
            "layers": {
                "blk0": {"abs_max": (21.0 if step == 130 else 3.0) * wobble(step, 3), "mean": 0.01, "std": (4.0 if step >= 180 else 1.0) * wobble(step, 4),
                         "zero_frac": 0.0},
                "blk1": {"abs_max": (40.0 if step == 130 else 3.0) * wobble(step, 5), "mean": 0.0, "std": wobble(step, 6),
                         "zero_frac": 0.5 if step >= 210 else 0.01},
                "blk2": {"abs_max": 1.0, "mean": 0.0, "std": None, "zero_frac": 0.0},
            },
        }
        if stats:
            values["moe_stats"] = stats
        if step >= 20:
            values["clip_grad_norm"] = grad * 1.25  # read before clipping, so the spike shows here
        if step == 40:
            values["grad_norm"] = values["clip_grad_norm"] = float("nan")
        if step == 90:  # a skipped step with a huge but finite norm must not count as a spike
            values.update(step_skipped=True, grad_norm=grad * 9, clip_grad_norm=grad * 9)
        if step == 95:
            values.update(step_skipped=True, grad_norm=float("inf"), clip_grad_norm=float("inf"))
        if step == 40:  # the capture writes a NaN statistic as this string
            values["layers"]["blk2"]["mean"] = "nan"
        # A loss scaler from step 60: twelve skipped steps in a row from 262, the tenth at 271.
        if step >= 60 and "step_skipped" not in values:
            values.update(step_skipped=262 <= step < 274, grad_scale=65536.0 / (2 ** max(0, min(step, 273) - 261)))
        # A weight check every five steps. w1 is unchanged on two checks, then changes, then
        # is unchanged on two more: never three in a row. w2 stops changing at step 230, and
        # the check at 235 has no gradient for it, which neither counts nor starts it over.
        if step % 5 == 0:
            values["weights_unchanged"] = (["w1"] if step in (50, 55, 65, 70) else []) + (["w2", "frozen"] if step >= 230 else [])
            values["optimizer_ownership"] = {"state": "known", "unheld": ["w2", "frozen"], "unheld_count": 2}
            if step == 235:
                del values["grad_norms"]["w2"]
        # A replica check every 25 steps: inside the tolerance until step 175, where one
        # parameter is apart (an older record, with two values) and one is not finite.
        if step % 25 == 0:
            values["replica_spread"] = {"w1": [0.0, 0.0, 0.0], "w2": [5e-7, 0.0, 1e-9]}
            if step == 175:
                values["replica_spread"] = {"w1": [2e-6, 0.0], "w2": [0.0, float("nan"), 0.0], "w3": [1e-7, 1e-7, 1e-7]}
        out.append(record(step, **values))
    return out


def one_parameter(steps: int = 400) -> list[dict]:
    """What only a parameter's own history shows. Gradients: `small` holds about 0.2% of the
    total norm and is 100 times its size from step 250, which moves the total 1.02 times; before
    that it is 40 times its size for one step and for two steps in a row, which is ordinary
    (the two are still inside its window at step 250, and must not be in its median);
    `a_tiny` is 60 times its size from the same step, so the two are listed by ratio, not by
    name; `other` is high for exactly three steps much later, after the incident is already made.
    Weights, checked every 10 steps: `norm_a` and `norm_b` never change (low-precision weights
    near 1.0), `frozen` trains and then stops at step 200, `late` stops at step 300,
    `flicker` is unchanged on two checks at a time, never three, and `a_idle` never changes but
    has no gradient until step 200, so it stalls on the same check as `frozen` and is listed
    after it although it comes first in the record."""
    out = []
    for step in range(steps):
        norms = {"a_idle": 0.3 * wobble(step, 9) if step >= 200 else 0.0, "a_tiny": 0.01 * wobble(step, 10),
                 # No two of `small`'s norms are equal, and of the two that the excursion at steps 230
                 # and 231 would push out of its window one is low and one high, so letting the
                 # excursion into the median changes the median at step 250.
                 "big": 10.0 * wobble(step, 1), "small": 0.02 * wobble(step, 27) * (1 + step / 9973), "other": 0.5 * wobble(step, 3),
                 "norm_a": 0.1 * wobble(step, 4), "norm_b": 0.1 * wobble(step, 5), "frozen": 1.0 * wobble(step, 6),
                 "late": 1.0 * wobble(step, 7), "flicker": 1.0 * wobble(step, 8)}
        if step == 60 or step in (230, 231) or step >= 250:
            norms["small"] *= 40.0 if step < 250 else 100.0
        if step >= 250:
            norms["a_tiny"] *= 60.0
        if 330 <= step < 333:
            norms["other"] *= 30.0
        values = {"grad_norms": norms, "grad_norm": math.sqrt(sum(v * v for v in norms.values()))}
        if step % 4 != 2:  # logged on most steps: not on step 250, where the spike is dated, but on 252, which makes it
            values["scalars"] = {"train/loss": 3.0 - step / 1000}
        if step % 10 == 9:
            unchanged = ["a_idle", "norm_a", "norm_b"]
            if step >= 200:
                unchanged.append("frozen")
            if step >= 300:
                unchanged.append("late")
            if step % 30 != 29:
                unchanged.append("flicker")
            if step > 9:  # the first check has nothing to compare with
                values["weights_unchanged"] = unchanged
            values["optimizer_ownership"] = {"state": "known", "unheld": ["late"], "unheld_count": 1}
            values["weight_dtypes"] = {"bfloat16": 10}
        out.append(record(step, **values))
    return out


def moe_edges(steps: int = 30) -> list[dict]:
    """Two MoE rules the long run does not reach: a top-k router that collapses before it
    has a baseline (attributed by share), and dead experts with no expert overloaded."""
    out = []
    for step in range(steps):
        early = [500] * 4 + [0] * 12 if 3 <= step < 6 else [125] * 16  # top-4 of 16
        quiet = [300, 301, 299, 300, 300, 300, 0, 0] if step >= 12 else [225] * 8  # top-1 of 8
        out.append(record(step, moe={"early": early, "quiet": quiet}, moe_top_k={"early": 4, "quiet": 1}))
    return out


def routing_entropy(steps: int = 60) -> list[dict]:
    """A router's token entropy (`routing_entropy_collapse`, written with `init(token_entropy=True)`): routers "a"
    (8 experts) and "b" (16) over two attempts, and "c", which the capture refused for it.

    - "a" holds a share near 0.8, then falls to 0.3 on steps 25 to 28: raised at 25, confirmed at 27;
    - "b" holds a share near 0.7 and falls to 0.3 on steps 15 and 16 only, two in a row: not raised;
    - "b"'s mean on step 33 is NaN: that step is not judged, and is named under `not_checked`;
    - "c" is named under `token_entropy_refused` on the first record, so the kind names it and stays `checked`;
    - the second attempt, from step 40, starts each baseline again: "a" falls to 0.35 on steps 45 to 47, among
      the first ten records of that attempt, which only fill its new baseline."""
    out = []
    for step in range(steps):
        attempt = 1 if step < 40 else 2
        share_a = 0.3 if 25 <= step <= 28 else 0.35 if 45 <= step <= 47 else 0.8 + (wobble(step) - 1.0) / 10
        share_b = 0.3 if step in (15, 16) else 0.7 + (wobble(step, 1) - 1.0) / 10
        mean_b = math.nan if step == 33 else share_b * math.log(16)
        values = {
            "moe": {"a": [100] * 8, "b": [50] * 16, "c": [200] * 4},
            "moe_top_k": {"a": 2, "b": 2, "c": 2},
            "lr": [1e-3],
            "token_entropy": {"a": {"mean": share_a * math.log(8), "tokens": 400},
                              "b": {"mean": mean_b, "tokens": 400}},
        }
        if step == 0:
            values["token_entropy_refused"] = {"c": "its chosen experts are read through its indices= function, not "
                                                    "from its logits"}
        out.append(record(step, attempt, **values))
    return out


def edges() -> dict[str, list[dict]]:
    """Short runs, each for one rule the long run does not reach."""
    def run(name, steps, **by_step):
        out = []
        for step in range(steps):
            values = {"grad_norm": 1.0, "grad_norms": {"w1": 0.6, "w2": 0.4}, "layers": {"blk": {"std": 1.0, "abs_max": 2.0, "zero_frac": 0.0}}}
            for key, give in by_step.items():
                value = give(step)
                if value is not None:
                    values[key] = value
            out.append(record(step, run=name, **values))
        return out

    nan, inf = float("nan"), float("inf")
    return {
        # A parameter's own norm is named, and then the total is not.
        "bad-parameter": run("bad-parameter", 8, grad_norm=lambda s: nan if s == 5 else 1.0,
                             grad_norms=lambda s: {"w1": 0.6, "w2": -inf if s == 5 else 0.4}),
        # On a skipped step only the activations are read, and Inf there is still reported.
        "skipped": run("skipped", 8, step_skipped=lambda s: s in (2, 6), grad_norm=lambda s: inf if s in (2, 6) else 1.0,
                       grad_norms=lambda s: {"w1": inf if s == 2 else 0.6},
                       layers=lambda s: {"blk": {"std": 1.0, "abs_max": "inf" if s == 6 else 2.0, "zero_frac": 0.0, "mean": 0.0}}),
        # A loss scale under 1 before any run of skips; a NaN scale is not a low one.
        "low-scale": run("low-scale", 8, step_skipped=lambda s: s == 1, grad_scale=lambda s: nan if s == 2 else (0.5 if s >= 4 else 4.0)),
        # Stalled weights when the capture could not tell who holds the parameters, on checks
        # that are not on every step; a step with a non-finite total is left out, not a reset.
        "unknown-owner": run("unknown-owner", 12, weights_unchanged=lambda s: ["w1"] if s % 2 == 0 else None,
                             grad_norm=lambda s: nan if s == 4 else 1.0,
                             optimizer_ownership=lambda s: {"state": "unknown", "reason": "optimizer hooks are off (auto_step=False)"}),
        "no-owner-recorded": run("no-owner-recorded", 6, weights_unchanged=lambda s: ["w1", "w2"]),
        # A gradient of zero is not a stalled parameter.
        "zero-gradient": run("zero-gradient", 6, weights_unchanged=lambda s: ["w1"], grad_norms=lambda s: {"w1": 0.0, "w2": 0.4}),
        "apart": run("apart", 6, replica_spread=lambda s: {"w1": [0.0, 0.0, 3e-6 if s == 3 else 0.0]} if s % 3 == 0 else None),
    }
