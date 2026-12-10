"""Writes `cases.json`: the shared cases of `routing_entropy_collapse` (a router's token entropy, recorded with
`init(token_entropy=True)`), read by `sdk/tests/test_routing_entropy_rule.py`.

The rule, as `evidence._RoutingEntropy` builds it: a router's share on a record is its `token_entropy` mean over
ln(n_experts), n_experts its `moe` size. Its baseline is the median of its last 50 records that were not flagged,
once 10 exist; a record at or below 0.5 times a baseline above 0 is flagged and kept out of the baseline; three
flagged in a row raise the incident, dated at the first and confirmed at the third; a new attempt starts the
baseline again. What could not be judged is the `token_entropy` entry of `not_checked`; with some router read the
kind stays `checked` (`routers_read` above 0), with none it is `unavailable`. A run with no `token_entropy` and
no refusal reads `not_configured`.

Every case is `records` and `expected`, written by hand from the rule, not by running it: the incidents (numbers to
1e-12), the kind's check (value, records, enough history) and the `not_checked` entry (None for none). The cases
whose router the capture refuses also carry `capture`: the router a toy model is built with (its number of experts,
its top_k, whether it is read through `indices=`, whether it is given `logits=` (`logits`, absent for no), and what
its hooked module returns) and a phrase its
`token_entropy_refused` reason holds, so the capture test builds that router and checks the capture's own words;
their records carry the reason as the capture writes it.

    python make_cases.py
"""

import json
import math
from pathlib import Path

N = 8  # experts of the router "r"
TOKENS = 800
RUN = "entropy"
FIX = ("to have it read, name in its place a module whose output is the router's logits (an nn.Linear gate inside "
       "it), with no indices=: routers={'<that module>': tensorquill.Router(8, 2)}, or keep it and give it two "
       "functions of its output, indices= returning the chosen expert ids and logits= returning its pre-softmax "
       "logits of width 8: tensorquill.Router(8, 2, indices=..., logits=...)")
FIX_SIGMOID = ("to have it read, name in its place a module whose output is the router's logits (an nn.Linear gate "
               "inside it), with no indices=: routers={'<that module>': tensorquill.Router(8, 2, scoring='sigmoid')}, "
               "or keep it and give it two functions of its output, indices= returning the chosen expert ids and "
               "logits= returning its pre-sigmoid logits of width 8: tensorquill.Router(8, 2, indices=..., "
               "logits=..., scoring='sigmoid')")


def record(step, share=None, attempt=1, sizes=N, extra=None, **more):
    """One step of a router "r" of `sizes` experts (8 unless given), top-2, its token entropy at `share` of ln(8)
    (none when None), or the entry `extra` as given."""
    out = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
           "lr": [1e-3], "moe": {"r": [TOKENS * 2 // sizes] * sizes}, "moe_top_k": {"r": min(2, sizes)}, **more}
    if share is not None:
        out["token_entropy"] = {"r": {"mean": share * math.log(N), "tokens": TOKENS}}
    if extra is not None:
        out["token_entropy"] = {"r": extra}
    return out


def shown(steps):
    """How the entry names a router's steps not judged, `steps` listed by hand: in words, the first five and the last
    (`step 15`, `steps 15 and 16`, `steps 0, 1, 2, 3, 4, ... and 14`), and as `steps_not_judged_at`."""
    words = [str(step) for step in steps[:5]]
    if len(steps) > 5:
        words.append(("... and " if len(steps) > 6 else "") + str(steps[-1]))
    if len(words) == 1:
        text = f"step {words[0]}"
    elif words[-1].startswith("..."):
        text = f"steps {', '.join(words[:-1])}, {words[-1]}"
    else:
        text = f"steps {', '.join(words[:-1])} and {words[-1]}"
    return text, {"first": steps[:5], "last": steps[-1]}


def named(router, reason, steps, step=None, read=1, routers=None):
    """The entry naming `router` with `reason`, not judged at `steps` (every step not judged from its first, for any
    cause, counted beside them)."""
    text, at = shown(steps)
    count = f"{len(steps)} recorded step{'s' if len(steps) != 1 else ''}"
    out = {"check": "token_entropy", "kinds": ["routing_entropy_collapse"], "routers": routers or [router],
           "routers_read": read, "reason": f"{reason} (not judged, for any cause, on {count} from its first: {text})",
           "steps_not_judged": {router: len(steps)}, "steps_not_judged_at": {router: at}}
    if step is not None:
        out["step"] = step
    return out


def not_judged(steps):
    """The entry for router "r" whose records at `steps` carried a mean the rule cannot judge, r read on the others."""
    count = len(steps)
    return named("r", f"router r: {count} record{'s' if count != 1 else ''} carried a token entropy that was not a "
                      "mean entropy over its experts (a finite number from 0 to ln n_experts, over a whole number of "
                      f"tokens), so {'those steps were' if count != 1 else 'that step was'} not judged", steps,
                 step=steps[0])


def run(shares, attempts=None, first=0):
    return [record(first + i, share, attempt=(attempts[i] if attempts else 1)) for i, share in enumerate(shares)]


def check(value, records):
    return {"value": value, "records": records, "enough_history": records >= 13}


def incident(step, confirmed, share, baseline, baseline_records, n_experts=N):
    """The incident as the rule gives it for router "r": its numbers at the first flagged record. Every baseline in
    these cases holds one value, so its median absolute deviation is 0 and no score is given."""
    return {"kind": "routing_entropy_collapse", "class": "anomaly", "step": step, "confirmed_step": confirmed,
            "router": "r", "share": share, "baseline": baseline, "ratio": share / baseline, "n_experts": n_experts,
            "baseline_records": baseline_records, "score": None, "score_note": "no_dispersion", "consecutive": 3,
            "routers": [{"router": "r", "share": share, "baseline": baseline, "ratio": share / baseline,
                         "n_experts": n_experts, "baseline_records": baseline_records, "score": None,
                         "score_note": "no_dispersion"}],
            "routers_total": 1}


def silent(steps, total, router="r"):
    """The entry for a router read on its other steps and not judged at `steps` of the `total` recorded steps from
    its first (absent, or marked as read from no token): no other reason, so no step is named as the entry's."""
    text, at = shown(steps)
    return {"check": "token_entropy", "kinds": ["routing_entropy_collapse"], "routers": [router], "routers_read": 1,
            "reason": f"router {router} was not judged on {len(steps)} of the {total} recorded steps from its first "
                      f"(absent there, or read from no token), at {text}", "steps_not_judged": {router: len(steps)},
            "steps_not_judged_at": {router: at}}


def gap(steps, other=False):
    """`steps` recorded steps on which router "r" is not judged: marked as read from no token, or, with `other`,
    absent while a router "s" of 8 experts is judged at 0.8."""
    out = []
    for i in range(steps):
        if other:
            row = record(14 + i)
            row["moe"]["s"], row["moe_top_k"]["s"] = [200] * N, 2
            row["token_entropy"] = {"s": {"mean": 0.8 * math.log(N), "tokens": TOKENS}}
        else:
            row = record(14 + i, extra={"mean": None, "tokens": 0, "called": True})
        out.append(row)
    return out


def refused(why, records=0):
    """The `not_checked` entry of a run whose one router the capture refused, at step 0: nothing read."""
    return {"check": "token_entropy", "kinds": ["routing_entropy_collapse"], "routers": ["r"], "routers_read": 0,
            "reason": f"router r is not read: {why}", "step": 0}


def refused_run(why, steps=20):
    """A run whose router "r" is counted and whose token entropy the capture refused on its first record."""
    out = run([None] * steps)
    out[0]["token_entropy_refused"] = {"r": why}
    return out


ONE_EXPERT = "it has 1 expert, and a token's entropy over fewer than two says nothing"
THROUGH_INDICES = ("its chosen experts are read through its indices= function, not from its logits, and "
                   f"token_entropy reads only a router whose hooked module's output is its logits or that is given logits=: {FIX}")
ROUTING_MAP = ("its output at step 0 held a routing map, not logits, and token_entropy reads only a router whose "
               f"hooked module's output is its logits or that is given logits=: {FIX}")
NO_LOGITS = ("its output at step 0 did not provide a usable logits tensor of width 8, so token_entropy cannot read it: "
             f"{FIX}")
PROBABILITIES = ("its output reads as probabilities, not logits: at step 0 every token's row was non-negative and "
                 "summed to 1 within its dtype's rounding, and the entropy of a softmax of probabilities is near uniform whatever "
                 f"the router does: {FIX}")
SIGMOID_SCORES = ("its output reads as probabilities, not logits: at step 0 every value of every token's row lay "
                  "within [0, 1], as sigmoid scores do, and normalised sigmoids of values in [0, 1], each between 0.5 "
                  f"and 0.731, are near uniform whatever the router does: {FIX_SIGMOID}")

# Flagged records kept out of the baseline: ten at 0.8, then fifteen times two at 0.35 (flagged) and one at 0.8,
# then three at 0.3. Kept out, the baseline is twenty-five records at 0.8 and the last three are raised. Were the
# flagged ones in it, its last fifty would be twenty at 0.8 and thirty at 0.35, a median of 0.35, and 0.3 is not
# at or below half of that.
KEPT_OUT = [0.8] * 10 + [0.35, 0.35, 0.8] * 15 + [0.3] * 3

CASES = {
    "entropy_steady_router_quiet": {
        "about": "A router whose share stays at 0.8 for 30 records: nothing raised, checked with enough history.",
        "records": run([0.8] * 30),
        "expected": {"incidents": [], "check": check("checked", 30), "not_checked": None},
    },
    "entropy_collapse_sustained_three": {
        "about": "Twelve records at 0.8 make the baseline; three at 0.3 in a row (0.375 of it) are raised, dated at "
                 "the first (step 12) and confirmed at the third (step 14).",
        "records": run([0.8] * 12 + [0.3] * 3),
        "expected": {"incidents": [incident(12, 14, 0.3, 0.8, 12)], "check": check("checked", 15), "not_checked": None},
    },
    "entropy_collapse_two_records_not_raised": {
        "about": "Two records at 0.3 and the router back at 0.8: two in a row is not three, nothing raised.",
        "records": run([0.8] * 12 + [0.3] * 2 + [0.8] * 5),
        "expected": {"incidents": [], "check": check("checked", 19), "not_checked": None},
    },
    "entropy_short_history_not_enough": {
        "about": "Nine records at 0.8, then three at 0.3: the first of them fills the tenth place of the baseline, so "
                 "only two are judged and flagged. Twelve records, one short of the thirteen the kind needs.",
        "records": run([0.8] * 9 + [0.3] * 3),
        "expected": {"incidents": [], "check": check("checked", 12), "not_checked": None},
    },
    "entropy_uniform_router_quiet": {
        "about": "A router that stays uniform over its experts (share 1.0) is never raised.",
        "records": run([1.0] * 30),
        "expected": {"incidents": [], "check": check("checked", 30), "not_checked": None},
    },
    "entropy_one_expert_refused": {
        "about": "A router with one expert has no entropy to judge: the capture refuses it, nothing is read, and the "
                 "kind is unavailable.",
        "capture": {"n_experts": 1, "top_k": 1, "indices": False, "output": "logits", "phrase": ONE_EXPERT},
        "records": refused_run(ONE_EXPERT),
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": refused(ONE_EXPERT)},
    },
    "entropy_indices_router_logits_first_read": {
        "about": "A router given with indices= whose output holds its logits first, (logits, weights, ids), as "
                 "current Hugging Face routers return. Its first floating-point tensor of the experts' width is not "
                 "taken for its logits, since nothing is guessed from shapes: it is refused with how to name its "
                 "logits module, and the kind is unavailable.",
        "capture": {"n_experts": 8, "top_k": 2, "indices": True, "output": "logits_weights_ids",
                    "phrase": THROUGH_INDICES},
        "records": refused_run(THROUGH_INDICES),
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": refused(THROUGH_INDICES)},
    },
    "entropy_indices_router_no_logits_refused": {
        "about": "A router given with indices= whose output holds only the chosen ids: refused for the same reason.",
        "capture": {"n_experts": 8, "top_k": 2, "indices": True, "output": "ids", "phrase": THROUGH_INDICES},
        "records": refused_run(THROUGH_INDICES),
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": refused(THROUGH_INDICES)},
    },
    "entropy_logits_function_found_none_refused": {
        "about": "A router given indices= and logits= whose output holds no logits, (ids, weights), as DeepSeek-V3's "
                 "router returns on transformers 4.51 to 4.57: its loads are counted from the ids, and its token "
                 "entropy is refused at the first step its logits= found none, never written as zeros; the kind is "
                 "unavailable.",
        "capture": {"n_experts": 8, "top_k": 2, "indices": True, "logits": True, "output": "ids_weights",
                    "phrase": NO_LOGITS},
        "records": refused_run(NO_LOGITS),
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": refused(NO_LOGITS)},
    },
    "entropy_routing_map_refused": {
        "about": "A router given with no indices= whose output is Megatron's (probabilities, routing map): its counts "
                 "come from the map and it has no logits, so its token entropy is refused at the first step.",
        "capture": {"n_experts": 8, "top_k": 2, "indices": False, "output": "probs_routing_map", "phrase": ROUTING_MAP},
        "records": refused_run(ROUTING_MAP),
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": refused(ROUTING_MAP)},
    },
    "entropy_probabilities_refused": {
        "about": "A router given with no indices= whose output is already a softmax: every token's row reads as "
                 "probabilities, so it is refused (the guard for probabilities) and nothing is read.",
        "capture": {"n_experts": 8, "top_k": 2, "indices": False, "output": "probabilities", "phrase": PROBABILITIES},
        "records": refused_run(PROBABILITIES),
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": refused(PROBABILITIES)},
    },
    "entropy_sigmoid_scores_refused": {
        "about": "A router given scoring='sigmoid' whose logits= function finds its sigmoid scores, not its logits, "
                 "where DeepSeek-V3's router returns its logits: "
                 "every value of every token's row lies within [0, 1], so it is refused (the guard for sigmoid "
                 "scores) and nothing is read.",
        "capture": {"n_experts": 8, "top_k": 2, "indices": True, "logits": True, "scoring": "sigmoid",
                    "output": "scores_weights_ids", "phrase": SIGMOID_SCORES},
        "records": refused_run(SIGMOID_SCORES),
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": refused(SIGMOID_SCORES)},
    },
    "entropy_field_absent_not_configured": {
        "about": "Routers counted and no token entropy asked for: not configured, nothing listed, the run healthy.",
        "records": run([None] * 20),
        "expected": {"incidents": [], "check": check("not_configured", 0), "not_checked": None},
    },
    "entropy_new_attempt_baseline": {
        "about": "Twelve records at 0.8 in attempt 1, then three at 0.3 in attempt 2: the new attempt "
                 "starts the baseline again, so they fill it and nothing is raised. In one attempt the same shares "
                 "are raised (entropy_collapse_sustained_three).",
        "records": run([0.8] * 12 + [0.3] * 3, attempts=[1] * 12 + [2] * 3),
        "expected": {"incidents": [], "check": check("checked", 15), "not_checked": None},
    },
    "entropy_flagged_kept_out_of_baseline": {
        "about": "Ten records at 0.8, then fifteen times two flagged at 0.35 and one at 0.8, then three at 0.3: the "
                 "flagged records stay out of the baseline (twenty-five at 0.8), so the last three are raised. With "
                 "them in, its last fifty would have a median of 0.35 and nothing would be raised.",
        "records": run(KEPT_OUT),
        "expected": {"incidents": [incident(55, 57, 0.3, 0.8, 25)], "check": check("checked", 58), "not_checked": None},
    },
    "entropy_negative_mean_not_judged": {
        "about": "Fifteen records at 0.8, then one whose mean is below 0: no entropy is negative, so that step is not "
                 "judged and is named, the router read on the others (the kind stays checked).",
        "records": run([0.8] * 15) + [record(15, extra={"mean": -0.1, "tokens": TOKENS})],
        "expected": {"incidents": [], "check": check("checked", 15), "not_checked": not_judged([15])},
    },
    "entropy_mean_above_log_n_not_judged": {
        "about": "One record whose mean is above ln(8), the most an entropy over eight experts can be: not judged.",
        "records": run([0.8] * 15) + [record(15, extra={"mean": 1.1 * math.log(N), "tokens": TOKENS})],
        "expected": {"incidents": [], "check": check("checked", 15), "not_checked": not_judged([15])},
    },
    "entropy_nan_and_infinite_means_not_judged": {
        "about": "Two records whose mean is NaN (a row of the router's logits all -inf, or holding +inf, has no "
                 "distribution) and infinite, as the capture's file spells them: neither is judged, both are named.",
        "records": run([0.8] * 15) + [record(15, extra={"mean": "nan", "tokens": TOKENS}),
                                       record(16, extra={"mean": "inf", "tokens": TOKENS})],
        "expected": {"incidents": [], "check": check("checked", 15), "not_checked": not_judged([15, 16])},
    },
    "entropy_one_expert_in_the_counts": {
        "about": "A router whose moe counts give it one expert carried token entropy: no share has meaning, nothing "
                 "is judged, and the kind is unavailable.",
        "records": [record(s, sizes=1, extra={"mean": 0.0, "tokens": TOKENS}) for s in range(15)],
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": named(
            "r", "router r carried token entropy but the run's moe counts give it fewer than two experts, where an "
                 "entropy says nothing", list(range(15)), step=0, read=0)},
    },
    "entropy_size_changes_mid_run": {
        "about": "A router counted with 8 experts for twelve records and 16 after, its mean 0.8 of ln(16) throughout, "
                 "then 0.3 of it on three: judged on its largest size, 16, so the twelve read 0.8 (on ln 8 they "
                 "would read above 1 and not be judged) and the three are raised.",
        "records": [record(s, sizes=8 if s < 12 else 16, extra={"mean": (0.8 if s < 12 else 0.3) * math.log(16),
                                                                 "tokens": TOKENS}) for s in range(15)],
        "expected": {"incidents": [incident(12, 14, 0.3, 0.8, 12, n_experts=16)], "check": check("checked", 15),
                     "not_checked": None},
    },
    "entropy_router_never_called": {
        "about": "Router r read on every record; router s asked for and marked on every record as never called: s is "
                 "named, the kind stays checked on r.",
        "records": [{**r, "token_entropy": {**r["token_entropy"], "s": {"mean": None, "tokens": 0, "called": False}}}
                    for r in run([0.8] * 15)],
        "expected": {"incidents": [], "check": check("checked", 15), "not_checked": named(
            "s", "router s was asked for and never called in a training step recorded, so its token entropy was not "
                 "read", list(range(15)), step=0)},
    },
    "entropy_router_called_on_no_token": {
        "about": "The one router asked for, called on every step on no token: nothing read, so the kind is "
                 "unavailable with why, never not configured.",
        "records": [record(s, extra={"mean": None, "tokens": 0, "called": True}) for s in range(15)],
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": named(
            "r", "router r was asked for and called on no token on any step recorded, so its token entropy was not "
                 "read", list(range(15)), step=0, read=0)},
    },
    "entropy_a_step_read_from_no_token_does_not_break_the_run": {
        "about": "Twelve records at 0.8, then 0.3, a record marked as read from no token, 0.3 and 0.3: the three at "
                 "0.3 are three of the router's own judged records in a row, one recorded step apart at most, so they "
                 "are raised at 12 and confirmed at 15; the marked step is named as one not judged.",
        "records": run([0.8] * 12 + [0.3]) + [record(13, extra={"mean": None, "tokens": 0, "called": True})]
                   + run([0.3, 0.3], first=14),
        "expected": {"incidents": [incident(12, 15, 0.3, 0.8, 12)], "check": check("checked", 15),
                     "not_checked": silent([13], 16)},
    },
    "entropy_a_gap_of_ten_recorded_steps_keeps_the_run": {
        "about": "Twelve records at 0.8, two at 0.3, ten recorded steps on which the router is not judged, one more at "
                 "0.3: no more than ten steps between two flagged records, so the three are a run, raised at 12 and "
                 "confirmed at 24.",
        "records": run([0.8] * 12 + [0.3] * 2) + gap(10) + run([0.3], first=24),
        "expected": {"incidents": [incident(12, 24, 0.3, 0.8, 12)], "check": check("checked", 15),
                     "not_checked": silent(list(range(14, 24)), 25)},
    },
    "entropy_a_gap_of_eleven_recorded_steps_breaks_the_run": {
        "about": "The same with eleven: more than ten recorded steps between two flagged records break the run, and "
                 "nothing is raised.",
        "records": run([0.8] * 12 + [0.3] * 2) + gap(11) + run([0.3], first=25),
        "expected": {"incidents": [], "check": check("checked", 15), "not_checked": silent(list(range(14, 25)), 26)},
    },
    "entropy_other_routers_do_not_change_the_run": {
        "about": "The gap of eleven with router s judged on those steps: the run is the router's own, so it is broken "
                 "as before, and s is read beside it.",
        "records": run([0.8] * 12 + [0.3] * 2) + gap(11, other=True) + run([0.3], first=25),
        "expected": {"incidents": [], "check": check("checked", 26), "not_checked": {
            "check": "token_entropy", "kinds": ["routing_entropy_collapse"], "routers": ["r", "s"], "routers_read": 2,
            "reason": "router r was not judged on 11 of the 26 recorded steps from its first (absent there, or read "
                      "from no token), at steps 14, 15, 16, 17, 18, ... and 24; router s was not judged on 1 of the 12 "
                      "recorded steps from its first (absent there, or read from no token), at step 25",
            "steps_not_judged": {"r": 11, "s": 1},
            "steps_not_judged_at": {"r": {"first": [14, 15, 16, 17, 18], "last": 24}, "s": {"first": [25], "last": 25}}}},
    },
    "entropy_held_forwards_only": {
        "about": "The one router asked for, its forwards held as possible evaluations on every step (a gate in eval "
                 "mode called under no_grad): it was called, none was counted, the kind is unavailable.",
        "records": [record(s, extra={"mean": None, "tokens": 0, "called": True, "held": True}) for s in range(15)],
        "expected": {"incidents": [], "check": check("unavailable", 0), "not_checked": named(
            "r", "router r was asked for and called, but its forwards were held as possible evaluations (eval mode or "
                 "no gradients) and none was counted, on every step recorded, so its token entropy was not read",
            list(range(15)), step=0, read=0)},
    },
}


def main() -> None:
    path = Path(__file__).with_name("cases.json")
    path.write_text(json.dumps(CASES, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(CASES)} cases to {path}")


if __name__ == "__main__":
    main()
