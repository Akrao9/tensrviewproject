"""Writes `cases.json`, the shared cases of a stall of a weight held as a 16-bit float. Run from the repo root:

    python sdk/tests/fixtures/stalled_precision/make_cases.py

The rule: a parameter whose norm stays exactly equal on 3 weight checks in a row with a gradient is stalled. It is
classed once, at its onset record: below precision when that record's `weight_dtypes` names only `bfloat16` and
`float16`, or its name is in that record's `weights_unchanged_16bit`, and the record's `optimizer_ownership` does not
say that no optimizer that stepped holds it (a weight that gets no update has none to round away). By default
(`below_precision` "shown") such a stall is not an incident: it is listed under
`kind_checks.stalled_weights.below_precision` (`step`, `parameters`, `count`, `trained_before`, `optimizer`,
`weight_dtypes` and the reason), and the incident is made from the other stalled parameters alone, with
`below_precision_count` beside it. With "incident" every stall is judged as before the option. A record with neither
key is judged as before either way. An onset record whose `extra_json` could not be read (`unread_extra_json`: the
steps of the case whose rows are stored with that column unreadable) cannot say: the stall is an incident from its
onset, as before the 16-bit rule, named under `dtype_not_read` (`shown_at_onset`: the records up to the onset row),
until the first later weight check of the same stall that can say classes it, from that row's facts, named under
`classed_at`: a 16-bit one held by an optimizer that stepped (or with ownership not recorded) then moves to
`below_precision`, any other stays the incident; one whose stall ends unclassed stays the incident. The kind reads
unavailable for the rows not read, as before the rule.

Every expectation here is written by hand from that rule, never computed: `test_stalled_precision.py` runs the
detectors on `records` and must agree. Each case's records are one rank's; a weight check is a record whose step
ends in 9, the first of each process (attempt) compares nothing and carries no list, and every parameter has a
gradient norm of 1.0 on every step. `expected` holds, for each value of the option, the incident (its `step`,
`parameters`, `stalled`, `stalled_total` and onsets as `[step, parameters]`, plus `below_precision_count` where
it is there, and `dtype_not_read`; null for none), the `below_precision` entry (null for none), the kind's value
(`kind_value`), whether the kind marks the run unhealthy
(`unhealthy`: the run state lists `stalled_weights` among its incidents) and whether a trigger fires on a new incident
(`stalled_weights` is an invariant, which fires by default).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = "stall16"
REASON = "an update below the weight's 16-bit precision rounds away"
BF16 = {"bfloat16": 2}
FP16 = {"float16": 2}
FP32 = {"float32": 2}
MIXED = {"bfloat16": 1, "float32": 1}


def rows(last, unchanged, dtypes=None, named=None, attempts=None, unheld=None, ownership=None):
    """One record a step from 0 to `last`. `unchanged(step)` gives the names a weight check finds equal; `named(step)`
    the record's `weights_unchanged_16bit` (None: no key); `attempts` the step each later attempt starts at; `unheld`
    the parameters no optimizer that stepped holds (None: no `optimizer_ownership`, as a capture that did not say), or
    `ownership` the record's `optimizer_ownership` as it is."""
    starts = [0, *(attempts or ())]
    out = []
    for step in range(last + 1):
        attempt = 1 + sum(1 for start in starts[1:] if step >= start)
        record = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
                  "grad_norms": {"n": 1.0, "w": 1.0}, "grad_norm": 2.0 ** 0.5}
        if step % 10 == 9:
            if dtypes is not None:
                record["weight_dtypes"] = dict(dtypes)
            if unheld is not None:
                record["optimizer_ownership"] = {"state": "known", "unheld": list(unheld), "unheld_count": len(unheld)}
            if ownership is not None:
                record["optimizer_ownership"] = dict(ownership)
            first_of_attempt = all(not (start <= check < step and check % 10 == 9)
                                   for start in [max(s for s in starts if s <= step)] for check in range(start, step))
            if not first_of_attempt:
                record["weights_unchanged"] = list(unchanged(step))
                if named is not None:
                    record["weights_unchanged_16bit"] = list(named(step))
        out.append(record)
    return out


def incident(step, parameters, stalled_total=None, onsets=None, below_count=None, dtype_not_read=None,
             classed_at=None, optimizer=None):
    found = {"step": step, "parameters": parameters, "stalled": len(parameters),
             "stalled_total": len(parameters) if stalled_total is None else stalled_total,
             "onsets": onsets if onsets is not None else [[step, parameters]]}
    if below_count is not None:
        found["below_precision_count"] = below_count
    if dtype_not_read is not None:
        found["dtype_not_read"] = dtype_not_read
    if classed_at is not None:  # the row that classed it, when its onset row could not say
        found["classed_at"] = classed_at
    if optimizer is not None:  # the incident's own optimizer evidence, from the row that classed it
        found["optimizer"] = optimizer
    return found


NOT_RECORDED = {"state": "unknown", "reason": "not recorded by this capture"}


def below(step, parameters, dtypes, trained_before=0, count=None, optimizer=NOT_RECORDED, classed_at=None):
    """The `below_precision` entry; `optimizer` is whether an optimizer that stepped holds them, over every onset."""
    entry = {"step": step, "parameters": parameters, "count": len(parameters) if count is None else count,
             "trained_before": trained_before, "optimizer": optimizer}
    if dtypes is not None:
        entry["weight_dtypes"] = dict(dtypes)
    if classed_at is not None:
        entry["classed_at"] = classed_at
    entry["reason"] = REASON
    return entry


def judged(shown_incident, shown_below, incident_incident, kind_value="checked", at_onset=None):
    """`expected` for both values of the option, and, where given, "shown" on the records up to the onset row
    (`shown_at_onset`, the case's `onset_step`). The kind marks the run unhealthy, and fires a trigger, exactly
    when the incident is there."""
    def one(found, shown):
        return {"incident": found, "below_precision": shown, "kind_value": kind_value, "unhealthy": found is not None,
                "trigger_fires": found is not None}

    out = {"shown": one(shown_incident, shown_below), "incident": one(incident_incident, None)}
    if at_onset is not None:
        out["shown_at_onset"] = one(at_onset, None)
    return out


HELD = {"state": "known", "not_held": [], "not_held_count": 0}


ALWAYS_N = lambda step: ["n"]  # noqa: E731  n never moves; w always does
BOTH = lambda step: ["n", "w"]  # noqa: E731
UNTIL_59 = lambda step: [] if step >= 59 else ["n"]  # noqa: E731  n moves again at check 59: its stall ends there
CASES = {
    "all_bf16_below_precision_healthy": {
        "says": "Every trainable parameter is BF16 and n never moves (checks 19, 29 and 39): shown, not an incident; the"
                " run is healthy. Asked for as an incident, it is one at step 39, as before.",
        "records": rows(59, ALWAYS_N, BF16),
        "expected": judged(None, below(39, ["n"], BF16), incident(39, ["n"]))},
    "all_fp16_below_precision": {
        "says": "The same with float16 weights.",
        "records": rows(59, ALWAYS_N, FP16),
        "expected": judged(None, below(39, ["n"], FP16), incident(39, ["n"]))},
    "all_fp32_incident": {
        "says": "Every parameter is float32: the stall is an incident under either value, and nothing is shown apart.",
        "records": rows(59, ALWAYS_N, FP32),
        "expected": judged(incident(39, ["n"]), None, incident(39, ["n"]))},
    "mixed_named_16bit_below_precision": {
        "says": "Mixed dtypes; n is named in weights_unchanged_16bit on every check: shown, not an incident.",
        "records": rows(59, ALWAYS_N, MIXED, named=ALWAYS_N),
        "expected": judged(None, below(39, ["n"], MIXED), incident(39, ["n"]))},
    "mixed_fp32_named_incident": {
        "says": "Mixed dtypes; w stalls and weights_unchanged_16bit is empty (w is the float32 one): an incident.",
        "records": rows(59, lambda step: ["w"], MIXED, named=lambda step: []),
        "expected": judged(incident(39, ["w"]), None, incident(39, ["w"]))},
    "bf16_then_fp32_later_onset": {
        "says": "n (BF16, named) stalls from check 19 and reaches 3 at 39; w (float32) stalls from check 39 and reaches 3"
                " at 59. By default the incident is w's, at its own onset 59, with one 16-bit stall beside it, and n is"
                " shown from 39. As an incident, one from 39 naming n, with both onsets.",
        "records": rows(59, lambda step: ["n", "w"] if step >= 39 else ["n"], MIXED,
                        named=lambda step: ["n"]),
        "expected": judged(incident(59, ["w"], below_count=1), below(39, ["n"], MIXED),
                           incident(39, ["n"], stalled_total=2, onsets=[[39, ["n"]], [59, ["w"]]]))},
    "no_weight_dtypes_as_before": {
        "says": "No weight_dtypes and no weights_unchanged_16bit (an older capture): judged as before, an incident.",
        "records": rows(59, ALWAYS_N),
        "expected": judged(incident(39, ["n"]), None, incident(39, ["n"]))},
    "mixed_without_names_as_before": {
        "says": "Mixed dtypes and no weights_unchanged_16bit: which one stalled is not known, so judged as before.",
        "records": rows(59, ALWAYS_N, MIXED),
        "expected": judged(incident(39, ["n"]), None, incident(39, ["n"]))},
    "resume_starts_the_streaks_again": {
        "says": "All BF16; a resume at step 30 starts every streak again: checks 19 and 29 make 2, check 39 is the new"
                " attempt's first (no list), and 49, 59 and 69 make 3. Shown from 69, as an incident at 69.",
        "records": rows(69, ALWAYS_N, BF16, attempts=[30]),
        "expected": judged(None, below(69, ["n"], BF16), incident(69, ["n"]))},
    "float64_and_complex_as_before": {
        "says": "float64 and complex32 (a 16-bit complex, not BF16 or float16): judged as before, an incident.",
        "records": rows(59, ALWAYS_N, {"float64": 1, "complex32": 1}),
        "expected": judged(incident(39, ["n"]), None, incident(39, ["n"]))},
    "run_state_and_trigger_quiet": {
        "says": "All BF16, held by an optimizer that stepped; w never moves and reaches 3 checks at 39; n moved at"
                " check 19 and reaches 3 at 49. Both are shown, from 39, with n counted as trained before; the run is"
                " healthy and a trigger sends nothing. As incidents, one from 39 naming w, with n's onset at 49, and"
                " it fires.",
        "records": rows(59, lambda step: ["w"] if step == 19 else ["n", "w"], BF16, unheld=[]),
        "expected": judged(None, below(39, ["w", "n"], BF16, trained_before=1, optimizer={**HELD, "held_count": 2}),
                           incident(39, ["w"], stalled_total=2, onsets=[[39, ["w"]], [49, ["n"]]]))},
    "bf16_held_by_no_optimizer_is_an_incident": {
        "says": "All BF16; n and w never move, and the onset record says no optimizer that stepped holds w: w gets no"
                " update to round away, so its stall is an incident whatever the option; n, held, is shown.",
        "records": rows(59, BOTH, BF16, unheld=["w"]),
        "expected": judged(incident(39, ["w"], below_count=1), below(39, ["n"], BF16, optimizer={**HELD, "held_count": 1}),
                           incident(39, ["n", "w"]))},
    "bf16_ownership_not_established_is_shown": {
        "says": "All BF16; n never moves, and the record says ownership is not established (DeepSpeed): shown, with the"
                " reason ownership is not known.",
        "records": rows(59, ALWAYS_N, BF16, ownership={"state": "unknown", "reason": "DeepSpeed steps its own copies"}),
        "expected": judged(None, below(39, ["n"], BF16, optimizer={"state": "unknown",
                                                                   "reason": "DeepSpeed steps its own copies"}),
                           incident(39, ["n"]))},
    "unread_onset_float32_classed_at_the_next_check": {
        "says": "All float32; n's onset row (39) was stored with extra_json unreadable: an incident at once, its dtype"
                " not read; the next check (49) can say: float32, so the incident stays, dated at the onset, now"
                " classed; the kind reads unavailable for the row not read.",
        "records": rows(59, ALWAYS_N, FP32), "unread_extra_json": [39], "onset_step": 39,
        "expected": judged(incident(39, ["n"], classed_at={"n": 49}), None, incident(39, ["n"]), kind_value="unavailable",
                           at_onset=incident(39, ["n"], dtype_not_read=["n"]))},
    "unread_onset_bf16_classed_at_the_next_check": {
        "says": "The same in BF16: an incident from the onset at 39 until the next check (49) says BF16; then shown"
                " from its onset at 39, saying the row that classed it, and no incident.",
        "records": rows(59, ALWAYS_N, BF16), "unread_extra_json": [39], "onset_step": 39,
        "expected": judged(None, below(39, ["n"], BF16, classed_at={"n": 49}), incident(39, ["n"]),
                           kind_value="unavailable", at_onset=incident(39, ["n"], dtype_not_read=["n"]))},
    "unread_onset_facts_from_the_row_that_classed_it": {
        "says": "BF16, and every check says no optimizer that stepped holds n; the onset row (39) is unreadable, so"
                " what it said is not known: n is classed at 49 (BF16, held by none: an incident), and the incident"
                " takes its optimizer evidence and dtypes from row 49, which it names.",
        "records": rows(59, ALWAYS_N, BF16, unheld=["n"]), "unread_extra_json": [39], "onset_step": 39,
        "expected": judged(incident(39, ["n"], classed_at={"n": 49}, optimizer={
                               "state": "known", "not_held": ["n"], "not_held_count": 1, "held_count": 0}), None,
                           incident(39, ["n"]), kind_value="unavailable",
                           at_onset=incident(39, ["n"], dtype_not_read=["n"], optimizer=NOT_RECORDED))},
    "unread_onset_two_classed_into_one_onset": {
        "says": "All float32; n and w never move, and their shared onset row (39) is unreadable: one incident at once,"
                " both dtypes not read; the next check (49) classes both, one after the other, into the same onset: one"
                " entry at 39 naming n and w, in the order a check lists them, both classed at 49.",
        "records": rows(59, BOTH, FP32), "unread_extra_json": [39], "onset_step": 39,
        "expected": judged(incident(39, ["n", "w"], classed_at={"n": 49, "w": 49}), None, incident(39, ["n", "w"]),
                           kind_value="unavailable", at_onset=incident(39, ["n", "w"], dtype_not_read=["n", "w"]))},
    "unread_onset_stall_ends_with_no_row_able_to_say": {
        "says": "BF16; the onset row (39) and the next check (49) are unreadable, and n moves again at 59: its stall"
                " ended with no row able to say its dtype, so it is raised, dated at 39, under dtype_not_read.",
        "records": rows(69, UNTIL_59, BF16), "unread_extra_json": [39, 49], "onset_step": 39,
        "expected": judged(incident(39, ["n"], dtype_not_read=["n"]), None, incident(39, ["n"]),
                           kind_value="unavailable",
                           at_onset=incident(39, ["n"], dtype_not_read=["n"]))},
    "unread_onset_resume_ends_the_stall": {
        "says": "BF16; the onset row (39) and the next check (49) are unreadable; the job resumes at step 50, which"
                " starts every streak again (the records end at 55, before the new attempt's first check): the stall"
                " ended with no row able to say, so it is raised, dated at 39, under dtype_not_read.",
        "records": rows(55, ALWAYS_N, BF16, attempts=[50]), "unread_extra_json": [39, 49], "onset_step": 39,
        "expected": judged(incident(39, ["n"], dtype_not_read=["n"]), None, incident(39, ["n"]),
                           kind_value="unavailable",
                           at_onset=incident(39, ["n"], dtype_not_read=["n"]))},
    "unread_late_stall_classed_into_an_onset_that_holds_another": {
        "says": "All float32; n and w never move until w moves at check 49, and their shared onset row (39) and the"
                " row of 49 are unreadable: w's stall ends there unclassed (raised for good, its dtype not read) while"
                " n's goes on unclassed; the next check (59) classes n into the onset at 39 that already holds w, in"
                " the order a check lists them: n before w.",
        "records": rows(59, lambda step: ["n", "w"] if step < 49 else ["n"], FP32), "unread_extra_json": [39, 49],
        "onset_step": 39,
        "expected": judged(incident(39, ["n", "w"], dtype_not_read=["w"], classed_at={"n": 59}), None,
                           incident(39, ["n", "w"]), kind_value="unavailable",
                           at_onset=incident(39, ["n", "w"], dtype_not_read=["n", "w"]))},
    "unread_every_row_of_the_stall": {
        "says": "BF16; every check from the onset (39) on is unreadable and the stall goes on: never classed, it stays"
                " the incident, dated at 39, under dtype_not_read, whatever comes of the rank.",
        "records": rows(59, ALWAYS_N, BF16), "unread_extra_json": [39, 49, 59], "onset_step": 39,
        "expected": judged(incident(39, ["n"], dtype_not_read=["n"]), None, incident(39, ["n"]), kind_value="unavailable",
                           at_onset=incident(39, ["n"], dtype_not_read=["n"]))},
}

if __name__ == "__main__":
    # One record a line, so the file stays short enough to read.
    text = json.dumps({"cases": {name: {**body, "records": f"@records {name}@"} for name, body in CASES.items()}},
                      indent=1, allow_nan=False)
    for name, body in CASES.items():
        lines = ",\n".join("     " + json.dumps(record, allow_nan=False) for record in body["records"])
        text = text.replace(json.dumps(f"@records {name}@"), "[\n" + lines + "\n   ]")
    (HERE / "cases.json").write_text(text + "\n", encoding="utf-8")
    print("cases.json", len(CASES))
