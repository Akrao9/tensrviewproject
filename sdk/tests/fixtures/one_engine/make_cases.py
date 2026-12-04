"""Writes cases.json beside it: the shared cases of the server's judge intake (lane 2S of the one-engine work,
rules I1 to I8 of its contract), read by `sdk/tests/test_judge_intake.py` and by
`server/tests/read_api/judge_intake.rs`, each of which runs every case against the built server binary.

Run it from anywhere with the project's Python: `python sdk/tests/fixtures/one_engine/make_cases.py`. Change the
cases here and run it again; never edit cases.json by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

TOKEN = "judge-token-for-the-shared-cases-0123456789"
WRONG = TOKEN[:-1] + "x"
RUN = "judge-run"


def report(**changes):
    """A report a judge could give for rank 0 at its last stored step, with `changes` (rank, attempt, ...) put over it:
    a value of "$drop" leaves the key out. The runner sets `run_id` to the case's run and `rank` to the path's
    rank unless the change names them."""
    return changes


def put(rank=0, expect=204, code=None, names=None, **extra):
    step = {"do": "put_report", "rank": rank, "expect": {"status": expect}}
    if code:
        step["expect"]["code"] = code
    if names:
        step["expect"]["names"] = names
    step.update(extra)
    return step


def cross(obj, expect=204, code=None, names=None, **extra):
    step = {"do": "put_cross_rank", "object": obj, "expect": {"status": expect}}
    if code:
        step["expect"]["code"] = code
    if names:
        step["expect"]["names"] = names
    step.update(extra)
    return step


def watchdog(**expect):
    return {"do": "watchdog", "expect": expect}



def raw_report(value_at, place):
    """A report's text, as bytes, with `value_at` (bytes) as the value of a key the reader passes over (`place`
    "top") or of a field of an incident beside its kind (`place` "incident")."""
    head = (b'"schema_version":1,"source":"tensorquill-server","engine":"python","run_id":"judge-run","rank":0,'
            b'"attempt":1,"last_step":9,"not_checked":[],"kind_checks":{}')
    if place == "top":
        return b'{"x":' + value_at + b',' + head + b',"incidents":[{"kind":"grad_spike","step":3}]}'
    return b'{' + head + b',"incidents":[{"kind":"grad_spike","step":3,"x":' + value_at + b'}]}'


def nested(depth, place):
    """Arrays nested so that the report's whole nesting, its own braces among it, is `depth`."""
    inner = depth - (1 if place == "top" else 3)
    return b"[" * inner + b"]" * inner


# What a key passed over may hold: faults no reader of the server reads (each refused by serde_json::Value, and so
# by the read API, the catalog and the take-up at a start), and their valid neighbours. serde_json reads a nesting of
# at most 127 (128 is refused).
FAULTS = [("invalid_utf8", lambda place: b'"\xff\xfe"'), ("lone_surrogate", lambda place: b'"\\udc80"'),
          ("number_out_of_range", lambda place: b"1e400"), ("nested_128", lambda place: nested(128, place))]
NEIGHBOURS = [("surrogate_pair", lambda place: b'"\\ud83d\\ude00"'),
              ("largest_number", lambda place: b"1e308"), ("nested_127", lambda place: nested(127, place))]


def unreadable_steps():
    steps = [put(report=report(last_step=9, incidents=[{"kind": "non_finite", "step": 1}]))]
    for place in ("top", "incident"):
        for name, value in FAULTS:
            steps.append(put(raw_hex=raw_report(value(place), place).hex(), expect=400, code="bad_request",
                             names="not JSON", fault=f"{name} at {place}"))
    steps += [{"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "strict": True}},
              {"do": "incidents", "expect": {"kinds": [[0, "non_finite"]]}}]
    for place in ("top", "incident"):
        for name, value in NEIGHBOURS:
            steps += [put(raw_hex=raw_report(value(place), place).hex(), neighbour=f"{name} at {place}"),
                      {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "strict": True}},
                      {"do": "incidents", "expect": {"kinds": [[0, "grad_spike"]]}},
                      put(report=report(last_step=9, incidents=[{"kind": "non_finite", "step": 1}])),
                      {"do": "incidents", "expect": {"kinds": [[0, "non_finite"]]}}]
    steps += [put(raw_hex=raw_report(NEIGHBOURS[2][1]("incident"), "incident").hex()), put(rank=1),
              watchdog(state="unhealthy", unknown_ranks=[]),
              {"do": "restart", "token": "ok"},
              watchdog(summary="active", state="unhealthy", unknown_ranks=[]),
              {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "strict": True}}]
    return steps


# The base binary's answers (main at 9cf4507, no token, `--no-detect`), recorded by lane 2S on Nov 30, 2026: each request
# sent alone on its connection with no `Connection` header, its status, `Allow` and error code. With no token a server
# gives the same, but a PUT on one of the intake's two paths, which is `404` (I1); with the token, every request not on
# those two paths is answered the same. None of those answers closes its connection.
BASE_ANSWERS = [
    {"method": "PUT", "path": "/v1/judge", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "POST", "path": "/v1/judge", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "DELETE", "path": "/v1/judge/runs/judge-run/ranks/0/report", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "POST", "path": "/v1/judge/runs/judge-run/cross-rank", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "PATCH", "path": "/v1/judge/runs/judge-run/cross-rank", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "GET", "path": "/v1/judge", "base": {"status": 404, "allow": None, "code": "not_found"}},
    {"method": "GET", "path": "/v1/judge/runs/judge-run/ranks/0/report", "base": {"status": 404, "allow": None, "code": "not_found"}},
    {"method": "HEAD", "path": "/v1/judge/runs/judge-run/ranks/0/report", "base": {"status": 404, "allow": None, "code": None}},
    {"method": "GET", "path": "/v1/judge/runs/judge-run/cross-rank", "base": {"status": 404, "allow": None, "code": "not_found"}},
    {"method": "PUT", "path": "/v1/judge/../status", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "PUT", "path": "/v1/judge/runs/judge-run/ranks/0/report/extra", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "PUT", "path": "/v1/judge/runs/judge-run", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "OPTIONS", "path": "/v1/judge", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "PUT", "path": "/v1/status", "host": "evil.example", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "PUT", "path": "/v1/judge", "host": "evil.example", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "GET", "path": "/v1/judge", "host": "evil.example", "base": {"status": 403, "allow": None, "code": "host_not_allowed"}},
    {"method": "GET", "path": "/v1/judge/runs/judge-run/ranks/0/report", "origin": "http://evil.example", "base": {"status": 403, "allow": None, "code": "origin_not_allowed"}},
    {"method": "GET", "path": "/v1/judge/runs/judge-run/ranks/0/report", "host": "evil.example", "base": {"status": 403, "allow": None, "code": "host_not_allowed"}},
    {"method": "PUT", "path": "/v1/judge/runs/judge-run/ranks/0/report", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "PUT", "path": "/v1/judge/runs/judge-run/cross-rank", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
    {"method": "PUT", "path": "/v1/judge/runs/judge-run/ranks/0/report", "host": "evil.example", "base": {"status": 405, "allow": "GET, HEAD", "code": "method_not_allowed"}},
]


def intake_path(path):
    """Whether `path` is one of the intake's two paths."""
    parts = path.split("/")
    report = len(parts) == 8 and parts[1:4] == ["v1", "judge", "runs"] and parts[5] == "ranks" and parts[7] == "report"
    cross = len(parts) == 6 and parts[1:4] == ["v1", "judge", "runs"] and parts[5] == "cross-rank"
    return report or cross


def parity_steps(intake_on):
    """One `raw` step a request of BASE_ANSWERS: what a server must answer, by the rule above."""
    steps = []
    for row in BASE_ANSWERS:
        on_intake = intake_path(row["path"])
        if intake_on and on_intake:
            continue
        expect = dict(row["base"], connection=None)
        if on_intake and row["method"] == "PUT":
            expect = {"status": 404, "allow": None, "code": "not_found", "connection": "close"}
        step = {"do": "raw", "method": row["method"], "path": row["path"], "expect": expect}
        for key in ("host", "origin"):
            if key in row:
                step[key] = row[key]
        steps.append(step)
    return steps

REPLICA = {"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": []}
# The object of `settings_object_accepted_by_intake` (`../replica/settings_cases.json`): the ranks' numerical settings
# in a table inside `replica` that a step entry points at, which the intake keeps as sent. Written here again, as this file writes alone;
# `test_replica_settings.py` holds the two equal.
_LAUNCH = "5e1d2c3b4a5f4e6d8c7b9a0f1e2d3c4b"
_DET = "torch.are_deterministic_algorithms_enabled()"
SETTINGS_OBJECT = {
    "duplicate_batches": None,
    "ranks_compared": [],
    "replica": {
        "v": 1, "tolerance": 1e-6,
        "steps": [{"launch": _LAUNCH, "group": [0, 1, 2], "step": 99, "coverage": "complete", "fingerprints": "drift",
                   "drift_parameters": ["w"], "signatures": "differ", "signature_parameters": ["w"], "settings": 0}],
        "replica_drift": [{"step": 99, "parameters": ["w"], "source": "replica", "launch": _LAUNCH, "group": [0, 1, 2]}],
        "settings": [{"launch": _LAUNCH, "group": [0, 1, 2], "step": 99, "same": False,
                      "differ": {_DET: {"0": {"value": False}, "1": {"value": False}, "2": {"value": True}}},
                      "bitwise_expected": False}],
    },
}
DUPLICATES = {"step": 3, "ranks": [0, 1], "duplicated_steps": 1, "ranks_compared": [0, 1]}
JUDGE_WORDS = "its reports come from the judge"
# What a judge's report gives each incident as `sentence` (`judge.report_from_evidence`): the line a summary prints for
# it, here as long as the judge lets one be (1,000 characters, the last an ellipsis), with text that is not ASCII.
SENTENCE = ("Gradient spike at step 3: the total norm, 41.2, was 37.5× its median, most in "
            + "layers.0.weight, " * 80)[:999] + "…"
# and as `proven`, how the kind's rule has been proven (`kind_support`), a key the intake does not read either.
SENTENCES = [{"kind": "grad_spike", "step": 3, "sentence": SENTENCE, "proven": "gpu"},
             {"kind": "grad_spike", "step": 5, "sentence": "Gradient spike at step 5", "proven": "gpu"},
             {"kind": "non_finite", "step": 4}]

CASES = [
    # --- I1: on only with a token ---------------------------------------------------------------------------------
    {"name": "intake_off_paths_are_404", "rules": ["I1"],
     "why": "Without a token both paths answer 404, whatever the method or the token sent, and /v1/status says so.",
     "server": {"token": None, "no_detect": True},
     "steps": [{"do": "v1_status", "expect": {"judge_intake": False}},
               put(expect=404, code="not_found"),
               cross({"duplicate_batches": None, "ranks_compared": [], "replica": None}, expect=404, code="not_found"),
               {"do": "request", "method": "GET", "path": "/v1/judge/runs/{run}/ranks/0/report", "auth": "none",
                "expect": {"status": 404, "code": "not_found"}},
               {"do": "report", "rank": 0, "expect": {"status": 404}}]},
    {"name": "intake_off_with_the_detectors", "rules": ["I1"],
     "why": "A server started without --no-detect and without a token has no intake either.",
     "server": {"token": None, "no_detect": False},
     "steps": [{"do": "v1_status", "expect": {"judge_intake": False}}, put(expect=404, code="not_found")]},
    {"name": "start_refused_without_http_listen", "rules": ["I1"],
     "why": "With a token, a server with no read API listener stops at the start, naming the flag.",
     "server": {"token": "ok", "no_detect": True, "http": False}, "refused": "needs --http-listen"},
    {"name": "start_refused_without_either", "rules": ["I1"],
     "why": "With a token and neither flag, only the listener is named: the server has no detectors of its own, so"
            " --no-detect is not needed (until Nov 30, 2026 the intake needed both).",
     "server": {"token": "ok", "no_detect": False, "http": False}, "refused": "needs --http-listen"},
    {"name": "start_refused_short_token", "rules": ["I1"],
     "why": "A token of fewer than 32 characters stops the start; the line says how many it has, never the token.",
     "server": {"token": "short", "no_detect": True}, "refused": "needs at least 32"},
    {"name": "start_refused_for_a_viewer", "rules": ["I1"],
     "why": "A viewer (--http-listen without --records or --listen) writes nothing, so it takes no token.",
     "server": {"token": "ok", "no_detect": True, "viewer": True}, "refused": "viewer"},
    {"name": "intake_on_is_said", "rules": ["I1"],
     "why": "/v1/status says judge_intake true, with no token asked for it.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [{"do": "v1_status", "expect": {"judge_intake": True}}]},
    # --- I2: who may call ------------------------------------------------------------------------------------------
    {"name": "who_may_call", "rules": ["I2"],
     "why": "On the intake's two paths, the read API's Host and Origin rules first, then the bearer token (scheme in"
            " any case); a wrong, missing or other-scheme token is 401 before the method is looked at; then PUT only."
            " Any other path under /v1/judge is the read API's as before (405 for a PUT).",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(auth="none", expect=401, code="unauthorized"),
               put(auth="wrong", expect=401, code="unauthorized"),
               put(auth="basic", expect=401, code="unauthorized"),
               put(auth="token", host="example.com", expect=403, code="host_not_allowed"),
               put(auth="token", origin="http://example.com", expect=403, code="origin_not_allowed"),
               {"do": "request", "method": "PUT", "path": "/v1/judge/runs/{run}/ranks/0/report", "auth": "none",
                "expect": {"status": 401, "code": "unauthorized"}},
               {"do": "request", "method": "PUT", "path": "/v1/judge/nothing", "auth": "token",
                "expect": {"status": 405, "code": "method_not_allowed"}},
               {"do": "request", "method": "GET", "path": "/v1/judge/runs/{run}/ranks/0/report", "auth": "token",
                "expect": {"status": 405, "code": "method_not_allowed"}},
               put(auth="lower_bearer", expect=204)]},
    # --- I3: the report, its checks -------------------------------------------------------------------------------
    {"name": "report_checks", "rules": ["I3"],
     "why": "Each required key wrong is 400 naming the key; a body that is not JSON (NaN among them) is 400; a body"
            " declared past 64 MiB is 413 before it is read; a run or rank with no stored part is 404.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(raw="[1]", expect=400, code="bad_request", names="JSON object"),
               put(raw="{", expect=400, code="bad_request", names="not JSON"),
               put(raw='{"schema_version": NaN}', expect=400, code="bad_request", names="not JSON"),
               put(report=report(schema_version=2), expect=400, names="schema_version"),
               put(report=report(schema_version="$drop"), expect=400, names="schema_version"),
               put(report=report(source="python"), expect=400, names="source"),
               put(report=report(run_id="another-run"), expect=400, names="run_id"),
               put(report=report(rank=1), expect=400, names="rank"),
               put(report=report(attempt="1"), expect=400, names="attempt"),
               put(report=report(attempt=1.5), expect=400, names="attempt"),
               put(report=report(last_step="9"), expect=400, names="last_step"),
               put(report=report(last_step="$drop"), expect=400, names="last_step"),
               put(report=report(incidents={}), expect=400, names="incidents"),
               put(report=report(incidents=[{"step": 3}]), expect=400, names="incidents"),
               put(report=report(not_checked={}), expect=400, names="not_checked"),
               put(report=report(kind_checks=[]), expect=400, names="kind_checks"),
               put(path_rank="01", expect=400, names="rank"),
               put(rank=7, expect=404, code="not_found"),
               put(path_run="no-such-run", report=report(run_id="no-such-run"), expect=404, code="not_found"),
               {"do": "declared_length", "path": "/v1/judge/runs/{run}/ranks/0/report", "length": 64 * 1024 * 1024 + 1,
                "expect": {"status": 413, "code": "too_large"}},
               {"do": "report", "rank": 0, "expect": {"status": 404}},
               watchdog(unknown_ranks=[0, 1], reason_has=JUDGE_WORDS)]},
    {"name": "report_taken_and_shown", "rules": ["I3", "I7"],
     "why": "A report taken is 204 with no body; it reads back through GET .../report with attempt_order added and its"
            " own keys kept, through the catalog's /incidents, and judges its rank in watchdog.json's run_state;"
            " the rank without one is unknown, with words that name the judge.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(incidents=[{"kind": "grad_spike", "step": 3}])),
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "behind": False, "engine": "python",
                                                       "attempt_order": "first_seen"}},
               {"do": "incidents", "expect": {"kinds": [[0, "grad_spike"]]}},
               watchdog(state="unhealthy", unknown_ranks=[1], reason_has=JUDGE_WORDS),
               put(rank=1),
               watchdog(state="unhealthy", unknown_ranks=[])]},
    {"name": "incident_sentences_are_taken_and_served_as_given", "rules": ["I3"],
     "why": "An incident's `sentence` and `proven` are keys the intake does not read: a report that gives them to some"
            " incidents and not to others is taken, served by GET .../report as given, and by /incidents with the first incident of"
            " each kind as it is, also after a restart; a report from a judge without the keys reads as before.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(incidents=SENTENCES)),
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "incidents": SENTENCES}},
               {"do": "incidents", "expect": {"kinds": [[0, "grad_spike"], [0, "non_finite"]],
                                              "sentences": [[0, "grad_spike", SENTENCE], [0, "non_finite", None]]}},
               {"do": "restart", "token": "ok"},
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "incidents": SENTENCES}},
               {"do": "incidents", "expect": {"kinds": [[0, "grad_spike"], [0, "non_finite"]],
                                              "sentences": [[0, "grad_spike", SENTENCE], [0, "non_finite", None]]}},
               put(rank=1, report=report(incidents=[{"kind": "non_finite", "step": 4}])),
               {"do": "incidents", "expect": {"kinds": [[0, "grad_spike"], [0, "non_finite"], [1, "non_finite"]],
                                              "sentences": [[0, "grad_spike", SENTENCE], [0, "non_finite", None],
                                                            [1, "non_finite", None]]}}]},
    {"name": "same_report_again_replaces", "rules": ["I5"],
     "why": "The same (attempt, last_step) again replaces what is held.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(incidents=[{"kind": "grad_spike", "step": 3}])), put(rank=1),
               watchdog(state="unhealthy", unknown_ranks=[]),
               put(report=report(incidents=[])),
               {"do": "incidents", "expect": {"kinds": []}},
               watchdog(state="degraded", unknown_ranks=[])]},
    {"name": "report_before_held_is_409", "rules": ["I5"],
     "why": "A report of the same attempt with a lower last_step than the one held is 409, and the one held stays.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(), put(report=report(last_step=5), expect=409, code="report_before_held"),
               put(report=report(last_step=None), expect=409, code="report_before_held"),
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9}}]},
    {"name": "trailing_report_taken_and_behind", "rules": ["I4"],
     "why": "A report before the newest stored part is taken and read behind (GET .../report); in watchdog.json it"
            " still judges its rank for report_grace (30 s) from when the part was stored, as the server's own does.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(last_step=5)),
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 5, "behind": True}},
               watchdog(unknown_ranks=[1])]},
    {"name": "trailing_report_after_a_restart_is_behind_at_once", "rules": ["I4", "I8"],
     "why": "After a restart the part's time is not known, so a trailing report reads behind in watchdog.json at"
            " once: its rank is unknown while the report is held.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [{"do": "restart", "token": "ok"},
               put(rank=1, report=report(last_step=5, incidents=[{"kind": "grad_spike", "step": 3}])),
               {"do": "report", "rank": 1, "expect": {"status": 200, "last_step": 5, "behind": True}},
               put(rank=1, report=report(last_step=4), expect=409, code="report_before_held"),
               watchdog(state="unhealthy", unknown_ranks=[0, 1])]},
    {"name": "report_ahead_of_the_store_is_409", "rules": ["I5b"],
     "why": "I5b (the coordinator, Nov 30, 2026): a report that stops after the newest part stored for its attempt is"
            " 409 report_ahead_of_store, and nothing is held or written; the report of the stored step is then taken,"
            " and one ahead is still refused beside it.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(last_step=50), expect=409, code="report_ahead_of_store", names="ahead of the store"),
               {"do": "report", "rank": 0, "expect": {"status": 404}},
               watchdog(unknown_ranks=[0, 1]),
               put(), put(report=report(last_step=10), expect=409, code="report_ahead_of_store"),
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "behind": False}},
               watchdog(unknown_ranks=[1])]},
    {"name": "report_of_an_attempt_not_stored_is_409", "rules": ["I5b"],
     "why": "I5b: a report of an attempt the store holds no part of for the rank is ahead of the store: 409, nothing"
            " held or written, also beside a report held.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(attempt=7, incidents=[{"kind": "grad_spike", "step": 3}]), expect=409,
                   code="report_ahead_of_store", names="attempt 7"),
               {"do": "report", "rank": 0, "expect": {"status": 404}},
               watchdog(state="unknown", unknown_ranks=[0, 1]),
               put(), put(report=report(attempt=7), expect=409, code="report_ahead_of_store"),
               watchdog(state="unknown", unknown_ranks=[1])]},
    {"name": "report_with_no_last_step_is_behind_not_ahead", "rules": ["I4", "I5b"],
     "why": "Decided by lane 2S: a report whose last_step is null judged no step, so it is before every stored part:"
            " taken, and read behind, never ahead.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(last_step=None)),
               {"do": "report", "rank": 0, "expect": {"status": 200, "behind": True}}]},
    {"name": "store_write_that_fails_is_503", "rules": ["I7"],
     "why": "A store write that fails is 503 and nothing is held; the same report taken once the store takes it.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [{"do": "block_report", "rank": 0}, put(expect=503, code="store_unavailable"),
               put(rank=1), watchdog(unknown_ranks=[0]),
               {"do": "unblock_report", "rank": 0}, put(), watchdog(unknown_ranks=[])]},
    # --- I6: the cross-rank object ---------------------------------------------------------------------------------
    {"name": "cross_rank_written_into_the_status", "rules": ["I6"],
     "why": "The cross-rank object is held for the run and written into its status in the shapes a status carries"
            " them: ranks_compared always, replica and duplicate_batches when objects (also among the status's"
            " incidents, with its class); nulls leave the two keys out.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(), put(rank=1),
               cross({"duplicate_batches": DUPLICATES, "ranks_compared": [0, 1], "replica": REPLICA}),
               watchdog(ranks_compared=[0, 1], replica=True, duplicate_batches=True,
                        incident_kinds=[["duplicate_batches", "invariant"]], state="unhealthy"),
               cross({"duplicate_batches": None, "ranks_compared": [], "replica": None}),
               watchdog(ranks_compared=[], replica=False, duplicate_batches=False, incident_kinds=[],
                        state="degraded")]},
    {"name": "cross_rank_with_settings_in_replica", "rules": ["I6"],
     "why": "`replica` may carry the ranks' numerical settings (a `settings` table its step entries point at): the"
            " intake checks only `steps`, `replica_drift` and `tolerance` there, answers 204 and writes the object"
            " into the status.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(), put(rank=1), cross(SETTINGS_OBJECT),
               watchdog(ranks_compared=[], replica=True, duplicate_batches=False)]},
    {"name": "cross_rank_checks", "rules": ["I6"],
     "why": "Each key missing, unknown or of the wrong shape is 400 naming it; a run with no stored part is 404.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [cross({"ranks_compared": [], "replica": None}, expect=400, names="duplicate_batches"),
               cross({"duplicate_batches": None, "ranks_compared": [], "replica": None, "extra": 1}, expect=400,
                     names="extra"),
               cross({"duplicate_batches": [], "ranks_compared": [], "replica": None}, expect=400,
                     names="duplicate_batches"),
               cross({"duplicate_batches": None, "ranks_compared": ["0"], "replica": None}, expect=400,
                     names="ranks_compared"),
               cross({"duplicate_batches": None, "ranks_compared": [], "replica": {"v": 1}}, expect=400,
                     names="replica"),
               cross({"duplicate_batches": None, "ranks_compared": [], "replica": None}, path_run="no-such-run",
                     expect=404, code="not_found")]},
    # --- I8: at a start --------------------------------------------------------------------------------------------
    {"name": "a_restart_keeps_reports_and_cross_rank", "rules": ["I8"],
     "why": "After a restart, with no judge call since, an unfinished run's current stored reports judge their ranks"
            " and its status keeps the cross-rank object.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(report=report(incidents=[{"kind": "grad_spike", "step": 3}])), put(rank=1),
               cross({"duplicate_batches": None, "ranks_compared": [0, 1], "replica": REPLICA}),
               watchdog(state="unhealthy", unknown_ranks=[], ranks_compared=[0, 1], replica=True),
               {"do": "restart", "token": "ok"},
               watchdog(summary="active", state="unhealthy", unknown_ranks=[], ranks_compared=[0, 1], replica=True),
               put(report=report(last_step=5), expect=409, code="report_before_held")]},
    {"name": "a_restart_leaves_a_stale_stored_report", "rules": ["I8"],
     "why": "A stored report before the rank's newest part, or of another attempt, is not taken at a start: its"
            " incidents are not listed (a report held is listed even when it is not current, so taking one up would"
            " make the run unhealthy), and its rank reads unknown.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(), put(rank=1), watchdog(unknown_ranks=[]),
               {"do": "stop"},
               {"do": "edit_stored_report", "rank": 0,
                "set": {"last_step": 5, "incidents": [{"kind": "grad_spike", "step": 3}]}},
               {"do": "edit_stored_report", "rank": 1,
                "set": {"attempt": 2, "incidents": [{"kind": "non_finite", "step": 3}]}},
               {"do": "start", "token": "ok"},
               watchdog(summary="active", state="unknown", unknown_ranks=[0, 1], reason_has=JUDGE_WORDS),
               put(report=report(last_step=5)), put(rank=1)]},
    {"name": "a_stored_report_ahead_of_the_store_at_a_restart", "rules": ["I8", "I5b"],
     "why": "A stored report that stops after the rank's newest part (written before I5b) is not taken up at a start,"
            " so its rank reads unknown; and it is not what a new report is compared with, so the truthful report of"
            " the newest part is taken, not 409.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(), put(rank=1), watchdog(unknown_ranks=[]),
               {"do": "stop"},
               {"do": "edit_stored_report", "rank": 0, "set": {"last_step": 50}},
               {"do": "start", "token": "ok"},
               watchdog(summary="active", unknown_ranks=[0], reason_has=JUDGE_WORDS),
               put(), watchdog(unknown_ranks=[])]},
    {"name": "a_finished_run_reads_judged_after_a_restart_with_no_judge", "rules": ["I8"],
     "why": "A finished run judged by the judge keeps its judged state after a restart of the bare binary with"
            " --no-detect and no token: its status is not rewritten.",
     "server": {"token": "ok", "no_detect": True, "finished": True},
     "steps": [put(), put(rank=1), watchdog(summary="finished", state="healthy", unknown_ranks=[]),
               {"do": "restart", "token": None},
               {"do": "v1_status", "expect": {"judge_intake": False}},
               {"do": "watchdog_kept", "seconds": 1.5},
               watchdog(summary="finished", state="healthy", unknown_ranks=[]),
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "behind": False}}]},
    {"name": "a_finished_run_reads_judged_after_a_restart_with_the_token", "rules": ["I8"],
     "why": "The same with the intake on again and no judge call: the finished run is let go of at the start and its"
            " status is not rewritten.",
     "server": {"token": "ok", "no_detect": True, "finished": True},
     "steps": [put(), put(rank=1), watchdog(summary="finished", state="healthy", unknown_ranks=[]),
               {"do": "restart", "token": "ok"},
               {"do": "watchdog_kept", "seconds": 1.5},
               watchdog(summary="finished", state="healthy", unknown_ranks=[])]},
    {"name": "a_finished_run_brought_back_takes_up_its_stored_reports", "rules": ["I8"],
     "why": "Decided by lane 2S: a report of a run let go of brings it back, and the other ranks' current stored"
            " reports are taken up with it, so the rewritten status judges every rank.",
     "server": {"token": "ok", "no_detect": True, "finished": True},
     "steps": [put(), put(rank=1), watchdog(summary="finished", state="healthy", unknown_ranks=[]),
               {"do": "restart", "token": "ok"},
               put(report=report(incidents=[{"kind": "grad_spike", "step": 3}])),
               watchdog(summary="finished", state="unhealthy", unknown_ranks=[])]},
    {"name": "a_report_before_the_stored_one_is_409_with_nothing_held", "rules": ["I5", "I8"],
     "why": "With no report held (a run let go of at a start), a report is compared with the rank's stored"
            " incidents.json.",
     "server": {"token": "ok", "no_detect": True, "finished": True},
     "steps": [put(), {"do": "restart", "token": "ok"},
               put(report=report(last_step=5), expect=409, code="report_before_held"),
               {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9}}]},
    {"name": "a_report_for_a_finished_run_let_go_of_rewrites_its_status", "rules": ["I8"],
     "why": "Decided by lane 2S: a report of a run let go of (finished, found so at a start) is stored and brings the"
            " run back, so its status is written again, still finished, judged by the new report; the rank with no"
            " report stays unknown.",
     "server": {"token": None, "no_detect": True, "finished": True},
     "steps": [watchdog(summary="finished", unknown_ranks=[0, 1]),
               {"do": "restart", "token": "ok"},
               put(report=report(incidents=[{"kind": "grad_spike", "step": 3}])),
               watchdog(summary="finished", state="unhealthy", unknown_ranks=[1]),
               put(rank=1), watchdog(summary="finished", state="unhealthy", unknown_ranks=[])]},
    # --- Round 2: everything but the two paths is the base's; bodies that never finish -------------------------
    {"name": "without_a_token_everything_else_is_the_base", "rules": ["I1"],
     "why": "With no token a server answers every request as the base binary did, but a PUT on the intake's two"
            " paths (404); only that PUT's answer closes its connection, so a request pipelined behind any other"
            " is answered.",
     "server": {"token": None, "no_detect": True},
     "steps": parity_steps(False) + [
         {"do": "pipelined", "first": {"method": "GET", "path": "/v1/judge/runs/{run}/ranks/0/report"},
          "expect": [404, 200]},
         {"do": "pipelined", "first": {"method": "GET", "path": "/v1/judge"}, "expect": [404, 200]}]},
    {"name": "with_the_token_other_judge_paths_are_the_base", "rules": ["I1", "I2"],
     "why": "With the token, a request on any path but the intake's two is answered as the base binary did (the"
            " method before the host); a GET on an intake path is 405 and keeps its connection.",
     "server": {"token": "ok", "no_detect": True},
     "steps": parity_steps(True) + [
         {"do": "pipelined", "first": {"method": "GET", "path": "/v1/judge/runs/{run}/ranks/0/report", "auth": "token"},
          "expect": [405, 200]}]},
    {"name": "a_run_id_no_run_can_have_is_404", "rules": ["I3", "I6"],
     "why": "A run ID longer than a folder's name (the read API's possible_run_id) has nothing stored: 404 before the"
            " store is asked, never 503.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [put(path_run="a" * 300, report=report(run_id="a" * 300), expect=404, code="not_found"),
               cross({"duplicate_batches": None, "ranks_compared": [], "replica": None}, path_run="a" * 300,
                     expect=404, code="not_found")]},
    {"name": "a_report_no_reader_can_read_is_400", "rules": ["I3"],
     "why": "Lane 2S, third round: every body answered 204 is one every reader of the server reads back (GET .../report"
            " 200 and a strict JSON parser, the catalog's /incidents, the take-up at a start); a report with invalid"
            " UTF-8, a lone surrogate escape (which Python's json.dumps writes for a string holding one), a number no"
            " double holds, or nesting past serde_json's limit, anywhere in it, is 400 and leaves the stored and held"
            " report as they were; the valid neighbours of each are taken.",
     "server": {"token": "ok", "no_detect": True},
     "steps": unreadable_steps()},
    {"name": "a_whole_body_then_a_half_close_is_answered", "rules": ["I3", "I7"],
     "why": "A request whose head and declared body have arrived is answered whole and acted on, whatever the client"
            " then does with its sending side: the head, then the body in a second send, then a half-close, 30 times;"
            " a refusal is answered the same way.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [{"do": "split_half_close", "repeat": 30, "auth": "token", "expect": 204, "stored": True},
               {"do": "split_half_close", "repeat": 30, "auth": "wrong", "expect": 401},
               {"do": "split_half_close", "repeat": 30, "auth": "none", "expect": 401}]},
    {"name": "without_a_token_a_split_put_is_answered", "rules": ["I1"],
     "why": "With no token, a PUT on an intake path sent as a head, then its body, then a half-close is answered 404,"
            " 30 times of 30.",
     "server": {"token": None, "no_detect": True},
     "steps": [{"do": "split_half_close", "repeat": 30, "auth": "token", "expect": 404},
               {"do": "split_half_close", "repeat": 30, "auth": "none", "expect": 404}]},
    {"name": "a_body_that_never_finishes_frees_the_intake", "rules": ["I3", "I7"],
     "why": "A body its connection ends inside (closed, half-closed, closed after a wait, a chunked body cut) is 400"
            " at once and gives the intake back; one that stalls is 408 after 5 s with nothing coming; after each,"
            " the next PUT is taken at once.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [{"do": "cut_body", "how": "close"}, put(within=1.0),
               {"do": "cut_body", "how": "half_close", "expect": {"status": 400, "within": 1.0}}, put(within=1.0),
               {"do": "cut_body", "how": "wait_close"}, put(within=1.0),
               {"do": "cut_body", "how": "chunked_close"}, put(within=1.0),
               {"do": "cut_body", "how": "silent", "expect": {"status": 408, "within": 7.0}}, put(within=1.0),
               {"do": "cut_body", "how": "chunked_silent", "expect": {"status": 408, "within": 7.0}},
               put(within=1.0)]},
    {"name": "a_stalled_body_leaves_reads_and_ingest_alone", "rules": ["I7"],
     "why": "While a body stalls, a read is answered at once and records go on being stored; a stop is not held"
            " up by it (nor by a second call waiting for the intake), and says once that it refuses the judge.",
     "server": {"token": "ok", "no_detect": True},
     "steps": [{"do": "stall", "count": 1}, {"do": "v1_status", "expect": {"judge_intake": True}, "within": 1.0},
               {"do": "append", "rank": 0, "steps": 5},
               {"do": "stall", "count": 2},
               {"do": "stop_while_stalled", "within": 2.0, "line": "refuses calls from now: the server is stopping"},
               {"do": "start", "token": "ok"}, put(report=report(last_step=14))]},
]


def main() -> None:
    document = {
        "contract": "ONE_ENGINE_CONTRACT.md, section 3 (I1 to I8)",
        "how_to_read": (
            "Each case starts the built tensorquill-server on a records folder of its own (`--records`, `--store`,"
            " `--http-listen 127.0.0.1:0`, `--watchdog-seconds 0.3`, `--flush-seconds 0.2`, `--no-detect` when"
            " `server.no_detect`, no `--http-listen` when `server.http` is false, a viewer's flags when `server.viewer`),"
            " with TENSORQUILL_JUDGE_TOKEN set to `token` (`server.token` \"ok\"), to its first 31 characters"
            " (\"short\"), or not set (null). The folder holds `run`'s ranks 0 and 1 as `<run>.rank<rank>.jsonl`, `steps` lines"
            " each from `record` ({rank} and {step} the numbers), with `end_marker` as `<run>.rank<rank>.end.json` when"
            " `server.finished` ({records_bytes} the file's size), and the case begins once both ranks' parts are stored. A case with `refused`"
            " expects the start to fail with a line holding that text. `steps` run in order: `put_report` PUTs `report`"
            " (rank `rank`, attempt 1, last_step the last stored step, no incidents, empty not_checked and kind_checks,"
            " `engine` \"python\") with the step's `report` changes over it (\"$drop\" leaves a key out), or `raw` as"
            " the body, to the path of `path_run` (default `run`) and `path_rank` (default `rank`); `put_cross_rank`"
            " PUTs `object`; `auth` is \"token\" (default), \"none\", \"wrong\" (`wrong_token`), \"basic\" (the token"
            " under Basic) or \"lower_bearer\" (scheme \"bearer\"); `host` and `origin` set those headers. `expect`:"
            " the status, the error's `code`, and text its message `names`. `request` sends `method` to `path`"
            " ({run} is `run`); `declared_length` sends a PUT head with that Content-Length and no body. `v1_status`,"
            " `report` (GET .../ranks/{rank}/report: status, and `last_step`, `behind` (absent reads false), `engine`,"
            " `attempt_order`, `incidents` when given) and `incidents` (GET /v1/runs/{run}/incidents: `kinds`, [rank,"
            " kind] pairs, sorted; with `sentences`, also [rank, kind, the entry's `sentence` or null], sorted)"
            " read the API; `watchdog` reads runs/{run}/watchdog.json until it holds what is expected (`summary`,"
            " run_state's `state`, `unknown_ranks`: the ranks of its `ranks_unknown` reason or [], `reason_has`:"
            " text of that reason, `ranks_compared`, `replica` and `duplicate_batches`: whether the key is there,"
            " `incident_kinds`: the status's incidents as [kind, class]), for at most 15 s. `restart` stops the server"
            " with SIGTERM and starts it again with `token`, keeping watchdog.json's bytes as the stop left them, and"
            " `watchdog_kept` waits `seconds` and expects those bytes unchanged; `stop` and `start` do the two halves; `block_report` puts a"
            " folder where the rank's incidents.json goes (its write then fails) and `unblock_report` removes it;"
            " `edit_stored_report` sets keys of the stored incidents.json while the server is stopped. A `put_report` with"
            " `within` expects its answer within that many seconds. `raw` sends `method` to `path` with no Authorization"
            " and no Connection header, reads the answer by its Content-Length, and expects its `status`, `Allow`"
            " header (`allow`, null for none), error `code` (null for none) and `Connection` header (null for none)."
            " `pipelined` sends `first` (with the token when its `auth` is \"token\") and `GET /v1/status` in one write"
            " and expects both statuses. `cut_body` starts a report PUT of the usual body's length and sends its first"
            " 50 bytes (`chunked_*`: as one chunk of the whole length), then closes (`close`), half-closes and reads the"
            " answer (`half_close`), waits a second and closes (`wait_close`), or reads the answer (`silent`);"
            " `expect` then gives the answer's status and how soon it must come. `stall` leaves `count` such PUTs"
            " stalled and open; `append` adds `steps` lines to the rank's records and waits until they are stored;"
            " `stop_while_stalled` stops the server with SIGTERM and expects it to exit 0 within `within` seconds,"
            " having written `line` once. `raw_hex` is a body given as hex (its `fault` or `neighbour` says what it holds);"
            " a `report` step with `strict` also reads the body with a strict JSON parser (no NaN or infinity, no"
            " number a double does not hold, every string valid UTF-8). `split_half_close` sends, `repeat` times on"
            " fresh connections, a rank 0 report PUT's head, then (20 ms later) its body holding \"n\": the try's"
            " number, then a half-close, and expects every answer to be `expect`; with `stored`, the stored"
            " incidents.json holds that try's \"n\" after each."
        ),
        "run": RUN,
        "steps": 10,
        "record": {"schema_version": 1, "run_id": RUN, "rank": "{rank}", "attempt": 1, "step": "{step}", "ts": "{step}",
                   "grad_norm": 1.0},
        "end_marker": {"marker": "tensorquill_run_end", "version": 1, "run_id": RUN, "rank": "{rank}", "attempt": 1,
                       "closed_at": 0.0, "records_bytes": "{records_bytes}", "outcome": "closed"},
        "token": TOKEN,
        "wrong_token": WRONG,
        "cases": CASES,
    }
    out = Path(__file__).with_name("cases.json")
    out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
