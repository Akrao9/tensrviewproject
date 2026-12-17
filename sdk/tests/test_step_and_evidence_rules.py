"""Lane AB1 of wave AB: `STEP_AND_EVIDENCE_CONTRACT.md`'s rules in the Python detectors
(`evidence.py`, `data_checks.py`), as the lane built them: skipped steps and who reported them,
unread gradients, a rank with no peer, a rank silent after its capture had stopped, a checkpoint
whose model state is not identified, and one rank's evidence from a server report. Lane AB1's D1
tests, the replica attribution, are in `test_replica_attribution_reader.py`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev


# --- Skipped steps (STEP_AND_EVIDENCE_CONTRACT.md, section 1) --------------------------------------

BEHAVIOUR = json.loads((Path(__file__).parent / "fixtures" / "behaviour" / "cases.json").read_text())["cases"]


def _rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        row = {k: (float(v) if v in ("nan", "inf", "-inf") else v) for k, v in row.items()}
        if isinstance(row.get("grad_norms"), dict):
            row["grad_norms"] = {k: (float(v) if v == "nan" else v) for k, v in row["grad_norms"].items()}
        out.append({"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, **row})
    return out


OVER_RECORDS = [(name, body) for name, body in BEHAVIOUR.items() if body["status"] == "new" and "records" in body["given"]]
DETECTORS = {"stalled_weights": "detect_stalled_weights", "grad_spike": "detect_grad_spikes"}  # the kinds that still have a batch-form function


def _loss_scale(rows: list[dict]) -> dict | None:
    """The evidence's loss_scale_trouble incident, or None."""
    return next((i for i in ev.build_evidence(rows)["incidents"] if i["kind"] == "loss_scale_trouble"), None)


def test_every_case_over_records_is_built_and_none_keeps_today():
    assert len(OVER_RECORDS) == 26
    assert not [name for name, body in BEHAVIOUR.items() if "today" in body]


@pytest.mark.parametrize("name,body", OVER_RECORDS, ids=[n for n, _ in OVER_RECORDS])
def test_each_new_case_over_records_is_what_the_evidence_gives(name, body):
    """The evidence of the case's records, read in the page's words: which kinds are raised and
    what the first of them carries, each kind's value, the `not_checked` entries (each key given
    is matched), the run state, and the evidence's own keys."""
    rows = _rows(body["given"]["records"])
    evidence = ev.build_evidence(rows)
    expected = body["expected"]
    kinds = [i["kind"] for i in evidence["incidents"]]
    for kind in expected.get("incident_kinds_present", ()):
        assert kind in kinds, f"{kind} is not raised"
    for kind in expected.get("incident_kinds_absent", ()):
        assert kind not in kinds, f"{kind} is raised"
        if kind in DETECTORS:
            assert getattr(ev, DETECTORS[kind])(rows) is None  # and the detector alone says the same
    if "incident_carries" in expected:
        kind = expected["incident_kinds_present"][0]
        found = next(i for i in evidence["incidents"] if i["kind"] == kind)
        assert {key: found.get(key) for key in expected["incident_carries"]} == expected["incident_carries"]
    for kind, value in expected.get("kind_values", {}).items():
        assert evidence["kind_checks"][kind]["value"] == value, kind
    for item in expected.get("not_checked", ()):
        assert any({key: entry.get(key) for key in item} == item for entry in evidence.get("not_checked", ())), item
    if "run_state" in expected:
        assert evidence["run_state"]["state"] == expected["run_state"]
    for key, value in expected.get("evidence_carries", {}).items():
        assert evidence.get(key) == value, key
    for key in expected.get("evidence_lacks", ()):
        assert key not in evidence, key
    if "counters_at_end" in expected:  # the rule's own running counters after the last record
        assert ev._loss_scale_judged(rows)[1] == expected["counters_at_end"]


@pytest.mark.parametrize("record,by", [
    ({"step_skipped": False}, None), ({}, None), ({"step_skipped": True}, "scaler"),
    ({"step_skipped": True, "step_skipped_by": "caller"}, "caller"),
    ({"step_skipped": True, "step_skipped_by": "both"}, "both"),
    ({"step_skipped": True, "step_skipped_by": "scaler"}, "scaler"),
    ({"step_skipped": True, "step_skipped_by": "someone"}, "scaler"),
    ({"step_skipped": True, "step_skipped_by": "optimizer"}, "optimizer"),
    ({"step_skipped": True, "step_skipped_by": "scaler_and_optimizer"}, "scaler_and_optimizer"),
    ({"step_skipped": False, "step_skipped_by": "optimizer"}, None),
    ({"step_skipped": False, "step_skipped_by": "caller"}, None),
])
def test_who_reported_a_skip(record, by):
    assert ev.skipped_by(record) == by


def test_a_stall_is_held_across_a_skip_and_raised_at_the_next_applied_check():
    """Section 1, rule 1 (signed off by the author): two unchanged checks, a skipped one and a third unchanged check
    raise at the third. Before wave AB the stall was raised at the skipped step."""
    rows = BEHAVIOUR["a_stall_across_a_skipped_step"]["given"]["records"]
    assert ev.detect_stalled_weights(_rows(rows))["step"] == 3
    # A zero gradient on the skipped row still resets: its resets apply.
    reset = [dict(r) for r in rows]
    reset[2]["grad_norms"] = {"blk.weight": 0.0}
    assert ev.detect_stalled_weights(_rows(reset)) is None


def test_caller_skips_do_not_count_toward_loss_scale_trouble_but_their_scale_does():
    caller = _loss_scale(_rows(BEHAVIOUR["ten_skips_only_the_caller_reported"]["given"]["records"]))
    assert caller is None
    inside = _loss_scale(_rows(BEHAVIOUR["caller_skips_inside_a_run_of_scaler_skips"]["given"]["records"]))
    assert (inside["step"], inside["consecutive_skips"], inside["skipped_steps"], inside["recorded_steps"]) == (14, 10, 10, 12)
    low = _loss_scale(_rows([{"step": 2, "step_skipped": False, "grad_scale": 2.0},
                             {"step": 3, "step_skipped": True, "step_skipped_by": "caller", "grad_scale": 0.5}]))
    assert low["reason"] == "scale" and low["skipped_steps"] == 0 and low["recorded_steps"] == 1


def test_a_caller_only_skip_is_no_loss_scale_input():
    counts = ev.input_counts(_rows([{"step": s, "step_skipped": True, "step_skipped_by": "caller"} for s in range(3)]
                                   + [{"step": 3, "step_skipped": True, "step_skipped_by": "both"}, {"step": 4, "step_skipped": False}]))
    assert counts["loss_scale"] == 2


def test_an_optimizer_only_skip_is_no_loss_scale_input_unless_the_scaler_was_seen_to_apply_it():
    counts = ev.input_counts(_rows(
        [{"step": s, "step_skipped": True, "step_skipped_by": "optimizer"} for s in range(3)]
        + [{"step": 3, "step_skipped": True, "step_skipped_by": "optimizer", "scaler_applied": True},
           {"step": 4, "step_skipped": True, "step_skipped_by": "scaler_and_optimizer"}]))
    assert counts["loss_scale"] == 2


def test_skipped_updates_counts_by_who_and_keeps_a_callers_non_finite_gradient():
    rows = _rows([
        {"step": 0, "step_skipped": False, "grad_norm": 1.0},
        {"step": 1, "step_skipped": True, "step_skipped_by": "scaler", "grad_norm": "nan", "grad_norms": {"a": "nan"}},
        {"step": 2, "step_skipped": True, "step_skipped_by": "caller", "grad_norm": 1.0},
        {"step": 3, "step_skipped": True, "step_skipped_by": "caller", "grad_norm": "nan"},
        {"step": 4, "step_skipped": True, "step_skipped_by": "both", "grad_norm": 1.0, "grad_norms": {"b": "nan"},
         "clip_grad_norm": "inf"},
        {"step": 5, "step_skipped": True},  # no key in a capture with it: the scaler's
    ])
    assert ev.skipped_updates(rows) == {
        "caller": 2, "scaler": 2, "both": 1,
        "non_finite_gradients": {"steps": 2, "first_step": 3, "gradients": ["<total>"]},
    }
    evidence = ev.build_evidence(rows)
    assert evidence["skipped_updates"] == ev.skipped_updates(rows)
    assert all(i["kind"] != "non_finite" for i in evidence["incidents"])  # the key raises nothing


def test_a_capture_without_the_key_has_no_skipped_updates_and_reads_as_before():
    rows = _rows([{"step": s, "step_skipped": s >= 5, "grad_norm": 1.0} for s in range(15)])
    evidence = ev.build_evidence(rows)
    assert "skipped_updates" not in evidence
    assert [i["kind"] for i in evidence["incidents"]] == ["loss_scale_trouble"]


def test_the_all_ranks_view_keeps_each_ranks_skipped_updates():
    skipped = _rows([{"step": 0, "step_skipped": True, "step_skipped_by": "caller", "grad_norm": 1.0}])
    plain = [{**{k: v for k, v in r.items() if k != "step_skipped_by"}, "rank": 1, "step_skipped": False} for r in skipped]
    per_rank = {0: ev.build_evidence(skipped), 1: ev.build_evidence(plain)}
    combined = ev.combine_rank_evidence(per_rank)
    assert combined["skipped_updates_by_rank"] == [{"rank": 0, "skipped_updates": {"caller": 1, "scaler": 0, "both": 0}}]
    assert "skipped_updates_by_rank" not in ev.combine_rank_evidence({1: per_rank[1]})


# --- Unread gradients (section 2) ------------------------------------------------------------------


def _unread(rows: list[dict]) -> list[dict]:
    rows = [dict(r) for r in rows]
    rows[0]["grads_not_read"] = {"emb.weight": "a sparse gradient"}
    return _rows(rows)


def test_an_unread_gradient_cannot_hide_a_nan_observed_elsewhere():
    """The author's acceptance test, on a layer and on another parameter's gradient."""
    for nan in ({"layers": {"blk": {"mean": "nan", "std": 1.0, "abs_max": 1.0}}}, {"grad_norms": {"blk.weight": "nan"}}):
        rows = _unread([{"step": 0, "grad_norm": 1.0}, {"step": 1, "grad_norm": 1.0, **nan}])
        if "layers" in nan:
            rows[1]["layers"]["blk"]["mean"] = float("nan")
        else:
            rows[1]["grad_norms"]["blk.weight"] = float("nan")
        evidence = ev.build_evidence(rows)
        [found] = [i for i in evidence["incidents"] if i["kind"] == "non_finite"]
        assert found["step"] == 1
        assert evidence["kind_checks"]["non_finite"]["value"] == "checked"
        assert evidence["run_state"]["state"] == "unhealthy"


def test_an_unread_gradient_leaves_grad_spike_unavailable_and_names_it_for_stalled_weights():
    rows = _unread([{"step": s, "grad_norm": 1.0, "grad_norms": {"blk.weight": 1.0}} for s in range(4)])
    evidence = ev.build_evidence(rows)
    [entry] = [i for i in evidence["not_checked"] if i["check"] == "gradients"]
    assert entry["kinds"] == ["grad_spike"] and entry["parameters"] == ["emb.weight"]
    checks = evidence["kind_checks"]
    assert checks["grad_spike"]["value"] == "unavailable" and checks["grad_spike"]["check"] == "gradients"
    assert checks["non_finite"]["value"] == "checked" and "parameters_not_judged" not in checks["non_finite"]
    assert checks["stalled_weights"]["parameters_not_judged"] == ["emb.weight"]
    assert evidence["run_state"]["state"] == "degraded"


def test_a_spike_in_the_total_as_read_still_fires_beside_an_unread_gradient():
    body = BEHAVIOUR["a_spike_beside_an_unread_gradient"]
    evidence = ev.build_evidence(_rows(body["given"]["records"]))
    assert [i["step"] for i in evidence["incidents"] if i["kind"] == "grad_spike"] == [40]
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"


# --- A rank with no peer (section 2) ---------------------------------------------------------------
# The same words for replica fingerprints are held in `test_replica_attribution_reader.py`.


def test_a_lone_rank_with_batch_hashes_is_compared_with_no_one():
    from tensorquill import data_checks as dc

    rows = [{"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, "step": s,
             "data": {"batches": s + 1, "batch_hash": f"sha256:{s:064x}"}} for s in range(3)]
    assert dc._ranks_compared(dc._hashed_steps(rows)) == []
    assert dc.detect_duplicate_batches(rows) is None


def test_one_rank_with_batch_hashes_reads_not_configured_with_the_words():
    checks = {0: ev.kind_checks({**dict.fromkeys(ev.INPUT_NEEDS, 0), "steps": 5, "data": 5}, []),
              1: ev.kind_checks({**dict.fromkeys(ev.INPUT_NEEDS, 0), "steps": 5}, [])}
    status = {"ranks_compared": []}
    for judged in ({0: checks[0]}, checks):
        others = ev.other_kind_checks(status=status, status_expected=True, not_checked=[], flight_recorder=False,
                                      traincheck=False)
        found = ev.run_kind_checks(judged, others, memory={}, status=status)["duplicate_batches"]
        assert found["value"] == "not_configured" and found["note"] == "one rank observed, zero peers compared"
        assert "not_compared_ranks" not in found


# --- A rank silent after its capture had stopped (section 3) ---------------------------------------


def _silent_status(entry: dict) -> dict:
    others = {"rank": 0, "attempt": 1, "last_step": 300, "state": "active", "phase": "train"}
    return {"schema_version": 1, "run_id": "r1", "summary": "degraded", "world_size": 2, "missing_ranks": [],
            "ranks": [others, {"state": "silent", "phase": "train", "seconds_since_progress": 900.0, **entry}]}


def test_silent_after_capture_stopped_carries_the_two_keys_and_says_so():
    body = BEHAVIOUR["silent_after_capture_stopped"]
    [found] = ev.detect_watchdog_incidents(_silent_status(body["given"]["status_entry"]))
    assert found["kind"] == "rank_silent"
    assert {k: found[k] for k in ("capture_stopped", "capture_last_step")} == body["expected"]["incident_carries"]
    [rank] = [r for r in found["ranks"] if r["rank"] == 1]
    assert rank["capture_last_step"] == 120
    text = ev._describe(found)
    assert body["expected"]["words"] in text and "capture had stopped after step 120 (sink_error, 398 s ago)" in text


def test_silent_after_a_restart_that_stored_nothing_names_no_earlier_step():
    """The author's acceptance test: the incident uses only the current attempt's last recorded
    step. The earlier attempt reached step 100; the new one stored nothing, even where the status
    still shows the earlier attempt's step."""
    body = BEHAVIOUR["silent_after_a_restart_that_stored_nothing"]
    # The second shape (the earlier attempt's step still on the entry) is not one today's server
    # writes: `take_attempt` (server/src/watchdog.rs) clears `last_step`. It is read for the two
    # keys only; the rank's own sentence then shows the step the status gives.
    for entry in (body["given"]["status_entry"], {**body["given"]["status_entry"], "last_step": 100}):
        status = _silent_status(entry)
        status["ranks"][0]["last_step"] = 7
        [found] = ev.detect_watchdog_incidents(status)
        assert found["kind"] in body["expected"]["incident_kind_one_of"]
        assert {k: found[k] for k in ("capture_stopped", "capture_last_step")} == body["expected"]["incident_carries"]
        text = ev._describe(found)
        assert "capture had stopped before this attempt stored a step (sink_error, 42 s ago)" in text
        if entry.get("last_step") is None:
            assert body["expected"]["words_absent"] not in text


def test_a_job_stalled_with_capture_stopped_carries_the_keys_too():
    status = _silent_status({"rank": 1, "attempt": 1, "last_step": 120, "capture_stopped": {"reason": "sink_error", "seconds": 5.0}})
    status["summary"] = "stalled"
    status["ranks"][0]["state"] = "silent"
    [found] = ev.detect_watchdog_incidents(status)
    assert found["kind"] == "job_stalled" and found["capture_last_step"] == 120


def test_in_a_stalled_job_only_a_stopped_rank_gives_the_capture_keys():
    """As the server reads it: in `job_stalled`, a rank whose capture stopped and that is still
    beating (state `capture_stopped`) gives neither key, at the top level or on its own entry; the
    rank that went silent after its capture stopped gives both. Rank 0 is the beating one, so a
    reader that took the first unfinished rank by number would show its keys."""
    status = {"schema_version": 1, "run_id": "r1", "summary": "stalled", "world_size": 2, "missing_ranks": [],
              "ranks": [{"rank": 0, "attempt": 1, "last_step": 300, "state": "capture_stopped", "phase": "train",
                         "heartbeat_age_seconds": 2.0, "capture_stopped": {"reason": "sink_error", "seconds": 600.0}},
                        {"rank": 1, "attempt": 1, "last_step": 120, "state": "silent", "phase": "train",
                         "seconds_since_progress": 900.0, "capture_stopped": {"reason": "sink_error", "seconds": 398.0}}]}
    [found] = ev.detect_watchdog_incidents(status)
    assert found["kind"] == "job_stalled"
    assert (found["capture_stopped"], found["capture_last_step"]) == ({"reason": "sink_error", "seconds": 398.0}, 120)
    beating, silent = sorted(found["ranks"], key=lambda r: r["rank"])
    assert "capture_last_step" not in beating and silent["capture_last_step"] == 120
    assert "Rank 1's capture had stopped after step 120" in ev._describe(found)
    # With no rank stopped after its capture stopped, neither key.
    status["ranks"][1].pop("capture_stopped")
    [found] = ev.detect_watchdog_incidents(status)
    assert "capture_stopped" not in found and "capture_last_step" not in found
    assert all("capture_last_step" not in r for r in found["ranks"])


def test_silent_with_capture_running_has_neither_key():
    body = BEHAVIOUR["silent_with_capture_running"]
    [found] = ev.detect_watchdog_incidents(_silent_status(body["given"]["status_entry"]))
    assert not set(body["expected"]["incident_lacks"]) & set(found)
    assert all("capture_last_step" not in r for r in found["ranks"])
    assert "capture had stopped" not in ev._describe(found)


# --- A checkpoint whose model state is not identified (section 4) ----------------------------------


def _resume(components: dict) -> list[dict]:
    rows = [{"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, "step": s, "lr": [0.1]} for s in range(5)]
    rows += [{"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 2, "step": 3, "lr": [0.1],
              "checkpoint": {"load": {"components": components}}}]
    return rows


def test_a_checkpoint_with_no_identified_model_state():
    body = BEHAVIOUR["a_checkpoint_with_no_identified_model_state"]
    full = {"optimizer": {"entries": 2}, "rng": {}, "data": {}}
    [found] = [i for i in ev.build_evidence(_resume(full))["incidents"] if i["kind"] == "resume_incomplete"]
    assert found["changes"][0]["findings"] == body["expected"]["findings"]
    text = ev._describe(found)
    assert body["expected"]["words"] in text and body["expected"]["words_absent"] not in text


def test_a_checkpoint_with_no_optimizer_state_keeps_missing():
    body = BEHAVIOUR["a_checkpoint_with_no_optimizer_state"]
    [found] = [i for i in ev.build_evidence(_resume({"model": {}, "rng": {}, "data": {}}))["incidents"]
               if i["kind"] == "resume_incomplete"]
    assert found["changes"][0]["findings"] == body["expected"]["findings"]
    assert "optimizer not in the checkpoint" in ev._describe(found)


# --- One rank's evidence from a server report carries its dropped rows ------------------------------


def _store(tmp_path: Path, rank_entry: dict) -> Path:
    run = tmp_path / "store" / "runs" / "r1"
    folder = run / "rank=0" / "attempt=1"
    folder.mkdir(parents=True)
    (folder / "part-00000000-00000009.parquet").write_bytes(b"")
    report = {"schema_version": 1, "source": "tensorquill-server", "run_id": "r1", "rank": 0, "attempt": 1,
              "last_step": 9, "steps": 10, "incidents": [], "checked": list(ev.SERVER_KINDS),
              "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN}, "kind_checks": ev.kind_checks(ev.input_counts([]), []),
              "skipped_updates": {"caller": 1, "scaler": 0, "both": 0}}
    (run / "rank=0" / "incidents.json").write_text(json.dumps(report))
    status = {"schema_version": 1, "run_id": "r1", "summary": "active", "server_running": True, "refresh_seconds": 30.0,
              "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "incidents": [],
              "ranks": [{"rank": 0, "attempt": 1, "last_step": 9, "state": "active", **rank_entry},
                        {"rank": 1, "attempt": 1, "last_step": 9, "state": "active", "dropped_rows": 7}]}
    (run / "watchdog.json").write_text(json.dumps(status))
    return run


def test_one_ranks_evidence_from_a_server_report_carries_its_own_dropped_rows(tmp_path):
    run = _store(tmp_path, {"dropped_rows": 3, "dropped_row_keys": {"step": 3}})
    status = json.loads((run / "watchdog.json").read_text())
    evidence = ev._report_evidence(run / "rank=0", ev.read_server_report(run / "rank=0"), status)
    dropped = evidence["watchdog"]["dropped_rows"]
    assert dropped["rows"] == 3 and dropped["by_key"] == {"step": 3} and dropped["upper_bound"] is True
    assert dropped["note"]
    # The server's skipped updates are passed on unchanged.
    assert evidence["skipped_updates"] == {"caller": 1, "scaler": 0, "both": 0}
    clean = _store(tmp_path / "b", {})
    evidence = ev._report_evidence(clean / "rank=0", ev.read_server_report(clean / "rank=0"),
                                   json.loads((clean / "watchdog.json").read_text()))
    assert "dropped_rows" not in evidence["watchdog"]  # rank 1's rows are not this rank's


def test_the_loss_scale_streak_is_worded_as_scaler_confirmed_skips():
    found = _loss_scale(_rows(BEHAVIOUR["caller_skips_inside_a_run_of_scaler_skips"]["given"]["records"]))
    text = ev._describe(found)
    assert "10 consecutive scaler-confirmed skips among observations judged by this rule" in text
    assert "10 of 12 steps skipped in all" in text


def test_a_caller_skip_the_scaler_applied_ends_the_streak_and_is_a_recorded_observation():
    """The author's amended rule 2: with `scaler_applied: true` the caller's skip ends the scaler's
    streak and counts in `recorded_steps` (signed off by the author); with the outcome
    unknown it is passed over."""
    unknown = _loss_scale(_rows(BEHAVIOUR["a_caller_skip_of_unknown_scaler_outcome_inside_scaler_skips"]["given"]["records"]))
    assert (unknown["step"], unknown["consecutive_skips"], unknown["skipped_steps"], unknown["recorded_steps"]) == (10, 10, 10, 10)
    applied = _rows(BEHAVIOUR["a_caller_skip_the_scaler_applied_inside_scaler_skips"]["given"]["records"])
    assert _loss_scale(applied) is None
    after = _loss_scale(_rows(BEHAVIOUR["ten_scaler_skips_after_a_caller_skip_the_scaler_applied"]["given"]["records"]))
    assert (after["step"], after["consecutive_skips"], after["skipped_steps"], after["recorded_steps"]) == (17, 10, 15, 18)
    # The low-scale floor is read on either kind of caller's skip.
    for extra in ({}, {"scaler_applied": True}):
        low = _loss_scale(_rows([{"step": 2, "step_skipped": False, "grad_scale": 2.0},
                                 {"step": 3, "step_skipped": True, "step_skipped_by": "caller", "grad_scale": 0.5, **extra}]))
        assert low["reason"] == "scale" and low["consecutive_skips"] == 0 and low["skipped_steps"] == 0
    # As input: a caller's skip the scaler applied is an observation; one of unknown outcome is not.
    counts = ev.input_counts(_rows([{"step": 0, "step_skipped": True, "step_skipped_by": "caller"},
                                    {"step": 1, "step_skipped": True, "step_skipped_by": "caller", "scaler_applied": True}]))
    assert counts["loss_scale"] == 1


def test_the_store_view_keeps_each_ranks_skipped_updates_from_its_report(tmp_path):
    run = _store(tmp_path, {})
    evidence = ev.all_ranks_evidence(run)
    assert evidence["skipped_updates_by_rank"] == [{"rank": 0, "skipped_updates": {"caller": 1, "scaler": 0, "both": 0}}]


def test_skips_and_unread_gradients_in_one_run():
    """A caller's skip with a non-finite total gradient, beside a gradient never read: the skips are
    counted, the unread parameter is not judged for stalled weights, and grad_spike is unavailable. The
    Rust detectors gave the same until they were retired."""
    rows = _rows([{"step": s, "grad_norm": 1.0, "grad_norms": {"blk.weight": 1.0},
                   **({"step_skipped": True, "step_skipped_by": "caller", "grad_norm": "nan"} if s == 3 else {})}
                  for s in range(6)])
    rows[0]["grads_not_read"] = {"emb.weight": "a sparse gradient"}
    found = ev.build_evidence(rows)
    assert found["skipped_updates"] == {
        "caller": 1, "scaler": 0, "both": 0,
        "non_finite_gradients": {"steps": 1, "first_step": 3, "gradients": ["<total>"]}}
    assert found["kind_checks"]["stalled_weights"].get("parameters_not_judged") == ["emb.weight"]
    assert found["kind_checks"]["grad_spike"]["value"] == "unavailable"
