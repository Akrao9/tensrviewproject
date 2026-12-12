"""Run the predeclared validation cases of twelve existing detector kinds and score each against its expectation.

Written Dec 12, 2026. Each case of `validate_detectors_expected.json` (beside this file) names a row of the 0.1.0
detector list, the kind, the type of case (positive, control, boundary, confounder, missing), a plan and the expected
outcome, derived from the rule's text and the plant and fixed before any case ran. This script runs the plan as a real
CPU capture (a small training loop under `tensorquill.init`, several ranks under `torch.distributed.run` with Gloo,
or a server started with `python -m tensorquill serve` and its judge), reads what a reader of TensorQuill reports
(`build_evidence`, the all-ranks view of a store, `compare_replicas`, the server's `watchdog.json`), and scores it:

- by kind first: an incident of another kind never satisfies a case, and every other incident is listed under
  `secondary` (reviewed, not discarded);
- then by the predeclared window (the step, or the steps, the incident must be dated in) and by location (the
  parameter, module, router and expert, ranks, attempt or checkpoint findings the case names);
- a control or a missing-input case passes only when the kind's `kind_checks` entry reads what the case expects:
  a clean control must read `checked` with enough history (else INCONCLUSIVE: a rule that never looked proves
  nothing), and a missing-input case must not read checked.

Statuses: PASS, FAIL, BLOCKED (needs hardware or a service this host does not have; the case gives the command),
NOT RUN (a requirement is missing here, such as another lane's script), INCONCLUSIVE (the run could not decide, as the
Flight Recorder dry run on torch 2.15). Each entry of the summary says whether its proof is of the rule's arithmetic
(`rule`: records or dumps a test made) or of the capture pipeline (`pipeline`: a real capture). Where a case
carries `rule_prediction`, a FAIL whose actual outcome matches it is a limit of the rule's design, not of its code
(`failure_class` `rule_design`).

    python examples/validate_detectors.py --list
    python examples/validate_detectors.py --out runs/validate --case 03 --case 04-control --seeds 1,2
    python examples/validate_detectors.py --out runs/validate                  # every case, seeds 1 and 2

`--case` takes a case ID, a row number (`03`) or a kind (`grad_spike`), and may be given more than once. Each case
and seed writes under `<out>/<case>/seed<N>/`, and `<out>/summary.json` holds one entry a case and seed: row, kind,
case, type, expected, actual, status, proof, command, platform, seed, artifact path, and the secondary incidents.
The server cases need the server binary (`--server-bin`, else `TENSORQUILL_SERVER_BIN`, else this tree's debug build)
and pyarrow; without them they are NOT RUN. `12-pos-seeded-kinds` calls `seeded_kinds.py --toy --case resume_lr_change`
(`--seeded-kinds`, else beside this file) and is NOT RUN when that script is not there.

Exit status: 0 every case selected passed; 1 a case failed; 2 bad arguments, or no case could run for a missing
requirement; 3 nothing failed but a case is BLOCKED, NOT RUN or INCONCLUSIVE (not proven).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
SDK = HERE.parent
REPO = SDK.parent
EXPECTED = HERE / "validate_detectors_expected.json"
PASS, FAIL, BLOCKED, NOT_RUN, INCONCLUSIVE = "PASS", "FAIL", "BLOCKED", "NOT RUN", "INCONCLUSIVE"
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_PROVEN = 0, 1, 2, 3
CLEAN_KINDS_TOLERANCE = 1e-6


class Missing(Exception):
    """A requirement of a case that this host does not have: the case is NOT RUN, with the reason."""


def load_expectations(path: Path = EXPECTED) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def select(cases: list[dict[str, Any]], wanted: list[str]) -> list[dict[str, Any]]:
    """The cases named by ID, row number or kind, in the file's order; every case when nothing is named. A name that
    matches no case raises ValueError."""
    if not wanted:
        return list(cases)
    chosen: list[dict[str, Any]] = []
    for name in wanted:
        found = [c for c in cases if name in (c["id"], c["row"], c["kind"])]
        if not found:
            raise ValueError(f"no case, row or kind named {name!r}")
        chosen.extend(c for c in found if c not in chosen)
    return [c for c in cases if c in chosen]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


DEVICE = {"name": "cpu"}
CUDA_RUNNERS = ("dense", "moe")


def platform_line() -> str:
    try:
        import torch

        version = torch.__version__
        where = torch.cuda.get_device_name() if DEVICE["name"] == "cuda" else "CPU"
    except ImportError:
        version, where = "no torch", "CPU"
    return f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, torch {version}, {where}"


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment of a child process: this tree's SDK first on the path, no TensorQuill setting of the caller's."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL")}
    env["PYTHONPATH"] = os.pathsep.join([str(SDK / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.update(extra or {})
    return env


def incidents_of(evidence: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(evidence, dict):
        return []
    found = [i for i in evidence.get("incidents") or () if isinstance(i, dict)]
    found += [i for i in evidence.get("run_incidents") or () if isinstance(i, dict) and i not in found]
    return found


def _names(items: Any, key: str) -> list[str]:
    out = []
    for item in items or ():
        if isinstance(item, dict) and item.get(key) is not None:
            out.append(str(item[key]))
        elif isinstance(item, str):
            out.append(item)
    return out


def _experts(incident: dict[str, Any]) -> list[int]:
    found: list[int] = []
    for key in ("overloaded", "dead", "experts"):
        for value in incident.get(key) or ():
            if isinstance(value, int) and value not in found:
                found.append(value)
    return found


def _groups_changed(change: dict[str, Any]) -> list[int]:
    expected, resumed = change.get("expected_lr") or [], change.get("resumed_lr") or []
    return [i for i, (e, n) in enumerate(zip(expected, resumed)) if abs(n - e) > CLEAN_KINDS_TOLERANCE * abs(e)]


def location_of(kind: str, incident: dict[str, Any]) -> dict[str, Any]:
    """What an incident says about where it is, read from its own keys."""
    if kind in ("grad_spike", "update_spike"):
        return {"parameters": _names(incident.get("parameters"), "name"), "trigger": incident.get("trigger", "total")}
    if kind == "stalled_weights":
        return {"parameters": _names(incident.get("parameters"), "name")}
    if kind == "activation_spike":
        modules = [m for m in incident.get("modules") or () if isinstance(m, dict)]
        return {"modules": [m.get("module") for m in modules], "stats": [m.get("stat") for m in modules]}
    if kind in ("duplicate_batches", "rank_silent"):
        ranks = incident.get("ranks") or []
        return {"ranks": sorted(r["rank"] if isinstance(r, dict) else r for r in ranks),
                **({"assessment": incident.get("assessment")} if kind == "rank_silent" else {})}
    if kind in ("resume_lr_change", "resume_data_mismatch", "resume_incomplete"):
        changes = [c for c in incident.get("changes") or () if isinstance(c, dict)]
        return {"changes": [{"step": c.get("step"), "attempt": c.get("attempt"), "finding": c.get("finding"),
                             "matched_step": c.get("matched_step"), "groups_changed": _groups_changed(c),
                             "findings": [[f.get("component"), f.get("finding"), f.get("tensors")]
                                          for f in c.get("findings") or () if isinstance(f, dict)]}
                            for c in changes], "note": incident.get("note")}
    if kind in ("moe_imbalance", "routing_entropy_collapse"):
        return {"router": incident.get("router"), "experts": _experts(incident),
                "routers": _names(incident.get("routers"), "router")}
    return {}


def _location_problems(case: dict[str, Any], incident: dict[str, Any], window_step: int | None) -> list[str]:
    want = case.get("location") or {}
    kind = case["kind"]
    where = location_of(kind, incident)
    problems = []
    if "parameters_include" in want:
        missing = [p for p in want["parameters_include"] if p not in where.get("parameters", [])]
        if missing:
            problems.append(f"parameters {where.get('parameters')} do not name {missing}")
    if "first_parameter" in want and (where.get("parameters") or [None])[0] != want["first_parameter"]:
        problems.append(f"first parameter is {(where.get('parameters') or [None])[0]!r}, not {want['first_parameter']!r}")
    if "first_module" in want and (where.get("modules") or [None])[0] != want["first_module"]:
        problems.append(f"first module is {(where.get('modules') or [None])[0]!r}, not {want['first_module']!r}")
    if "stat" in want and (where.get("stats") or [None])[0] != want["stat"]:
        problems.append(f"first module's stat is {(where.get('stats') or [None])[0]!r}, not {want['stat']!r}")
    if "ranks" in want and where.get("ranks") != want["ranks"]:
        problems.append(f"ranks {where.get('ranks')} are not {want['ranks']}")
    if "assessment" in want and where.get("assessment") != want["assessment"]:
        problems.append(f"assessment {where.get('assessment')!r} is not {want['assessment']!r}")
    if "router" in want and where.get("router") != want["router"]:
        problems.append(f"router {where.get('router')!r} is not {want['router']!r}")
    if "experts_include" in want:
        missing = [e for e in want["experts_include"] if e not in where.get("experts", [])]
        if missing:
            problems.append(f"experts {where.get('experts')} do not include {missing}")
    changes = where.get("changes")
    if changes is not None:
        at = [c for c in changes if window_step is None or c["step"] == window_step] or changes[:1]
        first = at[0] if at else {}
        if want.get("attempt") == "resumed" and first.get("attempt") != case.get("_resumed_attempt"):
            problems.append(f"attempt {first.get('attempt')} is not the resumed attempt {case.get('_resumed_attempt')}")
        if "groups_changed" in want and first.get("groups_changed") != want["groups_changed"]:
            problems.append(f"groups changed {first.get('groups_changed')} are not {want['groups_changed']}")
        if "finding" in want and first.get("finding") != want["finding"]:
            problems.append(f"finding {first.get('finding')!r} is not {want['finding']!r}")
        if "finding_in" in want and first.get("finding") not in want["finding_in"]:
            problems.append(f"finding {first.get('finding')!r} is not one of {want['finding_in']}")
        if "matched_step" in want and first.get("matched_step") != want["matched_step"]:
            problems.append(f"matched step {first.get('matched_step')} is not {want['matched_step']}")
        if "findings_include" in want:
            have = {(f[0], f[1]) for f in first.get("findings") or ()}
            missing = [f for f in want["findings_include"] if tuple(f) not in have]
            if missing:
                problems.append(f"findings {sorted(have)} lack {missing}")
        inside = want.get("inside_load")
        if inside:
            there = [c for c in changes if c["step"] == inside["step"]]
            named = [f[2] for c in there for f in c.get("findings") or () if f[1] == "missing_tensors"]
            if not any(sorted(t or []) == sorted(inside["tensors"]) for t in named):
                problems.append(f"no missing_tensors {inside['tensors']} at step {inside['step']} (found {there})")
    return problems


def window_steps(case: dict[str, Any], facts: dict[str, Any]) -> tuple[int | None, int | None]:
    """The first and last step an incident may be dated at (None: open), from the case's window and, for a stall,
    from the steps the capture checked weights on (a capture fact, read from the records)."""
    window = case.get("window") or {}
    if "at" in window:
        return window["at"], window["at"]
    if "from" in window or "to" in window:
        return window.get("from"), window.get("to")
    stall = window.get("stall_check")
    if stall:
        checks = sorted(facts.get("weight_checks") or [])
        after = [c for i, c in enumerate(checks) if i > 0 and checks[i - 1] >= stall["freeze_step"] - 1]
        need, slack = stall["checks"], stall["slack_checks"]
        if len(after) < need:
            return None, -1
        return after[need - 1], after[min(len(after) - 1, need - 1 + slack)]
    return None, None


def kind_check_problem(case: dict[str, Any], check: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """(status, reason) when the kind's entry of kind_checks is not what the case asks, else (None, None)."""
    want = case.get("kind_check")
    if not want:
        return None, None
    value = (check or {}).get("value")
    if value not in want["value"]:
        if want["value"] == ["checked"] and case["expect"] in ("clean", "clean_steps"):
            return INCONCLUSIVE, f"kind_checks reads {value!r}, not checked: a control whose rule did not look proves nothing"
        return FAIL, f"kind_checks reads {value!r}, expected one of {want['value']}"
    if "enough_history" in want and value == "checked" and bool((check or {}).get("enough_history")) != want["enough_history"]:
        status = INCONCLUSIVE if want["enough_history"] else FAIL
        return status, f"kind_checks enough_history is {(check or {}).get('enough_history')}, expected {want['enough_history']}"
    return None, None


def score(case: dict[str, Any], outcome: dict[str, Any]) -> dict[str, Any]:
    """The status of one run of a case: a pure function of the case (its expectation) and what the run gave
    (`evidence`, `facts` read from the records, and the runner's own `status` where it decided one)."""
    kind, expect = case["kind"], case["expect"]
    if outcome.get("status") in (BLOCKED, NOT_RUN, INCONCLUSIVE, FAIL) and outcome.get("decided"):
        return {"status": outcome["status"], "actual": outcome.get("actual", ""), "reason": outcome.get("reason", "")}
    evidence = outcome.get("evidence")
    facts = outcome.get("facts") or {}
    found = [i for i in incidents_of(evidence) if i.get("kind") == kind]
    secondary = sorted({(str(i.get("kind")), i.get("step") if isinstance(i.get("step"), int) else -1)
                        for i in incidents_of(evidence) if i.get("kind") != kind})
    check = ((evidence or {}).get("kind_checks") or {}).get(kind)
    out: dict[str, Any] = {"secondary": [list(s) for s in secondary], "kind_check": check,
                           "actual": [{"step": i.get("step"), **location_of(kind, i)} for i in found][:3]}
    if expect == "pytest_pass":
        ok = outcome.get("exit_code") == 0
        return {**out, "status": PASS if ok else FAIL, "reason": f"pytest exit {outcome.get('exit_code')}"}
    if expect == "inconclusive_on_cpu":
        code = outcome.get("exit_code")
        if code == 3:
            return {**out, "status": INCONCLUSIVE, "reason": "the script read NOT PROVEN (exit 3), as predeclared"}
        if code == 0 and found:
            return {**out, "status": PASS, "reason": "collective_hang reported where the dumps could be read"}
        return {**out, "status": FAIL, "reason": f"exit {code}, {len(found)} incident(s) of the kind"}
    for key in ("unread_at",):
        if key in case:
            value = facts.get("grad_norm_at", {}).get(str(case[key]), "absent")
            if value is not None:
                return {**out, "status": FAIL, "reason": f"the record of step {case[key]} reads grad_norm {value!r}, not null"}
    if expect in ("clean_steps", "insufficient"):
        return {**out, **score_replica_steps(case, facts)}
    status, why = kind_check_problem(case, check)
    if status == FAIL:
        return {**out, "status": FAIL, "reason": why}
    if expect in ("clean", "not_checked"):
        stopped = facts.get("stopped_looks") or []
        if stopped:
            first = stopped[0]
            moment = _moment(first["at"], facts.get("stall"))
            secondary_kinds = sorted({k for look in stopped for k in look.get("kinds") or ()})
            return {**out, "secondary": out["secondary"] + [[k, -1] for k in secondary_kinds if k != kind],
                    "status": FAIL, "reason": f"rank(s) {first['ranks']} read stopped in {len(stopped)} look(s), first "
                    f"{moment} (summary {first['summary']}, raised {first.get('kinds') or 'nothing'})"}
        if found:
            return {**out, "status": FAIL, "reason": f"{len(found)} {kind} incident(s) where none is expected (first at step {found[0].get('step')})",
                    **_design_class(case, False, facts)}
        if expect == "not_checked":
            want = case["not_checked"]
            entries = [n for n in (evidence or {}).get("not_checked") or () if isinstance(n, dict) and n.get("check") == want["check"]]
            if not any(want["reason_contains"] in str(n.get("reason")) for n in entries):
                return {**out, "status": FAIL, "reason": f"no not_checked entry {want['check']} saying {want['reason_contains']!r} (found {entries[:2]})"}
        if case.get("below_precision_listed"):
            listed = (check or {}).get("below_precision")
            if not listed:
                return {**out, "status": FAIL, "reason": "no stall listed under kind_checks.stalled_weights.below_precision"}
        for other in case.get("also_clean") or ():
            if any(i.get("kind") == other for i in incidents_of(evidence)):
                return {**out, "status": FAIL, "reason": f"{other} raised beside it"}
        if status == INCONCLUSIVE:
            return {**out, "status": INCONCLUSIVE, "reason": why}
        return {**out, "status": PASS, "reason": "no incident of the kind" + (f"; kind_checks {check.get('value')}" if check else "")}
    if expect in ("incident", "observation"):
        if case.get("window", {}).get("during"):
            return {**out, **score_silent(case, facts)}
        if case.get("window", {}).get("steps"):
            return {**out, **score_replica_drift(case, facts)}
        low, high = window_steps(case, facts)
        if high == -1:
            return {**out, "status": INCONCLUSIVE, "reason": "the capture did not check weights often enough after the freeze to place the window"}
        inside = [i for i in found if isinstance(i.get("step"), int) and (low is None or i["step"] >= low) and (high is None or i["step"] <= high)]
        if not found:
            return {**out, "status": FAIL, "reason": f"no {kind} incident (window {low} to {high})", **_design_class(case, True, facts)}
        if not inside:
            return {**out, "status": FAIL, "reason": f"{kind} dated at {[i.get('step') for i in found]}, outside {low} to {high}",
                    **_design_class(case, True, facts)}
        problems = _location_problems(case, inside[0], low if low == high else None)
        if problems:
            return {**out, "status": FAIL, "reason": "; ".join(problems)}
        if expect == "observation" and "observation" not in str(inside[0].get("note", "")):
            return {**out, "status": FAIL, "reason": "reported, but not as an observation"}
        if case.get("also_clean"):
            for other in case["also_clean"]:
                if any(i.get("kind") == other for i in incidents_of(evidence)):
                    return {**out, "status": FAIL, "reason": f"{other} raised beside it, where the counts stayed balanced"}
        if status == INCONCLUSIVE:
            return {**out, "status": INCONCLUSIVE, "reason": why}
        return {**out, "status": PASS, "reason": f"{kind} at step {inside[0]['step']} (window {low} to {high})"}
    return {**out, "status": INCONCLUSIVE, "reason": f"no scoring for expect {expect!r}"}


def _design_class(case: dict[str, Any], expected_incident: bool, facts: dict[str, Any]) -> dict[str, Any]:
    """For a FAIL: whether the actual outcome is what the rule's text predicts (`rule_design`, a limit of the rule)."""
    prediction = case.get("rule_prediction")
    if prediction == "conditional_grad_rise" and expected_incident:
        rise = facts.get("grad_rise")
        if rise is not None and rise <= 0:
            return {"failure_class": "rule_design", "detail": f"the total gradient norm did not rise at the seeded step (rise {rise:.6g}); the rule flags only when it rises"}
        return {"failure_class": "defect_candidate", "detail": f"the total gradient norm rose by {rise}; the rule text predicts a flag"}
    if prediction == "uncertain" and not expected_incident:
        return {"failure_class": "rule_design", "detail": "the rule reads the pre-clip total, so a clipped gradient's rise lowers the threshold although the update applied stayed bounded"}
    return {}


def score_replica_drift(case: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    result = facts.get("replica") or {}
    raised = {r["step"]: r.get("parameters") for r in result.get("replica_drift") or ()}
    want = case["window"]["steps"]
    if sorted(raised) != sorted(want):
        return {"status": FAIL, "reason": f"replica_drift raised at {sorted(raised)}, expected {want}"}
    location = case.get("location") or {}
    for step, params in (location.get("drift_params") or {}).items():
        if sorted(raised.get(int(step)) or []) != sorted(params):
            return {"status": FAIL, "reason": f"step {step} raised for {raised.get(int(step))}, expected {params}"}
    entries = [a for a in result.get("attribution") or () if a.get("by") == "fingerprints"]
    for step, outliers in (location.get("outliers") or {}).items():
        at = [a for a in entries if a.get("step") == int(step)]
        if not at or at[0].get("verdict") != "attributed" or at[0].get("outliers") != outliers:
            return {"status": FAIL, "reason": f"step {step}: attribution {at[:1]}, expected outliers {outliers}"}
    if location.get("attribution") == "two_ranks":
        bad = [a for a in entries if a.get("verdict") != "inconclusive" or a.get("why") != "two_ranks" or a.get("outliers")]
        if bad or not entries:
            return {"status": FAIL, "reason": f"two ranks: attribution entries {bad[:2] or entries[:2]}, expected inconclusive two_ranks"}
    return {"status": PASS, "reason": f"replica_drift at {sorted(raised)} on the planted parameters"}


def score_replica_steps(case: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    result = facts.get("replica") or {}
    raised = {r["step"] for r in result.get("replica_drift") or ()}
    steps = {s["step"]: s for s in result.get("steps") or ()}
    if case["expect"] == "insufficient":
        held = [s for n, s in steps.items() if n >= case["steps_from"]]
        late = sorted(raised & {n for n in steps if n >= case["steps_from"]})
        if late:
            return {"status": FAIL, "reason": f"replica_drift raised on held steps {late}"}
        if not held or any(s.get("coverage") == "complete" for s in held):
            return {"status": FAIL, "reason": f"held steps read {[(s['step'], s.get('coverage')) for s in held][:4]}, expected insufficient"}
        return {"status": PASS, "reason": f"{len(held)} held step(s) insufficient, nothing raised for them"}
    bad = sorted(raised & set(case["steps"]))
    if bad:
        return {"status": FAIL, "reason": f"replica_drift raised on {bad}"}
    for step, params in (case.get("signatures_differ") or {}).items():
        entry = steps.get(int(step)) or {}
        if entry.get("signatures") != "differ" or sorted(entry.get("signature_parameters") or []) != sorted(params):
            return {"status": FAIL, "reason": f"step {step}: signatures {entry.get('signatures')} on {entry.get('signature_parameters')}, expected differ on {params}"}
    missing = [s for s in case["steps"] if s not in steps]
    if missing:
        return {"status": INCONCLUSIVE, "reason": f"steps {missing} were not compared"}
    return {"status": PASS, "reason": f"steps {case['steps']} raised nothing"}


STOPPED_STATES = ("silent", "lost", "unresponsive")


def stopped_looks(looks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The looks at the server's status in which some rank read stopped (silent, lost or unresponsive), whatever the
    incident: a run whose other ranks had finished reads `job_stalled`, not `rank_silent`, and a liveness negative must
    not pass on that difference."""
    found = []
    for look in looks:
        ranks = [[r[0], r[1]] for r in look.get("ranks") or () if r[1] in STOPPED_STATES]
        if ranks:
            found.append({"at": look["at"], "ranks": ranks, "summary": look.get("summary"), "kinds": look.get("kinds") or []})
    return found


def _moment(at: float, stall: dict[str, Any] | None) -> str:
    """When `at` fell against the planted stall or pause: during it, or how long after it ended."""
    if not stall:
        return "with no stall or pause planted"
    if at <= stall["end"]:
        return f"{at - stall['start']:.1f} s into the planted stall or pause"
    return f"{at - stall['end']:.1f} s after the planted stall or pause ended"


def score_silent(case: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    seen = facts.get("silent_seen") or []
    stall = facts.get("stall") or {}
    if not stall:
        return {"status": INCONCLUSIVE, "reason": "the stalled rank wrote no stall times"}
    start, end = stall["start"], stall["end"]
    during = [s for s in seen if start <= s["at"] <= end + 1.0]
    if not during:
        return {"status": FAIL, "reason": f"no rank_silent in the status between {start:.1f} and {end + 1.0:.1f} (seen {len(seen)})"}
    first = during[0]
    want = case.get("location") or {}
    if "ranks" in want and first.get("ranks") != want["ranks"]:
        return {"status": FAIL, "reason": f"rank_silent named {first.get('ranks')}, expected {want['ranks']}"}
    if "assessment" in want and first.get("assessment") != want["assessment"]:
        return {"status": FAIL, "reason": f"assessment {first.get('assessment')}, expected {want['assessment']}"}
    if case.get("recovers"):
        after = [s for s in facts.get("looks") or () if s["at"] > end + 2.0]
        if not after or any(s.get("silent") for s in after[-3:]):
            return {"status": FAIL, "reason": "the status still raised rank_silent after the rank stepped again"}
    return {"status": PASS, "reason": f"rank_silent naming {first.get('ranks')} {first['at'] - start:.1f} s after the stall began"}


def _tensorquill():
    sys.path.insert(0, str(SDK / "src")) if str(SDK / "src") not in sys.path else None
    import tensorquill

    return tensorquill


def _dense_model(torch: Any, dim: int = 32, blocks: int = 4) -> Any:
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(dim, dim)

        def forward(self, x: Any) -> Any:
            return x + torch.nn.functional.gelu(self.lin(x))

    class Dense(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(Block() for _ in range(blocks))
            self.head = nn.Linear(dim, 1)

        def forward(self, x: Any) -> Any:
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    return Dense()


def _teacher(torch: Any, dim: int = 32) -> tuple[Any, Any]:
    """A fixed random teacher (seed 1234), the same for every case and seed: the student learns a real function."""
    gen = torch.Generator().manual_seed(1234)
    return torch.randn(dim, dim, generator=gen) / math.sqrt(dim), torch.randn(dim, generator=gen)


def _quiet_init(tensorquill: Any, model: Any, **options: Any) -> Any:
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return tensorquill.init(model, **options)


def _quiet_close(session: Any) -> None:
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        session.close()


def _records_facts(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "weight_checks": [r["step"] for r in records if "weight_norms" in r],
        "grad_norm_at": {str(r["step"]): r.get("grad_norm", "absent") for r in records},
        "steps": len(records),
    }


def run_dense(case: dict[str, Any], seed: int, folder: Path) -> dict[str, Any]:
    """A small residual MLP learning a fixed teacher, trained on CPU under `tensorquill.init`, with the case's plan
    planted by the training loop (tensor hooks on gradients, a forward hook registered before `init`, the
    learning rate, a frozen parameter group)."""
    import torch

    tensorquill = _tensorquill()
    plan = case["plan"]
    torch.manual_seed(seed)
    dtype = getattr(torch, plan.get("dtype", "float32"))
    device = torch.device(DEVICE["name"])
    model = _dense_model(torch).to(device=device, dtype=dtype)
    w1, w2 = _teacher(torch)
    params = dict(model.named_parameters())
    lr = plan.get("lr", 1e-3)
    freeze = plan.get("freeze")
    groups = [{"params": [p for n, p in params.items() if not (freeze and n == freeze["param"])], "lr": lr}]
    if freeze:
        groups.append({"params": [params[freeze["param"]]], "lr": lr})
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)
    state = {"step": -1, "micro": 0}
    multiplier = {name: 1.0 for name in params}
    for name, param in params.items():
        param.register_hook(lambda grad, name=name: grad * multiplier[name] if multiplier[name] != 1.0 else grad)
    act = plan.get("act")
    if act:
        module = dict(model.named_modules())[act["module"]]

        def planted(_module: Any, _inputs: Any, output: Any) -> Any:
            if act["from"] <= state["step"] < act["to"] and state["micro"] == act.get("microbatch", state["micro"]):
                return output * act["factor"]
            return output

        module.register_forward_hook(planted)
    run_id = f"{case['id']}-s{seed}"
    path = folder / f"{run_id}.rank0.jsonl"
    options: dict[str, Any] = {"run_id": run_id, "every": 10, "sink": tensorquill.JsonlSink(path), "heartbeat_seconds": None,
                               "updates": bool(plan.get("updates", False))}
    for key in ("grads", "weights", "layers"):
        if key in plan:
            options[key] = tuple(plan[key]) if isinstance(plan[key], list) else plan[key]
    session = _quiet_init(tensorquill, model, **options)
    data = torch.Generator().manual_seed(seed + 100)
    micro = int(plan.get("micro", 1))
    grad_scale = plan.get("grad_scale") or {}
    sustained = plan.get("grad_scale_from") or {}
    loss_scale = plan.get("loss_scale") or {}
    lr_scale = plan.get("lr_scale") or {}
    for step in range(plan["steps"]):
        state["step"] = step
        for name in params:
            factor = (grad_scale.get(str(step)) or {}).get(name, 1.0)
            if name in sustained and step >= sustained[name][0]:
                factor *= sustained[name][1]
            multiplier[name] = factor
        if freeze:
            frozen = step >= freeze["from"] and (freeze["to"] is None or step < freeze["to"])
            optimizer.param_groups[1]["lr"] = 0.0 if frozen else lr
        scale = lr_scale.get(str(step), 1.0)
        for group in optimizer.param_groups:
            group["lr"] = group["lr"] * scale
        optimizer.zero_grad()
        for index in range(micro):
            state["micro"] = index
            x = torch.randn(32, 32, generator=data).to(dtype)
            y = (torch.tanh(x.float() @ w1) @ w2 + 0.05 * torch.randn(32, generator=data)).to(dtype)
            x, y = x.to(device), y.to(device)
            loss = ((model(x).squeeze(-1) - y) ** 2).mean() / micro * loss_scale.get(str(step), 1.0)
            loss.backward()
        if plan.get("clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["clip"])
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = group["lr"] / scale
        session.log(loss=loss.detach() * micro)
    _quiet_close(session)
    records = tensorquill.load_records(path)
    evidence = tensorquill.build_evidence(path, below_precision=plan.get("below_precision", "shown"))
    facts = _records_facts(records)
    seeded = next((int(s) for s in lr_scale), None)
    if seeded is not None:
        key = "clip_grad_norm" if plan.get("clip") else "grad_norm"
        by_step = {r["step"]: r.get(key) for r in records}
        now, before = by_step.get(seeded), by_step.get(seeded - 1)
        facts["grad_rise"] = (now - before) if isinstance(now, float) and isinstance(before, float) else None
    return {"evidence": evidence, "facts": facts, "artifact": str(path)}


def _schedule(torch: Any, optimizer: Any) -> Any:
    def factor(step: int) -> float:
        if step < 20:
            return (step + 1) / 20
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - 20) / 180)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_resume(case: dict[str, Any], seed: int, folder: Path) -> dict[str, Any]:
    """Two attempts on one file: warmup then cosine decay, two parameter groups; the first saves after
    `save_after` and stops after `stop_after`, the second resumes at `save_after + 1` from that save, restoring all of
    it (`full`) or the weights alone (`weights_only`), with any group's rate scaled after the load."""
    import torch

    tensorquill = _tensorquill()
    plan = case["plan"]
    run_id = f"{case['id']}-s{seed}"
    path = folder / f"{run_id}.rank0.jsonl"
    w1, w2 = _teacher(torch)
    data = torch.Generator().manual_seed(seed + 100)

    def build() -> tuple[Any, Any, Any]:
        torch.manual_seed(seed)
        model = _dense_model(torch)
        optimizer = torch.optim.AdamW([{"params": model.blocks.parameters(), "lr": 1e-3},
                                       {"params": model.head.parameters(), "lr": 1e-4}])
        return model, optimizer, _schedule(torch, optimizer)

    def train(session: Any, model: Any, optimizer: Any, scheduler: Any, first: int, last: int,
              save_after: int | None) -> dict[str, Any] | None:
        saved = None
        for step in range(first, last + 1):
            x = torch.randn(32, 32, generator=data)
            y = torch.tanh(x @ w1) @ w2
            loss = ((model(x).squeeze(-1) - y) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            session.log(loss=loss.detach())
            if step == save_after:
                saved = copy.deepcopy({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "scheduler": scheduler.state_dict()})
                session.checkpoint(saved)
        return saved

    model, optimizer, scheduler = build()
    session = _quiet_init(tensorquill, model, run_id=run_id, every=5, sink=tensorquill.JsonlSink(path), heartbeat_seconds=None)
    saved = train(session, model, optimizer, scheduler, 0, plan["stop_after"], plan["save_after"])
    _quiet_close(session)
    time.sleep(0.01)
    model, optimizer, scheduler = build()
    start = plan["save_after"] + 1
    session = _quiet_init(tensorquill, model, run_id=run_id, every=5, sink=tensorquill.JsonlSink(path), heartbeat_seconds=None,
                          start_step=start)
    loaded = copy.deepcopy(saved)
    model.load_state_dict(loaded["model"])
    if plan["resume"] == "full":
        optimizer.load_state_dict(loaded["optimizer"])
        scheduler.load_state_dict(loaded["scheduler"])
        session.checkpoint(loaded, event="load")
    else:
        session.checkpoint({"model": loaded["model"]}, event="load")
    for index, factor in (plan.get("group_scale") or {}).items():
        scheduler.base_lrs[int(index)] *= factor
        optimizer.param_groups[int(index)]["lr"] *= factor
    train(session, model, optimizer, scheduler, start, 100, None)
    _quiet_close(session)
    records = tensorquill.load_records(path, all_attempts=True)
    attempts = sorted({r["attempt"] for r in records})
    case["_resumed_attempt"] = attempts[-1] if attempts else None
    evidence = tensorquill.build_evidence(path)
    return {"evidence": evidence, "facts": {"attempts": attempts}, "artifact": str(path)}


def _moe_model(torch: Any, top_k: int, softmax_gate: bool, experts: int = 8, dim: int = 64) -> Any:
    nn = torch.nn

    class Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(128, dim)
            linear = nn.Linear(dim, experts)
            self.gate = nn.Sequential(linear, nn.Softmax(-1)) if softmax_gate else linear
            self.experts = nn.ModuleList(nn.Linear(dim, dim) for _ in range(experts))
            self.head = nn.Linear(dim, 128)

        def gate_linear(self) -> Any:
            return self.gate[0] if softmax_gate else self.gate

        def forward(self, tokens: Any) -> Any:
            h = self.embed(tokens)
            scores = self.gate(h)
            probs = scores if softmax_gate else scores.softmax(-1)
            weights, chosen = probs.topk(top_k, dim=-1)
            stacked = torch.stack([expert(h) for expert in self.experts], -2)
            picked = (stacked.gather(-2, chosen[..., None].expand(*chosen.shape, h.shape[-1])) * weights[..., None]).sum(-2)
            logits = self.head(h + picked)
            return torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())

    return Toy()


def run_moe(case: dict[str, Any], seed: int, folder: Path) -> dict[str, Any]:
    """A toy mixture of experts (8 experts, top-k of the case's plan) whose gate is an `nn.Linear` returning logits (or,
    for `gate_softmax`, a Sequential returning probabilities), on tokens made from a fixed repeating pattern with noise, so
    the language model has something to learn. A skew raises one expert's gate bias; a sharpening multiplies the gate's
    weight and bias, which keeps every token's top-k (and so the counts) and lowers its routing entropy."""
    import torch

    tensorquill = _tensorquill()
    plan = case["plan"]
    torch.manual_seed(seed)
    device = torch.device(DEVICE["name"])
    model = _moe_model(torch, plan["top_k"], bool(plan.get("gate_softmax"))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    run_id = f"{case['id']}-s{seed}"
    path = folder / f"{run_id}.rank0.jsonl"
    options: dict[str, Any] = {"run_id": run_id, "every": 10, "sink": tensorquill.JsonlSink(path), "heartbeat_seconds": None}
    if plan.get("routers", True):
        options["routers"] = {"gate": tensorquill.Router(8, plan["top_k"])}
        options["token_entropy"] = bool(plan.get("token_entropy", False))
    session = _quiet_init(tensorquill, model, **options)
    data = torch.Generator().manual_seed(seed + 100)
    batch, seq = int(plan.get("batch", 8)), int(plan.get("seq", 32))
    base = torch.arange(seq) * 7 % 128
    skew, sharpen = plan.get("skew"), plan.get("sharpen")
    for step in range(plan["steps"]):
        gate = model.gate_linear()
        with torch.no_grad():
            if skew and step == skew["from"]:
                gate.bias[skew["expert"]] += skew["bias"]
            if sharpen and step == sharpen["from"]:
                gate.weight.mul_(sharpen["factor"])
                gate.bias.mul_(sharpen["factor"])
        offsets = torch.randint(0, 128, (batch, 1), generator=data)
        noise = (torch.rand(batch, seq, generator=data) < 0.1) * torch.randint(0, 128, (batch, seq), generator=data)
        tokens = ((base[None, :] + offsets + noise) % 128).to(device)
        loss = model(tokens)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        session.log(loss=loss.detach())
    _quiet_close(session)
    records = tensorquill.load_records(path)
    return {"evidence": tensorquill.build_evidence(path), "facts": {"steps": len(records)}, "artifact": str(path)}


def run_data_checkpoint(case: dict[str, Any], seed: int, folder: Path) -> dict[str, Any]:
    """`data_checkpoint_check.py --case <case> --seed <seed>` in a child process, then its rank file read by `build_evidence`.
    The script's own PASS line and exit status are kept beside the score, not used for it."""
    name = case["plan"]["case"]
    command = [sys.executable, str(HERE / "data_checkpoint_check.py"), "--case", name, "--out", str(folder), "--seed", str(seed)]
    done = subprocess.run(command, capture_output=True, text=True, env=child_env(), timeout=600)
    (folder / "script.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    path = folder / f"data-{name}.rank0.jsonl"
    if not path.exists():
        return {"status": FAIL, "decided": True, "reason": f"the script wrote no records (exit {done.returncode})",
                "command": command, "artifact": str(folder)}
    tensorquill = _tensorquill()
    records = tensorquill.load_records(path, all_attempts=True)
    attempts = sorted({r["attempt"] for r in records})
    case["_resumed_attempt"] = attempts[-1] if attempts else None
    return {"evidence": tensorquill.build_evidence(path), "facts": {"script_exit": done.returncode},
            "command": command, "artifact": str(path)}


def server_binary(given: str | None) -> Path | None:
    for candidate in (given, os.environ.get("TENSORQUILL_SERVER_BIN"),
                      str(REPO / "server" / "target" / "debug" / "tensorquill-server")):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


class Serve:
    """`python -m tensorquill serve` on loopback with its judge, on a store of the case's own, with the state folder that
    holds the senders' token under the case's folder too (its senders are started with the same one)."""

    def __init__(self, folder: Path, binary: Path, *extra: str) -> None:
        self.store = folder / "store"
        self.env = child_env({"TENSORQUILL_SERVER_BIN": str(binary), "XDG_STATE_HOME": str(folder / "state"),
                              "XDG_CACHE_HOME": str(folder / "cache")})
        command = [sys.executable, "-m", "tensorquill", "serve", "--listen", "127.0.0.1:0", "--store", str(self.store),
                   "--http-listen", "127.0.0.1:0", "--judge-interval", "0.2", "--flush-seconds", "0.2", *extra]
        self.log = open(folder / "serve.log", "w", encoding="utf-8")
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.log, text=True, env=self.env,
                                        cwd=str(SDK), start_new_session=True)
        deadline = time.monotonic() + 60
        self.endpoint = None
        while time.monotonic() < deadline:
            line = self.process.stdout.readline()
            if not line:
                break
            self.log.write(line)
            if line.startswith("tensorquill-server listening on "):
                self.endpoint = "grpc://127.0.0.1:" + line.strip().rsplit(":", 1)[1]
                break
        if self.endpoint is None:
            self.stop()
            raise Missing("serve did not start its server (see serve.log)")
        import threading

        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self) -> None:
        try:
            for line in iter(self.process.stdout.readline, ""):
                self.log.write(line)
        except (OSError, ValueError):
            pass

    def status(self, run_id: str) -> dict[str, Any] | None:
        try:
            return json.loads((self.store / "runs" / run_id / "watchdog.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(10)
        self.log.close()


def _needs_server(binary: Path | None) -> Path:
    if binary is None:
        raise Missing("the server is not built in this tree (cargo build --manifest-path server/Cargo.toml) and no --server-bin was given")
    try:
        import pyarrow.flight  # noqa: F401
    except ImportError as error:
        raise Missing("the flight extra is not installed (pip install 'tensorquill[flight]')") from error
    return binary


def torchrun(nproc: int, script: list[str], env: dict[str, str], log: Path, timeout: float) -> int:
    """`torch.distributed.run` on loopback with a free port, bounded by `timeout`: past it, its process group is ended."""
    command = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={nproc}", "--master-addr", "127.0.0.1",
               "--master-port", str(free_port()), *script]
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(SDK), start_new_session=True)
        try:
            return process.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(10)
            return -1


def worker_data(plan: dict[str, Any], folder: Path, run_id: str, seed: int) -> None:
    """One rank of the duplicate-batch cases: a linear model on 96 samples, the loader the plan names."""
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

    tensorquill = _tensorquill()
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(seed)
    data = TensorDataset(torch.randn(96, 4), torch.randn(96, 1))
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), 1e-2)
    kind = plan["sampler"]
    if kind == "shared_random":
        loader = DataLoader(data, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(seed))
        sampler = None
    else:
        sampler = DistributedSampler(data, num_replicas=2 if kind == "distributed" else 1,
                                     rank=rank if kind == "distributed" else 0, shuffle=True, seed=seed)
        loader = DataLoader(data, batch_size=4, sampler=sampler)
    session = _quiet_init(tensorquill, model, run_id=run_id, every=4, heartbeat_seconds=None,
                          sink=tensorquill.JsonlSink(folder / f"{run_id}.rank{rank}.jsonl"))
    if plan.get("watch", True):
        loader = session.watch_loader(loader)
    step = 0
    epoch = 0
    while step < plan["steps"]:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for x, y in loader:
            loss = ((model(x) - y) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            session.log(loss=loss.detach())
            step += 1
            if step >= plan["steps"] or (plan.get("stop_rank") == rank and step > plan.get("stop_after", 10 ** 9)):
                break
        if plan.get("stop_rank") == rank and step > plan.get("stop_after", 10 ** 9):
            break
        epoch += 1
    _quiet_close(session)
    dist.destroy_process_group()


def run_ranks_data(case: dict[str, Any], seed: int, folder: Path, binary: Path | None) -> dict[str, Any]:
    """Two Gloo ranks write their files; each is sent to a judged server with `flight.send_file`; the run's all-ranks
    view of the store is the evidence once the judge has compared the ranks (or, with no hashes, once both ranks are
    reported)."""
    binary = _needs_server(binary)
    run_id = f"{case['id']}-s{seed}"
    plan = case["plan"]
    script = [str(Path(__file__).resolve()), "--worker", "data", "--worker-plan", json.dumps(plan), "--worker-dir",
              str(folder), "--worker-run", run_id, "--worker-seed", str(seed)]
    code = torchrun(plan["ranks"], script, child_env(), folder / "ranks.log", 300)
    if code != 0:
        return {"status": FAIL, "decided": True, "reason": f"the ranks exited {code} (see ranks.log)", "artifact": str(folder)}
    tensorquill = _tensorquill()
    from tensorquill.flight import send_file

    server = Serve(folder, binary, "--flush-steps", "50", "--watchdog-seconds", "0.2")
    try:
        os.environ["XDG_STATE_HOME"], saved = str(folder / "state"), os.environ.get("XDG_STATE_HOME")
        try:
            for rank in range(plan["ranks"]):
                if not send_file(folder / f"{run_id}.rank{rank}.jsonl", server.endpoint, run_id, rank, timeout=60.0):
                    return {"status": FAIL, "decided": True, "reason": f"rank {rank}'s file was not stored", "artifact": str(folder)}
        finally:
            if saved is None:
                os.environ.pop("XDG_STATE_HOME", None)
            else:
                os.environ["XDG_STATE_HOME"] = saved
        deadline = time.monotonic() + 60
        status = None
        while time.monotonic() < deadline:
            status = server.status(run_id)
            if status and (status.get("ranks_compared") or (not plan.get("watch", True) and time.monotonic() > deadline - 50)):
                break
            time.sleep(0.2)
        time.sleep(0.6)
        evidence = tensorquill.evidence.all_ranks_evidence(server.store / "runs" / run_id)
    finally:
        server.stop()
    return {"evidence": evidence, "facts": {"status": status}, "artifact": str(server.store / "runs" / run_id)}


def worker_silent(plan: dict[str, Any], folder: Path, run_id: str, seed: int, endpoint: str | None) -> None:
    """One rank of the liveness cases: steps every `step_seconds` and streams live (with heartbeats) when given an endpoint;
    the plan's rank stalls (alive, not stepping), pauses in a phase, or starts late. It writes the times it stalled."""
    import torch
    import torch.distributed as dist

    tensorquill = _tensorquill()
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    late = plan.get("late") or {}
    if late.get("rank") == rank and not late.get("after_init"):
        time.sleep(late["seconds"])
    torch.manual_seed(seed + rank)
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), 1e-2)
    options: dict[str, Any] = {"run_id": run_id, "every": 1, "heartbeat_seconds": 0.2,
                               "sink": tensorquill.JsonlSink(folder / f"{run_id}.rank{rank}.jsonl")}
    if endpoint:
        options["endpoint"] = endpoint
    session = _quiet_init(tensorquill, model, **options)
    if late.get("rank") == rank and late.get("after_init"):
        time.sleep(late["seconds"])
    stall, phase = plan.get("stall") or {}, plan.get("phase") or {}
    for step in range(plan["steps"]):
        if stall.get("rank") == rank and step == stall["at"]:
            start = time.time()
            time.sleep(stall["seconds"])
            (folder / f"stall.rank{rank}.json").write_text(json.dumps({"start": start, "end": time.time()}))
        if phase.get("rank") == rank and step == phase["at"]:
            start = time.time()
            with session.phase(phase["name"]):
                time.sleep(phase["seconds"])
            (folder / f"stall.rank{rank}.json").write_text(json.dumps({"start": start, "end": time.time()}))
        x = torch.randn(8, 4)
        loss = model(x).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        session.log(loss=loss.detach())
        time.sleep(plan["step_seconds"])
    _quiet_close(session)
    dist.destroy_process_group()


def run_silent(case: dict[str, Any], seed: int, folder: Path, binary: Path | None) -> dict[str, Any]:
    """Two Gloo ranks streaming live to a judged server whose watchdog is set short (--silent-seconds from the plan,
    --silent-factor 0, --pause-seconds 60, --start-seconds 20); the driver reads `watchdog.json` every 0.2 s while the
    ranks train, and keeps when `rank_silent` was in it. Without a server (`server: false`) the ranks write files only
    and the evidence is rank 1's own."""
    plan = case["plan"]
    run_id = f"{case['id']}-s{seed}"
    tensorquill = _tensorquill()
    from tensorquill.evidence import detect_watchdog_incidents

    server = None
    env = child_env()
    if plan.get("server", True):
        binary = _needs_server(binary)
        server = Serve(folder, binary, "--flush-steps", "20", "--watchdog-seconds", "0.2", "--silent-seconds",
                       str(plan["silent_seconds"]), "--silent-factor", "0", "--critical-seconds", "30",
                       "--pause-seconds", "60", "--start-seconds", "20")
        env = server.env
    script = [str(Path(__file__).resolve()), "--worker", "silent", "--worker-plan", json.dumps(plan), "--worker-dir",
              str(folder), "--worker-run", run_id, "--worker-seed", str(seed)]
    if server is not None:
        script += ["--worker-endpoint", server.endpoint]
    command = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={plan['ranks']}", "--master-addr",
               "127.0.0.1", "--master-port", str(free_port()), *script]
    looks: list[dict[str, Any]] = []
    silent_seen: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    try:
        with open(folder / "ranks.log", "w", encoding="utf-8") as out:
            process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(SDK),
                                       start_new_session=True)
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                if server is not None:
                    status = server.status(run_id)
                    found = [i for i in detect_watchdog_incidents(status) if i.get("kind") == "rank_silent"] if status else []
                    now = time.time()
                    kinds = sorted({str(i.get("kind")) for i in detect_watchdog_incidents(status)}) if status else []
                    looks.append({"at": now, "summary": (status or {}).get("summary"), "silent": bool(found), "kinds": kinds,
                                  "ranks": [[r.get("rank"), r.get("state"), r.get("last_step")]
                                            for r in (status or {}).get("ranks") or () if isinstance(r, dict)]})
                    for incident in found:
                        silent_seen.append({"at": now, **location_of("rank_silent", incident)})
                    if found and len(statuses) < 5:
                        statuses.append({"at": now, "status": status})
                time.sleep(0.2)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(10)
                return {"status": FAIL, "decided": True, "reason": "the ranks did not finish in 180 s", "artifact": str(folder)}
            if process.returncode != 0:
                return {"status": FAIL, "decided": True, "reason": f"the ranks exited {process.returncode} (see ranks.log)",
                        "artifact": str(folder)}
        if server is not None:
            time.sleep(1.0)
            evidence = tensorquill.evidence.all_ranks_evidence(server.store / "runs" / run_id)
        else:
            evidence = tensorquill.build_evidence(folder / f"{run_id}.rank1.jsonl")
    finally:
        if server is not None:
            server.stop()
    stall = None
    for rank in range(plan["ranks"]):
        marker = folder / f"stall.rank{rank}.json"
        if marker.exists():
            stall = json.loads(marker.read_text())
    (folder / "looks.json").write_text(json.dumps({"looks": looks, "silent_seen": silent_seen, "stall": stall,
                                                   "statuses_when_silent": statuses}))
    if case["expect"] == "clean" and silent_seen:
        evidence = {**evidence, "run_incidents": [*(evidence.get("run_incidents") or []),
                                                  {"kind": "rank_silent", "step": None, "seen_live": silent_seen[0]}]}
    return {"evidence": evidence, "facts": {"looks": looks, "silent_seen": silent_seen, "stall": stall,
                                            "stopped_looks": stopped_looks(looks)},
            "artifact": str(folder)}


def run_replica(case: dict[str, Any], seed: int, folder: Path) -> dict[str, Any]:
    """`replica_check.py --cpu` under `torch.distributed.run` (Gloo) with the plan's ranks and flags; its rank files
    read again by `compare_replicas`, the comparison the all-ranks view makes for local files."""
    plan = case["plan"]
    script = [str(HERE / "replica_check.py"), "--cpu", "--out", str(folder), *plan["args"]]
    code = torchrun(plan["nproc"], script, child_env(), folder / "replica_check.log", 300)
    tensorquill = _tensorquill()
    from tensorquill.evidence import compare_replicas

    records = []
    for path in sorted(folder.glob("*/*.rank*.jsonl")):
        records += tensorquill.load_records(path, all_attempts=True)
    if not records:
        return {"status": FAIL, "decided": True, "reason": f"replica_check wrote no records (exit {code})", "artifact": str(folder)}
    result = compare_replicas(records)
    raised = [{"kind": "replica_drift", **r} for r in result.get("replica_drift") or ()]
    evidence = {"incidents": raised, "kind_checks": {"replica_drift": {"value": "checked" if result.get("steps") else "unavailable"}}}
    return {"evidence": evidence, "facts": {"replica": result, "script_exit": code}, "artifact": str(folder)}


def run_flight_recorder(case: dict[str, Any], seed: int, folder: Path) -> dict[str, Any]:
    command = [sys.executable, str(HERE / "flight_recorder_hang_check.py"), *case["plan"]["args"], "--out", str(folder / "fr"),
               "--master-port", str(free_port())]
    done = subprocess.run(command, capture_output=True, text=True, env=child_env(), timeout=600)
    (folder / "script.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    evidence = None
    result = folder / "fr" / "result.json"
    if result.exists():
        document = json.loads(result.read_text())
        evidence = document.get("evidence") if isinstance(document.get("evidence"), dict) else None
    return {"evidence": evidence, "exit_code": done.returncode, "command": command, "artifact": str(folder / "fr")}


def run_pytest(case: dict[str, Any], seed: int, folder: Path) -> dict[str, Any]:
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", case["plan"]["test"]]
    done = subprocess.run(command, capture_output=True, text=True, env=child_env(), cwd=str(SDK), timeout=600)
    (folder / "pytest.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    return {"exit_code": done.returncode, "command": command, "artifact": str(folder / "pytest.log")}


def run_seeded_kinds(case: dict[str, Any], seed: int, folder: Path, script: Path | None) -> dict[str, Any]:
    """Another lane's `seeded_kinds.py --toy --case <name>`, scored from the evidence its planted arm wrote."""
    if script is None or not script.is_file():
        raise Missing("seeded_kinds.py is not in this tree (give --seeded-kinds)")
    name = case["plan"]["case"]
    command = [sys.executable, str(script), "--toy", "--case", name, "--out", str(folder / "out")]
    done = subprocess.run(command, capture_output=True, text=True, env=child_env(), timeout=1800)
    (folder / "script.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    verdict = folder / "out" / f"{name}.verdict.json"
    tensorquill = _tensorquill()
    planted = [p for p in sorted((folder / "out").glob("*.jsonl")) if "control" not in p.name]
    if not planted:
        return {"status": FAIL, "decided": True, "reason": f"the script wrote no planted capture (exit {done.returncode})",
                "command": command, "artifact": str(folder)}
    evidence = tensorquill.build_evidence(planted[0])
    return {"evidence": evidence, "facts": {"script_exit": done.returncode,
                                             "verdict": json.loads(verdict.read_text()) if verdict.exists() else None},
            "command": command, "artifact": str(planted[0])}


SEEDED_STATUSES = ("PASS", "FAIL", "BLOCKED", "NOT RUN", "INCONCLUSIVE")


def run_seeded_rows(case: dict[str, Any], seed: int, folder: Path, script: Path | None) -> dict[str, Any]:
    """Another lane's predeclared cases of one row: `seeded_kinds.py --toy --case rowNN --seed N`, whose scored rows,
    one a case, it appends to `<out>/summary.jsonl` (row, kind, case, case_type, expected, actual, status). Those rows
    are taken into this matrix as that script scored them; this runner does not score them again."""
    if script is None or not script.is_file():
        raise Missing("seeded_kinds.py is not in this tree (give --seeded-kinds)")
    out = folder / "out"
    command = [sys.executable, str(script), "--toy", "--case", case["plan"]["selector"], "--seed", str(seed),
               "--out", str(out)]
    done = subprocess.run(command, capture_output=True, text=True, env=child_env(), timeout=3600)
    (folder / "script.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    summary = out / "summary.jsonl"
    rows = [json.loads(line) for line in summary.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if summary.is_file() else []
    if not rows:
        return {"status": FAIL, "decided": True, "command": command, "artifact": str(folder),
                "reason": f"the script wrote no summary rows (exit {done.returncode}; see script.log)"}
    return {"status": "EXTERNAL", "decided": True, "rows": rows, "command": command, "artifact": str(summary),
            "exit_code": done.returncode}


def external_entries(case: dict[str, Any], outcome: dict[str, Any], seed: int, where: str) -> list[dict[str, Any]]:
    """The matrix entries of the rows an external script scored: its case, type, expectation, result and status kept,
    a status outside this runner's five read as INCONCLUSIVE, the case's row and kind checked against the row run."""
    entries = []
    for row in outcome["rows"]:
        status = row.get("status") if row.get("status") in SEEDED_STATUSES else INCONCLUSIVE
        wrong_row = str(row.get("row")) != case["row"]
        entries.append({
            "row": str(row.get("row")), "kind": row.get("kind"), "case": f"{case['row']}-sk-{row.get('case')}",
            "type": row.get("case_type"), "expected": row.get("expected"), "actual": row.get("actual"),
            "status": FAIL if wrong_row else status,
            "reason": f"row {row.get('row')} came back for {case['plan']['selector']}" if wrong_row else str(row.get("detail", "")),
            "proof": case["proof"], "command": outcome.get("command"), "platform": row.get("platform") or where,
            "seed": row.get("seed", seed), "artifact": outcome.get("artifact"), "scored_by": "seeded_kinds.py",
        })
    if outcome.get("exit_code") not in (0, 1, 3):
        entries.append({
            "row": case["row"], "kind": case["kind"], "case": f"{case['row']}-sk-exit", "type": "external",
            "expected": "exit 0, 1 or 3", "actual": outcome.get("exit_code"), "status": FAIL,
            "reason": f"seeded_kinds.py exited {outcome.get('exit_code')} after {len(outcome['rows'])} summary rows; cases after them may be missing (see script.log)",
            "proof": case["proof"], "command": outcome.get("command"), "platform": where, "seed": seed,
            "artifact": outcome.get("artifact"), "scored_by": "validate_detectors.py",
        })
    return entries


def run_case(case: dict[str, Any], seed: int, folder: Path, args: argparse.Namespace) -> dict[str, Any]:
    runner = case["runner"]
    if runner == "blocked":
        return {"status": BLOCKED, "decided": True, "reason": case["blocked"]["why"], "command": case["blocked"]["command"]}
    table: dict[str, Callable[[], dict[str, Any]]] = {
        "dense": lambda: run_dense(case, seed, folder),
        "resume": lambda: run_resume(case, seed, folder),
        "moe": lambda: run_moe(case, seed, folder),
        "data_checkpoint": lambda: run_data_checkpoint(case, seed, folder),
        "ranks_data": lambda: run_ranks_data(case, seed, folder, server_binary(args.server_bin)),
        "silent": lambda: run_silent(case, seed, folder, server_binary(args.server_bin)),
        "replica": lambda: run_replica(case, seed, folder),
        "flight_recorder": lambda: run_flight_recorder(case, seed, folder),
        "pytest": lambda: run_pytest(case, seed, folder),
        "external_seeded_kinds": lambda: run_seeded_kinds(case, seed, folder, args.seeded_kinds),
        "seeded_kinds_rows": lambda: run_seeded_rows(case, seed, folder, args.seeded_kinds),
    }
    try:
        return table[runner]()
    except Missing as why:
        return {"status": NOT_RUN, "decided": True, "reason": str(why)}


def seeds_for(case: dict[str, Any], seeds: list[int]) -> list[int]:
    """Cases whose outcome cannot depend on a seed run once: those scored from fixed unit-test dumps, the external
    scripts with no seed of their own, and the blocked ones."""
    if case["runner"] in ("pytest", "blocked", "replica", "flight_recorder", "external_seeded_kinds"):
        return seeds[:1]
    return seeds


def campaign(cases: list[dict[str, Any]], seeds: list[int], out: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    shared: dict[tuple[str, int], dict[str, Any]] = {}
    where = platform_line()
    for case in cases:
        for seed in seeds_for(case, seeds):
            folder = out / case["id"] / f"seed{seed}"
            base = case.get("shares_run_with")
            started = time.monotonic()
            if base and (base, seed) in shared:
                outcome = shared[(base, seed)]
            else:
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    outcome = run_case(case, seed, folder, args)
                except Exception as error:  # noqa: BLE001
                    outcome = {"status": FAIL, "decided": True, "reason": f"the run raised {type(error).__name__}: {error}"}
                shared[(case["id"], seed)] = outcome
            if outcome.get("rows"):
                for entry in external_entries(case, outcome, seed, where):
                    entries.append(entry)
                    print(f"{entry['status']:12} {entry['case'][:34]:34} seed {seed}  {entry['reason'][:120]}", flush=True)
                (out / "summary.json").write_text(json.dumps({"platform": where, "entries": entries}, indent=1, default=str))
                continue
            scored = score(case, outcome)
            entry = {
                "row": case["row"], "kind": case["kind"], "case": case["id"], "type": case["type"],
                "expected": case["expect"], "actual": scored.get("actual"), "status": scored["status"],
                "reason": scored.get("reason", ""), "proof": case["proof"],
                "command": outcome.get("command") or [sys.executable, str(Path(__file__).resolve()), "--case", case["id"],
                                                      "--seeds", str(seed), "--out", "<new folder>"],
                "platform": where, "seed": seed, "artifact": outcome.get("artifact"), "seconds": round(time.monotonic() - started, 2),
                "secondary": scored.get("secondary", []),
                **({"failure_class": scored["failure_class"], "detail": scored.get("detail")} if "failure_class" in scored else {}),
                **({"kind_check": {k: scored["kind_check"].get(k) for k in ("value", "records", "records_needed", "enough_history", "reason") if k in scored["kind_check"]}}
                   if isinstance(scored.get("kind_check"), dict) else {}),
                **({"blocked": case["blocked"]} if case.get("blocked") else {}),
            }
            entries.append(entry)
            print(f"{entry['status']:12} {case['id']:34} seed {seed}  {entry['reason']}", flush=True)
            (out / "summary.json").write_text(json.dumps({"platform": where, "entries": entries}, indent=1, default=str))
    return entries


def exit_status(entries: list[dict[str, Any]]) -> int:
    states = [e["status"] for e in entries]
    if FAIL in states:
        return EXIT_FAIL
    if states and all(s == NOT_RUN for s in states):
        return EXIT_USAGE
    if any(s != PASS for s in states):
        return EXIT_NOT_PROVEN
    return EXIT_PASS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", action="append", default=[], help="a case ID, row number or kind (repeat for more); default all")
    parser.add_argument("--seeds", default=None, help="comma-separated seeds (default: the file's, 1,2)")
    parser.add_argument("--out", type=Path, help="a new folder for the runs and summary.json")
    parser.add_argument("--list", action="store_true", help="print the cases and exit")
    parser.add_argument("--expected", type=Path, default=EXPECTED, help=argparse.SUPPRESS)
    parser.add_argument("--server-bin", help="the tensorquill-server binary for the server cases")
    parser.add_argument("--cuda", action="store_true",
                        help="run the dense and MoE cases (rows 03 to 06, 15 and 17) on the CUDA device; the others are left out")
    parser.add_argument("--seeded-kinds", type=Path, default=HERE / "seeded_kinds.py", help="path of seeded_kinds.py")
    parser.add_argument("--worker", choices=("data", "silent"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-plan", help=argparse.SUPPRESS)
    parser.add_argument("--worker-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-run", help=argparse.SUPPRESS)
    parser.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--worker-endpoint", help=argparse.SUPPRESS)
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return EXIT_USAGE if stop.code else EXIT_PASS
    if args.worker:
        plan = json.loads(args.worker_plan)
        if args.worker == "data":
            worker_data(plan, args.worker_dir, args.worker_run, args.worker_seed)
        else:
            worker_silent(plan, args.worker_dir, args.worker_run, args.worker_seed, args.worker_endpoint)
        return EXIT_PASS
    expectations = load_expectations(args.expected)
    try:
        cases = select(expectations["cases"], args.case)
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(expectations["seeds"])
    except ValueError as error:
        print(f"validate_detectors.py: {error}", file=sys.stderr)
        return EXIT_USAGE
    if args.cuda:
        cases = [c for c in cases if c["runner"] in CUDA_RUNNERS]
    if args.list:
        for case in cases:
            print(f"{case['id']:34} {case['kind']:26} {case['type']:11} {case['proof']:9} expects {case['expect']}")
        return EXIT_PASS
    if args.out is None:
        print("validate_detectors.py: --out is required to run cases", file=sys.stderr)
        return EXIT_USAGE
    if args.out.exists() and any(args.out.iterdir()):
        print(f"validate_detectors.py: {args.out} is not empty; give a new folder", file=sys.stderr)
        return EXIT_USAGE
    if args.cuda:
        try:
            import torch
        except ImportError:
            torch = None
        if torch is None or not torch.cuda.is_available():
            print("validate_detectors.py: --cuda needs PyTorch with a CUDA device", file=sys.stderr)
            return EXIT_USAGE
        DEVICE["name"] = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)
    entries = campaign(cases, seeds, args.out, args)
    counts = {s: sum(1 for e in entries if e["status"] == s) for s in (PASS, FAIL, BLOCKED, NOT_RUN, INCONCLUSIVE)}
    print(" ".join(f"{k}: {v}" for k, v in counts.items()))
    return exit_status(entries)


if __name__ == "__main__":
    sys.exit(main())
