"""Steps newer than the last judgment (CLI-10): whether a row's evidence covers the newest step its records reach
(`freshness`), the block a row carries when it does not (`_with_freshness`), and its words in the printed listing
(`freshness_text`). The comment above `FRESHNESS_WHY` says what each reason means.

Divided out of `runs.py` on Dec 6, 2026, moved without a change: `tensorquill.runs` still gives every name
defined here.

Imports: the standard library only. It must not import `runs` or a `runs_*` module, which import it.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping


# Steps newer than the last judgment (CLI-10, lane AD5, Nov 21, 2026): the names lane AD1 uses in
# the watchers. A row whose evidence does not cover the newest step its records reach has
# `"freshness": {"current": false, "judged_to_step", "records_to_step", "why"}`; a row whose
# evidence covers it has no such key, as before. With `records_newer` the evidence's result is
# shown as it is, beside the block; with the other two no earlier result is carried over and the
# state is unknown. The listing reads no threshold, so `thresholds_changed` is never found here:
# it is named for a reader that gives thresholds, and handled as `nothing_judged` is.
FRESHNESS_WHY = ("records_newer", "thresholds_changed", "nothing_judged")


def _judged_to_step(evidence: Mapping[str, Any] | None) -> int | None:
    """The last step an evidence file says its incidents were judged to, or None when it does not
    say. Only a watcher's evidence taken from a server's report says so today: its `detection`
    (`source` "server") names the report's `report_last_step`. A file the command line writes
    names no step, so its judgment is dated by the file's time alone (`_read_evidence_file`)."""
    whole = lambda step: step if isinstance(step, int) and not isinstance(step, bool) else None
    # A watcher's own `freshness` block, written exactly when its judgment is not current, names
    # the step (it may be null: nothing judged). Wave AD's seam with the watchers in `evidence.py`.
    fresh = (evidence or {}).get("freshness")
    if isinstance(fresh, Mapping) and "judged_to_step" in fresh:
        return whole(fresh["judged_to_step"])
    detection = (evidence or {}).get("detection")
    if not isinstance(detection, Mapping):
        return None
    if detection.get("source") == "server":
        # Built from the report the watcher judged from: a current one, or inside its wait the
        # last current one. Either way it is the step judged.
        return whole(detection.get("report_last_step"))
    if detection.get("source") == "python":
        # The watcher's fallback judged every record it read from the store at that look.
        return whole(detection.get("stored_last_step"))
    return None


def _judged_nothing(evidence: Mapping[str, Any] | None) -> bool:
    """Whether an evidence file judged no step: its run state says `no_steps`."""
    reasons = ((evidence or {}).get("run_state") or {}).get("reasons") if isinstance(evidence, Mapping) else None
    return any(isinstance(r, Mapping) and r.get("code") == "no_steps" for r in reasons or ())


def freshness(looked: Iterable[tuple[Mapping[str, Any] | None, Mapping[str, Any], int | None]],
              records_to_step: int | None) -> dict[str, Any] | None:
    """The row's `freshness` block, or None when its evidence covers the newest step its records
    reach. `looked` has, for each rank whose evidence file was read, `(evidence, look, step)`:
    the evidence, what `_read_evidence_file` said of it, and the last step of that rank's records.

    A rank is covered when no step of its records was read (there is none to be newer), when its
    evidence names a judged step at or past its records' last step, or, naming none, when the
    file is not older than its records and judged some step. It is not
    covered when its records have a step and its evidence judged none (`nothing_judged`), when
    the step it names is below its records' (`records_newer`), or when it names none and the
    file is older than the records (`records_newer`, `judged_to_step` null: the file does not say
    how far it got). `nothing_judged` only when every rank's evidence judged nothing; otherwise
    `records_newer`, as of the lowest judged step when every rank names one. A rank whose evidence
    judged nothing while its records have a step names none, so beside it `judged_to_step` is null:
    another rank's judged step is not the run's."""
    listed = [(evidence, look, step) for evidence, look, step in looked if evidence is not None]
    if not listed:
        return None
    judged = [_judged_to_step(evidence) for evidence, _, _ in listed]
    nothing = [_judged_nothing(evidence) and step is not None for evidence, _, step in listed]

    def covered(at: int) -> bool:
        evidence, look, step = listed[at]
        if step is None:  # no step read of its records: none to be newer than the judgment
            return True
        if nothing[at]:
            return False
        if judged[at] is not None:
            return judged[at] >= step
        return look.get("state") != "older_than_records"

    if all(covered(at) for at in range(len(listed))):
        return None
    if all(nothing):
        return {"current": False, "judged_to_step": None, "records_to_step": records_to_step, "why": "nothing_judged"}
    named = [step for step, empty in zip(judged, nothing) if not empty]
    lowest = min(named) if named and not any(nothing) and all(s is not None for s in named) else None
    return {"current": False, "judged_to_step": lowest, "records_to_step": records_to_step, "why": "records_newer"}


def _with_freshness(row: dict[str, Any], block: Mapping[str, Any] | None) -> dict[str, Any]:
    """Put `block` on `row`. With `records_newer` the row is as its evidence made it; with the
    other two the evidence's result is not carried over: the state is unknown, and the incidents,
    the first incident and the kinds checked are not known."""
    if block is None:
        return row
    row["freshness"] = dict(block)
    if block["why"] != "records_newer":
        row["run_state"] = "unknown"
        row["incidents"] = row["first_incident"] = row["kinds_checked"] = None
        for key in ("ranks_with_incidents", "rank_incidents_not_known", "kinds_not_stated", "replica_not_raised",
                    "activation_not_raised", "activation_not_checked"):
            row.pop(key, None)
    return row


def freshness_text(block: Mapping[str, Any]) -> str:
    """`as of step 40; records reach step 55`, and in words where a step is not known."""
    judged, reach = block.get("judged_to_step"), block.get("records_to_step")
    said = (f"as of step {judged}" if judged is not None
            else "as of no step judged" if block.get("why") == "nothing_judged"
            else "as of a step its evidence file does not name")
    said += f"; records reach step {reach}" if reach is not None else "; the step its records reach is not known"
    if block.get("why") == "thresholds_changed":
        said += "; judged under other thresholds, so its earlier result is not shown and its state is unknown"
    elif block.get("why") == "nothing_judged":
        said += "; its evidence judged no step, so no result is shown and its state is unknown"
    return said
