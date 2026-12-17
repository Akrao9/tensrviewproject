"""The evidence in words: the text summary (`incident_summary`, `_all_ranks_summary`), each incident's
sentence (`_describe`, `incident_line`), the first incident, the expert-load table (`expert_load_table`), the
lines for stopped ranks' stacks and the run's end.

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`, `evidence_records`, `evidence_moe`, `evidence_steps`, `evidence_weights`, `evidence_liveness`,
`evidence_thresholds`, `evidence_checks`, `evidence_status`, `evidence_replica`, `evidence_whole`, `evidence_all_ranks`. It must not
import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import bisect
import contextvars
import json
import time
from typing import Any, Iterable, Mapping

from . import evidence_system as _ev_system
from .resume_config_checks import describe as _describe_resume_config
from .kind_support import proven_words
from . import evidence_common as _ev_common
from . import evidence_kinds as _ev_kinds
from . import evidence_records as _ev_records
from . import evidence_moe as _ev_moe
from . import evidence_steps as _ev_steps
from . import evidence_weights as _ev_weights
from . import evidence_frozen as _ev_frozen
from . import evidence_liveness as _ev_liveness
from . import evidence_thresholds as _ev_thresholds
from . import evidence_checks as _ev_checks
from . import evidence_status as _ev_status
from . import evidence_replica as _ev_replica
from . import evidence_whole as _ev_whole
from . import evidence_all_ranks as _ev_all_ranks


def stopped_stacks_line(found: Mapping[str, Any] | None) -> str | None:
    """The stack grouping in a sentence or two, for the summary text, or None."""
    if not isinstance(found, Mapping):
        return None
    groups = found.get("groups") or []
    without = found.get("ranks_without_stack") or []
    tail = ""
    if without:
        tail = (f" Rank{'s' if len(without) != 1 else ''} {_ev_common._rank_ranges(without, 8)} sent no stack"
                " (no heartbeat, stopped for less than `stack_seconds`, or unresponsive), so"
                f" {'they are' if len(without) != 1 else 'it is'} not compared.")

    def place(group: Mapping[str, Any]) -> str:
        text = _where(group.get("where") or {})
        if group.get("caller"):
            text += f", called from {_where(group['caller'])}"
        return text

    verdict = found.get("verdict")
    if verdict == "no_stacks":
        return "Stacks: no stopped rank sent its stack, so nothing is said about where they are." + tail
    if verdict == "one_stack":
        return (f"Stacks: only rank {groups[0]['rank_ranges']} sent a stack ({place(groups[0])}), so there is nothing to"
                " compare it with and no rank is named." + tail)
    if verdict == "all_alike":
        return (f"Stacks: all {len(groups[0]['ranks'])} stopped ranks that sent one are at the same place"
                f" ({place(groups[0])}); no rank stands apart." + tail)
    if verdict == "two_stacks_differ":
        return ("Stacks: the two stopped ranks that sent one are at different places"
                f" (rank {groups[0]['rank_ranges']}: {place(groups[0])}; rank {groups[1]['rank_ranges']}: {place(groups[1])});"
                " with two there is no telling which is the odd one, so none is named." + tail)
    if verdict == "odd_group":
        main, odd = groups[0], groups[found.get("odd_group", 1)]
        many = len(odd["ranks"]) != 1
        return (f"Stacks: rank{'s' if many else ''} {odd['rank_ranges']} {'are' if many else 'is'} somewhere else than the"
                f" other {len(main['ranks'])} stopped rank{'s' if len(main['ranks']) != 1 else ''}: {place(odd)}, where"
                f" ranks {main['rank_ranges']} are in {place(main)}. An observation, not the cause: the papers disagree"
                " on whether the odd rank is the culprit, a rank stuck in a data-loader worker shows only its main"
                " process's stack, and one snapshot cannot name a slow rank." + tail)
    shown = "; ".join(f"rank{'s' if len(g['ranks']) != 1 else ''} {g['rank_ranges']}: {place(g)}"
                      for g in groups[:3])
    more = len(groups) - 3
    return (f"Stacks: the stopped ranks are at {len(groups)} places ({shown}"
            + (f"; and {more} more" if more > 0 else "") + "); no one group stands clearly apart, so none is named." + tail)


SUMMARY_PARTIAL_LINES = 8


def run_end_line(evidence: Mapping[str, Any]) -> str | None:
    """One line on whether the session that wrote the local file closed it, or None."""
    end = evidence.get("run_end")
    if not isinstance(end, Mapping):
        return None
    if end.get("state") == "closed":
        when = end.get("closed_at")
        stamp = _ev_status.status_time_ms(when * 1000 if isinstance(when, (int, float)) and not isinstance(when, bool) else None)
        at = " at " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp / 1000.0)) if stamp is not None else ""
        if end.get("outcome") == "raised":
            return f"Run end: the session was closed{at} by an exception ({end.get('exception', 'unknown')})."
        return f"Run end: the session closed the file{at}."
    if end.get("state") == "capture_stopped":
        said = _ev_status._stop_said(_ev_status._ended_stop(0, end) or {"reason": end.get("reason")})
        return f"Run end: capture stopped while training went on ({said}); the file holds the steps before the stop."
    return f"Run end: not known to have finished: {end.get('detail', end.get('state'))}."


def _routed_by_router(samples: Iterable[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Each router's samples that routed tokens, in step order, routers in their layer's order.
    A missing sample is not one of them: a router's first sample is its first that routed."""
    by_layer: dict[Any, list[Mapping[str, Any]]] = {}
    for sample in samples:
        if isinstance(sample, Mapping) and not sample.get("missing") and sample.get("routed_tokens", 0) > 0:
            by_layer.setdefault(sample.get("layer"), []).append(sample)
    return [sorted(seq, key=lambda s: s["step"]) for _, seq in sorted(
        by_layer.items(), key=lambda item: (0, item[0], "") if isinstance(item[0], int) else (1, 0, repr(item[0])))]


def _leading_start(seq: list[Mapping[str, Any]]) -> int:
    """How many of a router's first samples are flagged in a row, when its first is at step 0:
    the state it started in. 0 for a router whose first sample is at another step."""
    if not seq or seq[0]["step"] != 0:
        return 0
    leading = 0
    while leading < len(seq) and _ev_moe._flagged_sample(seq[leading]):
        leading += 1
    return leading


def first_incident(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """The MoE sample the `moe_imbalance` incident reports, or None (rules contract, part 3).

    The samples are as they were: each says which experts are overloaded or dead. A router whose
    first sample is at step 0 and is flagged is in the state it started in, and that leading run
    of flagged samples is not reported while it is shorter than MOE_START_GRACE samples. Once it
    reaches that many it is: the sample returned is the first of them, with `since_start` true
    and `reportable_step`, the step of the MOE_START_GRACE-th. When it began and when it became
    reportable are two facts. Any flagged sample after the leading run ends is reported as
    before, and a router whose first sample is at another step is judged as before.

    Among routers the one that could be reported first wins: by `reportable_step` for a router
    collapsed since its start, by its step otherwise, then by layer. The sample is a copy; the
    evidence's samples are not changed.
    """
    found: list[tuple[int, Any, dict[str, Any]]] = []
    for seq in _routed_by_router(evidence.get("samples", ())):
        leading = _leading_start(seq)
        if leading >= _ev_moe.MOE_START_GRACE:
            reportable = int(seq[_ev_moe.MOE_START_GRACE - 1]["step"])
            found.append((reportable, seq[0]["layer"],
                          {**seq[0], "since_start": True, "reportable_step": reportable}))
            continue
        later = next((sample for sample in seq[leading:] if _ev_moe._flagged_sample(sample)), None)
        if later is not None:
            found.append((int(later["step"]), later["layer"], dict(later)))
    if not found:
        return None
    return min(found, key=lambda item: (item[0], item[1]))[2]


def _missing_sample(step: int, layer: int, expert_count: int) -> dict[str, Any]:
    return {
        "step": step,
        "layer": layer,
        "routed_tokens": 0,
        "counts": [0] * expert_count,
        "diversity": None,
        "overloaded": [],
        "dead": [],
        "missing": True,
    }


def expert_load_table(evidence: Mapping[str, Any], step: int, layer: int) -> str:
    """Markdown table of one layer's expert load, sorted by largest positive delta first.

    The step is compared with the last earlier one on which the router routed tokens, or else
    the last earlier one. At the layer's first step there is none: the heading says so, every
    delta is `n/a` and the rows are sorted by load (DET-14; until Nov 19, 2026 the first step
    was compared with itself, every delta +0.00). In compact evidence that left out the step it
    is compared with, the heading says so and the deltas are `n/a` the same way (DET-13).

    Raises `compact.SamplesOmitted` for a step that compact evidence left out."""
    from .compact import require_table

    compared_here = require_table(evidence, step, layer)
    lookup = _TABLE_LOOKUP.get()
    if lookup is None or lookup.evidence is not evidence:
        lookup = _SampleLookup(evidence)
    return _expert_load_text(evidence, lookup.samples, step, layer, lookup.previous(step, layer), compared_here)


class _SampleLookup:
    """The samples of one evidence by `(step, layer)` (the last of a key wins), and each layer's steps
    in order, all of them and those on which the router routed tokens: what `expert_load_table`
    reads. `export_rerun` makes one for the whole recording and puts it in `_TABLE_LOOKUP` while it
    tables every step (lane AD11: each table made it again, so the export was quadratic in the steps)."""

    def __init__(self, evidence: Mapping[str, Any]) -> None:
        self.evidence = evidence
        self.samples = {(int(s["step"]), int(s["layer"])): s for s in evidence.get("samples", ())}
        steps: dict[Any, list[int]] = {}
        for step, layer in self.samples:
            steps.setdefault(layer, []).append(step)
        self.steps = {layer: sorted(found) for layer, found in steps.items()}
        self.routed = {
            layer: [s for s in found if not self.samples[s, layer].get("missing")
                    and self.samples[s, layer].get("routed_tokens", 0) > 0]
            for layer, found in self.steps.items()
        }

    def previous(self, step: int, layer: int) -> int | None:
        """The step `step` is compared with: the last earlier one of the layer on which the router routed
        tokens, else the last earlier one, else None (the layer's first step: nothing to compare it with)."""
        for found in (self.routed.get(layer, ()), self.steps.get(layer, ())):
            index = bisect.bisect_left(found, step)
            if index:
                return found[index - 1]
        return None


_TABLE_LOOKUP: contextvars.ContextVar[_SampleLookup | None] = contextvars.ContextVar("tensorquill_table_lookup", default=None)


def _expert_load_text(
    evidence: Mapping[str, Any],
    samples: Mapping[tuple[int, int], Mapping[str, Any]],
    step: int,
    layer: int,
    previous: int | None,
    compared_here: bool,
) -> str:
    """`expert_load_table`'s text, from the samples by `(step, layer)` and the step it is compared
    with (`previous`, None at the layer's first step), as `_SampleLookup` finds them."""
    expert_count = int(evidence.get("expert_count", 0))
    sample = samples.get((step, layer)) or _missing_sample(step, layer, expert_count)
    if not compared_here:
        previous = None
    baseline = samples.get((previous, layer)) if previous is not None else None

    tokens = int(sample.get("routed_tokens") or 0)
    if sample.get("missing") or tokens <= 0:
        n_experts = len(sample.get("counts", ())) or expert_count
        rows = [
            (0.0, expert, f"| #{expert:03} | n/a | n/a | Missing |")
            for expert in range(1, n_experts + 1)
        ]
    else:
        base_tokens = int(baseline.get("routed_tokens") or 0) if baseline is not None else 0
        base_counts = baseline.get("counts", ()) if baseline is not None else ()
        rows = []
        for expert, count in enumerate(sample["counts"], 1):
            share = count / tokens
            if expert in sample.get("dead", ()):
                status = "Dead"
            elif expert in sample.get("overloaded", ()):
                status = "Overloaded"
            elif expert in sample.get("starved", ()):
                status = "Starved"
            elif count == 0:
                status = "Idle"
            else:
                status = "Active"
            if base_tokens > 0 and expert - 1 < len(base_counts):
                delta = share - (base_counts[expert - 1] / base_tokens)
                sort_key = -delta
                delta_str = f"{delta * 100:+.2f}"
            else:
                sort_key = -share
                delta_str = "n/a"
            rows.append(
                (sort_key, expert, f"| #{expert:03} | {share * 100:.2f}% | {delta_str} | {status} |")
            )
        rows.sort(key=lambda row: row[:2])
    return "\n".join(
        [
            f"**Layer {layer:02} expert load** · step {step} "
            + (f"vs. {previous}" if previous is not None
               else "(the step it is compared with was left out of this compact file)" if not compared_here
               else "(no earlier step to compare with)"),
            "",
            "| Expert | Load | Δ load (pp) | Status |",
            "| --- | --- | --- | --- |",
            *(row[2] for row in rows),
        ]
    )


def _percent(share: float) -> str:
    """36% stays "36%", while 12.5% is not rounded to "12%"."""
    pct = share * 100
    return f"{pct:.0f}%" if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}%"


def _starved_line(evidence: Mapping[str, Any]) -> str | None:
    hit = next((i for i in evidence.get("incidents", ()) if i.get("kind") == "starved_experts"), None)
    if hit is None:
        return None
    listed = hit["experts"][:8]
    text = ", ".join(
        f"Layer {e['layer']:02} expert {e['expert']} ({e['window_share'] * 100:.3f}%)" for e in listed
    )
    more = len(hit["experts"]) - len(listed)
    window = evidence.get("starve_window", _ev_common.STARVE_WINDOW)
    return (
        f"Starved experts (share over {window} steps, from step {hit['step']}): {text}"
        + (f", and {more} more" if more > 0 else "")
    )


def _legend(evidence: Mapping[str, Any]) -> str:
    window = evidence.get("starve_window", _ev_common.STARVE_WINDOW)
    return (
        "Heatmap: blue = active, amber = overloaded, red = dead,"
        f" violet = starved over {window} steps, gray = no tokens this step"
    )


def _how_stopped(rank: Mapping[str, Any]) -> str:
    state, beat = rank.get("state"), rank.get("heartbeat_age_seconds")
    if state == "lost":
        return "its connection dropped and did not return"
    if state == "reconnecting":
        was = "frozen or gone, with no heartbeat" if rank.get("stopped_as") == "unresponsive" else "silent"
        return f"it was {was}, and its connection has dropped since it stopped and has not come back yet"
    if state == "unresponsive":
        return "its heartbeats stopped too, so the whole process is frozen or gone"
    if beat is None:
        return "no heartbeat, so the phase is unknown and evaluation or a checkpoint look the same"
    return f"its heartbeats continue and it says it is in phase `{rank.get('phase', 'train')}`"


def _where(frame: Mapping[str, Any]) -> str:
    name = str(frame.get("file", "?")).replace("\\", "/").rsplit("/", 1)[-1]
    return f"`{frame.get('function', '?')}` ({name}:{frame.get('line', '?')})"


def _describe_stuck(incident: Mapping[str, Any]) -> str:
    """One sentence on where the stopped ranks' main threads were, ranks at the same place together."""
    places = incident.get("stuck_at") or ()
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for place in places:
        groups.setdefault((place.get("function"), place.get("file"), place.get("line")), []).append(place)
    parts = []
    for members in list(groups.values())[:2]:
        first = members[0]
        ranks = ", ".join(str(m.get("rank")) for m in members[:8])
        text = f"rank{'s' if len(members) != 1 else ''} {ranks}: main thread in {_where(first)}"
        if first.get("caller"):
            text += f", called from {_where(first['caller'])}"
        if first.get("in_tensorquill"):
            text += f", reached through TensorQuill's {_where(first['in_tensorquill'])}"
        held = min((m["unchanged_seconds"] for m in members if isinstance(m.get("unchanged_seconds"), (int, float))),
                   default=None)
        if held is not None:
            text += f", unchanged for {held:.0f} s"
        parts.append(text)
    if not parts:
        return ""
    more = len(groups) - len(parts)
    return " Last stack: " + "; ".join(parts) + (f"; and {more} other place{'s' if more != 1 else ''}" if more > 0 else "") + "."


def _describe_stream(incident: Mapping[str, Any]) -> str:
    assessment = str(incident.get("assessment", "suspected_hang")).replace("_", " ")
    corroboration = incident.get("corroborated_by")
    tail = f" [{incident.get('severity', 'warning')}, {assessment}"
    if corroboration:
        tail += f", corroborated by {corroboration}"
    tail += "]"
    if corroboration == "collective_hang":
        tail = " PyTorch's Flight Recorder shows a stuck collective." + tail
    tail = _describe_stuck(incident) + _ev_liveness._capture_stopped_text(incident) + tail
    started_again = [r.get("rank") for r in incident.get("ranks", ()) if r.get("attempt_without_steps")]
    if started_again:
        tail = (f" Rank{'s' if len(started_again) != 1 else ''} {', '.join(str(r) for r in started_again[:8])}"
                f" {'were' if len(started_again) != 1 else 'was'} started again (a new attempt) and"
                " stored no step of it yet; the step shown is the earlier attempt's." + tail)
    if incident["kind"] == "job_stalled":
        ranks = incident["ranks"]
        quiet = max((r.get("seconds_since_progress") or 0 for r in ranks), default=0)
        reasons = sorted({_how_stopped(r) for r in ranks})
        count = f"none of {len(ranks)} rank{'s' if len(ranks) != 1 else ''}"
        if ranks and all(r.get("last_step") is None for r in ranks):
            worked = [r["work"] for r in ranks if isinstance(r.get("work"), int) and r["work"] > 0]
            return (
                f"Job stalled before its first batch was stored: {count} has sent a step in {quiet:.0f} s"
                + (f", and the heartbeats' work counter stands at {max(worked)}" if worked else "")
                + f" ({'; '.join(reasons)})."
                " A hang, a long startup (compilation, a data load), or a killed job can look the same from here." + tail
            )
        return (
            f"Job stalled after step {incident['step']}: {count}"
            f" has sent a new step for at least {quiet:.0f} s ({'; '.join(reasons)})."
            + (_lost_text(incident) if incident.get("assessment") == "lost_connection" else
               " A hang, a long evaluation or checkpoint pause, or a killed job can look the same from here.") + tail
        )
    parts = []
    for r in incident["ranks"][:4]:
        if r.get("last_step") is None:
            parts.append(f"rank {r['rank']} has had no step stored yet ({_how_stopped(r)})")
            continue
        parts.append(f"rank {r['rank']} sent no new step since step {r['last_step']} ({_how_stopped(r)})")
    if incident["missing_ranks"]:
        shown = incident["missing_ranks"][:8]
        omitted = incident.get("missing_ranks_omitted")
        more = (len(incident["missing_ranks"]) - len(shown) + omitted
                if isinstance(omitted, int) and not isinstance(omitted, bool) and omitted > 0 else 0)
        parts.append("ranks " + ", ".join(str(r) for r in shown) + (f" and {more} more" if more else "")
                     + " never connected (if only some ranks call tensorquill.init, ignore this)")
    return (
        f"Ranks out of step with the job: {'; '.join(parts)} while others reached step {incident['newest_step']}."
        + (_lost_text(incident) if incident.get("assessment") == "lost_connection" else
           " A hung rank, a killed process or a stuck telemetry sender look the same to the server.") + tail
    )


def _lost_text(incident: Mapping[str, Any]) -> str:
    """What a stall labelled `lost_connection` is, in place of the sentence that says a hang and a
    killed job look the same: the connection of a rank went and did not come back."""
    lost = [r for r in incident.get("lost_ranks") or () if r is not None]
    who = (f"rank{'s' if len(lost) != 1 else ''} {', '.join(str(r) for r in lost[:8])}"
           + (f" and {len(lost) - 8} more" if len(lost) > 8 else "")) if lost else "the stopped ranks"
    waiting = len(lost) < len([r for r in incident.get("ranks", ()) if _ev_liveness.rank_is_stopped(r)])
    return (
        f" The connection of {who} dropped and did not come back: read as a lost connection, not a hang."
        " The process was most likely killed or crashed (an out-of-memory kill looks like this), or the network to the"
        " server failed; look at the job's own logs and exit status first."
        + (" The ranks still connected are most likely waiting for it." if waiting else "")
    )


def _describe_attention(incident: Mapping[str, Any]) -> str:
    """An attention incident, with how few probes it rests on."""
    kind, top = incident["kind"], incident["modules"][0]
    more = f", and {incident['affected'] - 1} more modules" if incident["affected"] > 1 else ""
    if kind == "attention_collapse":
        what = (f"Attention entropy collapse at step {incident['step']} in {top['module']}: mean entropy share"
                f" {top['value']:.2f}, {top['ratio']:.2f}× its earlier probes ({top['baseline']:.2f}){_ev_common._with_score(top)}")
    elif kind == "attention_uniform":
        what = (f"Attention gone uniform at step {incident['step']} in {top['module']}: mean entropy share"
                f" {top['baseline']:.2f} → {top['value']:.2f} (1.0 is uniform over every key)")
    else:
        what = (f"Attention logit growth at step {incident['step']} in {top['module']}: largest logit"
                f" {top['value']:.3g}, {top['ratio']:.2g}× its earlier probes ({top['baseline']:.3g}){_ev_common._with_score(top)}")
    probes = incident["affected_probes"]
    return (
        f"{what}{more}; held on the probe at step {incident['confirmed_step']} too ({probes} probe"
        f"{'s' if probes != 1 else ''} affected, each layer judged against {top['baseline_probes']} earlier"
        " probe" + ("s" if top["baseline_probes"] != 1 else "") + " of the fixed probe batch)"
    )


_TENSOR_WORDS = {
    "missing_tensors": ("trainable tensor", "trainable tensors", "not in the checkpoint"),
    "shape_differs": ("tensor", "tensors", "with another shape in the checkpoint"),
}
TENSORS_NAMED = 5


_PLACED_FROM = {"save": "the save of this run it repeats"}


def _num(value: Any) -> str:
    """A number in words as `:g` gives it, and "unknown" for anything else (a null a report carries)."""
    return f"{value:g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "unknown"


def _finding_words(finding: Mapping[str, Any]) -> str | None:
    """A finding's words where they carry its numbers: the tensors (`_tensor_words`), a scheduler's position against
    the step it resumes at or the optimizer's step counter of the same checkpoint, and an optimizer never loaded."""
    kind = finding.get("finding")
    if kind == "position" and "optimizer_step" in finding:
        return (f"last_epoch {_num(finding.get('last_epoch'))} against the optimizer's step counter"
                f" {_num(finding.get('optimizer_step'))} of the same checkpoint")
    if kind == "position" and "saved_last_epoch" in finding:
        return (f"last_epoch {_num(finding.get('last_epoch'))} where the save it repeats had"
                f" {_num(finding.get('saved_last_epoch'))}: the scheduler is of another time than the weights")
    if kind == "position" and "resumes_at" in finding:
        return f"last_epoch {_num(finding.get('last_epoch'))} far from step {_num(finding.get('resumes_at'))}, where it resumes"
    if kind == "not_loaded" and "steps_after" in finding:
        return (f"step counters at {', '.join(map(_num, finding.get('steps_after') or ()))} after the step where the"
                f" checkpoint's are {', '.join(map(_num, finding.get('checkpoint_steps') or ()))}: one optimizer's state was"
                " not loaded")
    if kind == "not_loaded":
        return (f"step counter at {_num(finding.get('step_after'))} after the step where the checkpoint's is"
                f" {_num(finding.get('checkpoint_step'))}: its state was not loaded")
    if kind == "adapter_not_active":
        active = finding.get("active")
        return (f"checkpoint is adapter {finding.get('adapter')}'s, not the active adapter's"
                + (f" ({', '.join(map(str, active))})" if isinstance(active, list) and active else ""))
    if kind == "adapter_config_differs":
        keys = finding.get("keys")
        return ("adapter configuration differs from the adapter's in "
                + (", ".join(map(str, keys)) if isinstance(keys, list) and keys else "unknown keys"))
    return _tensor_words(finding)


def _tensor_words(finding: Mapping[str, Any]) -> str | None:
    """ "2 trainable tensors not in the checkpoint: a, b"; past five names, "and 55 more"."""
    said = _TENSOR_WORDS.get(finding.get("finding"))  # type: ignore[arg-type]
    count = finding.get("count")
    if said is None or not isinstance(count, int) or isinstance(count, bool):
        return None
    names = [str(name) for name in finding.get("tensors") or ()][:TENSORS_NAMED]
    more = count - len(names)
    listed = ", ".join(names) + (f" and {more} more" if more > 0 and names else "")
    return f"{count} {said[0] if count == 1 else said[1]} {said[2]}" + (f": {listed}" if listed else "")


def _describe(incident: Mapping[str, Any]) -> str | None:
    kind = incident["kind"]
    if kind == "replica_activation_mismatch":
        from . import activation_compare as _ac

        return _ac.describe(incident)
    if kind == "update_spike":
        where = ""
        if incident.get("parameters"):
            top = incident["parameters"][0]
            where = f", most in {top['name']} ({top['previous']:.3g} to {top['update_rms']:.3g})"
        count = incident.get("spike_count", 1)
        return (
            f"Update-size jump at step {incident['step']}: the largest RMS update moved {incident['change']:.3g}"
            f" from the step before ({incident['previous']:.3g} to {incident['update_rms']:.3g}), against"
            + (" a flat history (no change to speak of)" if incident.get("flat_history") else f" a usual {incident['baseline']:.3g}")
            + f" and a limit of {incident['threshold']:.3g}, while the gradient norm went from"
            f" {incident['grad_norm_before']:.3g} to {incident['grad_norm']:.3g}{where}; {count} step{'s' if count != 1 else ''} flagged"
        )
    if kind == "grad_spike":
        if incident.get("trigger") == "parameter":
            top = incident["parameters"][0]
            others = len(incident["parameters"]) - 1
            ratio = incident.get("ratio")
            total = (
                f"the total norm, {incident['grad_norm']:.3g}, was {ratio:.1f}× its median{_ev_common._with_score(incident)}"
                if isinstance(ratio, (int, float)) else f"the total norm was {incident['grad_norm']:.3g}"
            )
            return (
                f"Gradient spike in one parameter from step {incident['step']}: {top['name']} at"
                f" {top['ratio']:.0f}× its own median{_ev_common._with_score(top)}, and still at {_ev_common.SPIKE_FACTOR:g}× or more"
                f" {incident['sustained']} recorded steps in a row"
                + (f" ({others} more parameter{'s' if others > 1 else ''} from the same step)" if others > 0 else "")
                + f"; {total}, so the total alone did not show it"
            )
        where = ""
        if incident["parameters"]:
            top = incident["parameters"][0]
            where = (
                f", first in {top['name']} ({top['ratio']:.0f}× its median"
                + (f", {words}" if (words := _ev_common.score_words(top)) else "")
                + (f", rising since step {top['rising_since']}" if top["rising_since"] != incident["step"] else "")
                + ")"
            )
        more = incident["spike_count"] - 1
        return (
            f"Gradient spike at step {incident['step']}: norm {incident['grad_norm']:.3g},"
            f" {incident['ratio']:.0f}× the median of recent steps{_ev_common._with_score(incident)}{where}"
            + (f"; {more} more spike{'s' if more > 1 else ''}" if more > 0 else "")
        )
    if kind == "stalled_weights":
        names = ", ".join(incident["parameters"][:3])
        extra = incident["stalled"] - min(3, incident["stalled"])
        optimizer = incident.get("optimizer") or {"state": "unknown", "reason": "not recorded by this capture"}
        dtypes = incident.get("weight_dtypes") or {}
        low = sorted(name for name in dtypes if name in ("bfloat16", "float16"))
        if low and len(low) == len(dtypes):
            precision = f"the weights are {' and '.join(low)}, so check for updates too small for that precision"
        elif len(dtypes) == 1:
            precision = f"so check for updates too small for the weight dtype ({next(iter(dtypes))})"
        else:
            precision = "so check for updates too small for the weight dtype"
        if optimizer["state"] != "known":
            held = f"; whether an optimizer holds them is unknown ({optimizer['reason']})"
        elif optimizer["not_held_count"] == incident["stalled"]:
            held = "; no optimizer that stepped holds any of them, the likely cause"
        elif optimizer["not_held_count"]:
            held = f"; no optimizer holds {optimizer['not_held_count']} of them, the likely cause for those"
        else:
            held = (
                f"; an optimizer holds all of them, {precision} or a zero learning rate"
            )
        onsets = incident.get("onsets") or []
        since = ""
        if onsets:
            trained = onsets[0].get("trained_before", 0)
            since = (
                "; none of them was seen changing at an earlier weight check" if trained == 0
                else f"; {trained} of them changed, or could not be compared, at an earlier weight check"
            )
        later = ""
        if len(onsets) > 1:
            parts = []
            for onset in onsets[1:4]:
                shown = ", ".join(onset["parameters"][:2])
                rest = onset["stalled"] - min(2, onset["stalled"])
                was = (
                    "changed or not compared at an earlier check" if onset["trained_before"] == onset["stalled"]
                    else "never seen changing" if onset["trained_before"] == 0
                    else f"{onset['trained_before']} changed or not compared at an earlier check"
                )
                parts.append(f"step {onset['step']}: {shown}{f', and {rest} more' if rest > 0 else ''} ({was})")
            more_onsets = len(onsets) - 4 + int(incident.get("onsets_omitted") or 0)
            later = (
                ". Stalled later, each parameter on its own history: " + "; ".join(parts)
                + (f"; and {more_onsets} more onset{'s' if more_onsets > 1 else ''}" if more_onsets > 0 else "")
            )
        return (
            f"Weights possibly not updating from step {incident['step']}: {incident['stalled']} of"
            f" {incident['with_gradients']} parameters with gradients had a float64 norm that did not change for"
            f" {incident['consecutive']} weight checks in a row ({names}{f', and {extra} more' if extra > 0 else ''})"
            f"{since}{held}; {incident['stalled_steps']} step{'s' if incident['stalled_steps'] != 1 else ''} affected"
            f"{later}. Equal norms do not prove the weights are equal"
            + (f"; {incident['below_precision_count']} more held as 16-bit floats are shown apart, not in this incident"
               if isinstance(incident.get("below_precision_count"), int) else "")
            + (f"; raised with their dtype not known ({', '.join(map(str, incident['dtype_not_read'][:3]))}): their onset"
               " row could not be read and no later row of the stall could say it" if incident.get("dtype_not_read") else "")
            + (f"; classed at a later check, their onset row not read ({_classed_words(incident['classed_at'])})"
               if isinstance(incident.get("classed_at"), Mapping) and incident["classed_at"] else "")
        )
    if kind == "activation_spike":
        top = incident["modules"][0]
        more = ""
        if incident["affected"] > 1:
            largest = max(incident["modules"], key=lambda m: m["ratio"])
            more = f", and {incident['affected'] - 1} more modules"
            if largest["module"] != top["module"]:
                more += (f" (the largest, {largest['stat']} {largest['ratio']:.0f}×"
                         + (f", {words}" if (words := _ev_common.score_words(largest)) else "") + f", is in {largest['module']})")
        return (
            f"Activation spike at step {incident['step']} {'first ' if more else ''}in {top['module']}: {top['stat']}"
            f" {top['ratio']:.0f}× its recent median{_ev_common._with_score(top)}{more}"
            f"; {incident['affected_steps']} step{'s' if incident['affected_steps'] != 1 else ''} affected"
        )
    if kind == "activation_drift":
        top = incident["modules"][0]
        direction = "grew" if top["ratio"] > 1 else "shrank"
        return (
            f"Activation drift from step {incident['step']} in {top['module']}: {top['stat']}"
            f" {direction} to {top['ratio']:.2g}× its level over the {_ev_common.ACT_WINDOW} records before its last {_ev_common.ACT_RECENT}"
            f"{_ev_common._with_score(top)}"
            + (f", and {incident['affected'] - 1} more modules" if incident["affected"] > 1 else "")
        )
    if kind == "dead_activations":
        top = incident["modules"][0]
        return (
            f"Outputs going dead from step {incident['step']} in {top['module']}: zero fraction"
            f" {top['baseline']:.0%} → {top['recent']:.0%}"
            + (f", and {incident['affected'] - 1} more modules" if incident["affected"] > 1 else "")
        )
    if kind in _ev_common.ATTN_KINDS:
        return _describe_attention(incident)
    if kind == "routing_entropy_collapse":
        more = incident.get("routers_total", 1) - 1
        return (
            f"Routing entropy collapse at step {incident['step']} in {incident['router']}: its tokens' mean entropy"
            f" share {incident['share']:.2f} (1.0 is uniform over its {incident['n_experts']} experts),"
            f" {incident['ratio']:.2f}× its earlier records ({incident['baseline']:.2f}){_ev_common._with_score(incident)},"
            f" for {incident['consecutive']} records in a row to step {incident['confirmed_step']}"
            + (f", and {more} more router{'s' if more > 1 else ''}" if more > 0 else "")
            + f"; judged against {incident['baseline_records']} earlier records of this attempt"
        )
    if kind == "repeated_steps":
        return (
            f"Repeated step numbers from step {incident['step']}: {incident['repeated']} steps"
            " recorded more than once; pass start_step= to tensorquill.init when resuming"
        )
    if kind in ("job_stalled", "rank_silent"):
        return _describe_stream(incident)
    if kind == "traincheck_violation":
        shown = incident["violations"][:3]
        names = "; ".join(
            f"{v['display_name']}" + (f" (steps {v['first_step']}-{v['last_step']})" if v.get("first_step") is not None else "")
            for v in shown
        )
        more = incident["distinct_invariants_violated"] - len(shown)
        return (
            f"TrainCheck reports {incident['distinct_invariants_violated']} violated invariant"
            f"{'s' if incident['distinct_invariants_violated'] != 1 else ''}, the first at its step {incident['step']}: "
            f"{names}{f'; and {more} more' if more > 0 else ''}. TrainCheck counts its own iterations, which match"
            " TensorQuill's steps only without gradient accumulation"
        )
    if kind in ("collective_hang", "collective_desync"):
        group = incident["group"]
        where = f"{incident['collective']} #{incident['collective_seq_id']} in group {group['desc'] or group['id']}"
        partial = " (dumps from only some ranks: ranks " + ", ".join(map(str, incident["dumped_ranks"])) + ")" if incident["incomplete_dumps"] else ""
        if kind == "collective_desync":
            return (
                f"Ranks issued different collectives at {where}: {incident['mismatch'] or 'see the analyzer output'}."
                f" The first of {incident['problems']} problem{'s' if incident['problems'] != 1 else ''} in the"
                f" Flight Recorder dumps, after step {incident['step']}{partial}"
            )
        unknown = sorted(set(incident.get("expected_ranks", ())) - set(incident["dumped_ranks"]))
        if unknown and not incident["missing_ranks"]:
            ranks = ", ".join(map(str, unknown))
            return (
                f"Collective hang at {where} after step {incident['step']} (state {incident['state']}). "
                f"Without a usable dump from rank{'s' if len(unknown) != 1 else ''} {ranks}, "
                "whether every rank entered the collective is unknown."
            )
        if incident["missing_ranks"]:
            return (
                f"Collective hang at {where}: at dump time rank{'s' if len(incident['missing_ranks']) != 1 else ''}"
                f" {', '.join(map(str, incident['missing_ranks']))} had not entered it (state {incident['state']} on the"
                f" others), after step {incident['step']}. Look at what those ranks were doing instead: a stuck"
                f" data loader or CPU-side branch, an exception, or a dead process{partial}"
            )
        return (
            f"Collective hang at {where}: at dump time every rank had entered it but it had not completed (state {incident['state']}),"
            f" after step {incident['step']}. That points at the network, NCCL or a GPU, not at one rank{partial}"
        )
    if kind == "resume_lr_change":
        change = incident["changes"][0]
        shown = ", ".join(f"{v:.3g}" for v in change["resumed_lr"])
        wanted = ", ".join(f"{v:.3g}" for v in change["expected_lr"])
        how = "at the same step" if change["basis"] == "same_step" else "continuing its recent slope"
        if change.get("inside"):
            placed = change.get("position") if isinstance(change.get("position"), Mapping) else {}
            how = f"at step {placed.get('step')}, where the load resumes"
        where = (f"the checkpoint loaded at step {change['step']}" if change.get("inside") else
                 f"the resume at step {incident['step']}")
        return (
            f"Learning rate after {where} is {shown}; {'the run' if change.get('inside') else 'the earlier attempt'}"
            f" had {wanted} {how}"
            + (", and the resumed value equals the run's first learning rate (as when warmup starts over)"
               if change["equals_first_lr"] else "")
            + ". Expected if the restart changed the schedule on purpose; the records cannot show the intent"
            + (f"; {incident['resumes']} resumes differ" if incident["resumes"] > 1 else "")
        )
    if kind == "resume_data_mismatch":
        change = incident["changes"][0]
        inside = bool(change.get("inside"))
        if change["finding"] == "differs":
            what = ("draws a different batch than the run drew at the step the load resumes at" if inside else
                    "draws a different batch than the earlier attempt drew at that step") + ", one the run drew nowhere else"
        else:
            verb = "repeats the batch drawn" if change["finding"] == "repeated" else "skips ahead to the batch drawn"
            what = f"{verb} at step {change['matched_step']} ({change['batches_apart']} steps apart)"
        placed = change.get("position") if isinstance(change.get("position"), Mapping) else {}
        where = (f"the checkpoint loaded at step {change['step']}, resuming at step {placed.get('step')}" if inside
                 else f"the resume at step {incident['step']}")
        return (
            f"Data after {where}: the resumed run {what}."
            " The data position was not restored, unless the restart started its epoch over on purpose"
            + (f"; {incident['resumes']} resumes differ" if incident["resumes"] > 1 else "")
        )
    if kind == "resume_incomplete":
        change = incident["changes"][0]
        words = {"missing": "not in the checkpoint", "not_identified": "state could not be identified",
                 "empty": "started empty", "empty_in_checkpoint": "empty in the checkpoint",
                 "step_reset": "step counter back at 1", "position": "last_epoch far from the step",
                 "initial_scale": "back at its initial value"}
        moved = next((f for f in change["findings"] if str(f.get("finding")).startswith("changed_since_")), None)
        found = "; ".join(f"{f['component']}{' ' + str(f['key']) if f.get('key') else ''}"
                          f" {_finding_words(f) or words.get(f['finding'], f['finding'])}"
                          for f in change["findings"] if f is not moved)
        if moved is not None:
            loaded = moved.get("finding") == "changed_since_loaded"
            then = (f"the one loaded at step {moved.get('first_loaded_at')}" if loaded else
                    f"the one saved after step {moved.get('saved_after_step')}")
            counted = (f"its optimizer's step counter is {_num(moved.get('step_now'))} where it was"
                       f" {_num(moved.get('step_then'))} at that {'load' if loaded else 'save'}"
                       if "step_now" in moved else "its optimizer's state is the training's own since")
            return (
                f"Checkpoint loaded at step {change['step']} is {then}, changed since: {counted}."
                " torch's Optimizer.load_state_dict keeps the given tensors"
                + ("" if loaded else ", and a state taken with state_dict() and no copy is the training's own")
                + ", so training moved the kept checkpoint on; load a fresh copy (copy.deepcopy or torch.load) each time"
                + (f"; also {found}" if found else "")
                + (f"; {incident['resumes']} resumes affected" if incident["resumes"] > 1 else "")
            )
        source = {"load": " (from the loaded checkpoint's manifest and the first step)",
                  "save": f" (assuming it loaded the save after step {change.get('saved_after_step')})"}.get(change["source"], "")
        what = f"Resume at step {change['step']}"
        if change.get("inside"):
            placed = change.get("position") if isinstance(change.get("position"), Mapping) else {}
            what = f"Checkpoint loaded at step {change['step']}"
            given = _PLACED_FROM.get(placed.get("from"), "the checkpoint's " + str(placed.get("from")))
            source = (f" (from its manifest and the step after it; it resumes at step {placed.get('step')}, from {given})"
                      if placed else " (from its manifest and the step after it)")
        elif change.get("fresh"):
            what = f"Checkpoint loaded at step {change['step']}"
            source = (" (an attempt that starts the numbering again)" if change.get("fresh") == "restart" else
                      " (the first step of these records)")
        return (
            f"{what} did not bring everything back{source}: {found}."
            " Expected only if left out or reset on purpose"
            + (f"; {incident['resumes']} resumes affected" if incident["resumes"] > 1 else "")
        )
    if kind == "data_stalled":
        why = ("drew no new batch" if incident["reason"] == "no_batch" else "drew the same batch again")
        return (
            f"No data progress from step {incident['step']}: steps advanced to {incident['through_step']} but each {why}"
        )
    if kind == "epoch_order_repeated":
        sampler = (
            f"; the sampler's epoch stayed at {incident['sampler_epoch']} (is set_epoch called each epoch?)"
            if incident.get("sampler_epoch") is not None and incident["sampler_epoch"] == incident.get("previous_sampler_epoch")
            else ""
        )
        return (
            f"Epoch {incident['epoch']} (from step {incident['step']}) draws its first {incident['batches_compared']}"
            f" batches in the same order as epoch {incident['previous_epoch']}{sampler}"
        )
    if kind == "resume_config_mismatch":
        return _describe_resume_config(incident)
    if kind == "frozen_weights_changed":
        return _ev_frozen.describe(incident)
    if kind == "loss_mask_empty":
        mbs = incident.get("microbatches") or ()
        mb_nums = [str(m["mb"]) for m in mbs if isinstance(m, Mapping) and "mb" in m]
        mb_text = f"microbatch {', '.join(mb_nums[:4])}" if mb_nums else f"{incident.get('zero_loss_batches', 1)} microbatch(es)"
        conv = f" ({incident['label_convention']})" if incident.get("label_convention") else ""
        if incident.get("dataset_revision"):
            rev = f", dataset {incident['dataset_revision']}"
        elif isinstance(incident.get("dataset_revisions"), list) and incident["dataset_revisions"]:
            rev = f", datasets {', '.join(str(r) for r in incident['dataset_revisions'][:4])}"
        else:
            rev = ""
        step_loss = incident.get("step_loss_tokens")
        if incident.get("entire_update_empty"):
            scope_text = "entire update had zero supervised targets (complete coverage)"
        elif incident.get("all_microbatches_empty"):
            scope_text = "all counted microbatches on this rank had zero supervised targets"
        else:
            scope_text = (
                f"step still had {step_loss} supervised tokens from other microbatches"
                if isinstance(step_loss, int) and step_loss > 0
                else "coverage of remaining microbatches or ranks is incomplete"
            )
        steps_aff = incident.get("steps_affected", 1)
        more = f"; {steps_aff} steps affected through step {incident['through_step']}" if steps_aff > 1 else ""
        return (
            f"Empty loss mask at step {incident['step']} on {mb_text}{conv}{rev}: "
            f"real input tokens had 0 effective supervised targets ({scope_text}){more}"
        )
    if kind == "reply_terminator_masked":
        where = (f" (microbatch {incident['first_microbatch']})"
                 if isinstance(incident.get("first_microbatch"), int) else "")
        steps_aff = incident.get("steps_affected", 1)
        more = (f"; {steps_aff} steps affected through step {incident['through_step']}, "
                f"{incident.get('total_masked')} of {incident.get('total_eligible')} replies"
                if isinstance(steps_aff, int) and steps_aff > 1 else "")
        return (
            f"Reply terminator masked at step {incident['step']}{where}: {incident.get('masked')} of "
            f"{incident.get('eligible')} trained replies ended on a declared terminator that was not a loss target, "
            f"so the model is not trained to stop{more}"
        )
    if kind == "duplicate_batches":
        return (
            f"Ranks {', '.join(map(str, incident['ranks']))} drew the same batch at step {incident['step']}"
            f" ({incident['duplicated_steps']} steps duplicated among ranks {_ev_common._rank_ranges(incident['ranks_compared'])})."
            " Each rank should read its own share: a sampler without the rank, or an IterableDataset not split by rank or worker"
        )
    if kind == "loss_scale_trouble":
        if incident["reason"] == "skips":
            why = f"{incident['consecutive_skips']} consecutive scaler-confirmed skips among observations judged by this rule"
        elif incident["grad_scale"] <= 0:
            why = f"loss scale must be positive, recorded {incident['grad_scale']:g}"
        else:
            why = f"loss scale fell to {incident['grad_scale']:g}"
        partial = incident.get("partial_steps")
        return (
            f"Loss scaling in trouble at step {incident['step']}: {why}; "
            f"{incident['skipped_steps']} of {incident['recorded_steps']} steps skipped in all"
            + (f", and {_ev_steps.PARTIAL_STEP_WORDS.format(n=partial)}" if partial else "")
        )
    if kind == "non_finite":
        parts = [*incident.get("layers", ()), *incident.get("gradients", ())]
        return f"NaN or Inf at step {incident['step']} in {', '.join(parts[:5])}"
    if kind == "replica_drift":
        bad = sum(1 for v in incident["parameters"].values() if v.get("non_finite"))
        text = (
            f"Replicas diverged at step {incident['step']} in"
            f" {len(incident['parameters'])} parameters (tolerance {incident['tolerance']:g})"
        )
        text += f", {bad} with NaN or Inf weights on some replica" if bad else ""
        if incident.get("source") == "replica":
            group = incident.get("group") or ()
            text += (f", from the observations of ranks {_ev_common._rank_ranges(group, 8)} in launch"
                     f" {str(incident.get('launch'))[:8]}")
            text += _attribution_words(incident.get("attribution") or ())
            for other in incident.get("also") or ():
                text += f"; a gathered spread ({other.get('source')}) shows drift on that step too"
            text += _settings_words(incident)
        return text
    return _ev_system.describe_system(incident)


def _settings_words(incident: Mapping[str, Any]) -> str:
    """What a replica incident's `numerical_settings` and `bitwise_expected` say: which settings differed between
    the ranks compared, or that they were the same, or not recorded; and whether bitwise-equal replicas were
    expected. Nothing for an incident without them."""
    settings = incident.get("numerical_settings")
    if not isinstance(settings, Mapping):
        return ""
    if settings.get("not_recorded"):
        missing = [rank for rank in settings["not_recorded"] if isinstance(rank, int)]
        said = (f"; the numerical settings of rank{'s' if len(missing) != 1 else ''} {_ev_common._rank_ranges(missing, 8)} were"
                " not recorded (an older capture), so whether they differed is not known")
    elif settings.get("same") is False:
        names = list(settings.get("differ") or ())
        more = int(settings.get("differ_omitted") or 0)
        said = (f"; the ranks' numerical settings differed: {', '.join(names[:5])}"
                + (f" and {len(names) - 5 + more} more" if len(names) - 5 + more > 0 else ""))
    else:
        said = "; the ranks' numerical settings were the same"
    expected = incident.get("bitwise_expected")
    if expected is True:
        said += (" (deterministic algorithms on and not warn-only, cudnn.benchmark off, and no setting different between"
                 " the ranks: these settings promise bitwise-equal results across ranks)")
    elif expected is False:
        said += "; these settings do not promise bitwise-equal results across ranks"
    return said


_NO_RANK_NAMED = {
    "two_ranks": "two ranks that differ cannot say which is wrong",
    "no_majority": "no strict majority",
    "no_outlier": "no rank is further than the tolerance from the median",
}


def _attribution_words(attributed: Iterable[Mapping[str, Any]]) -> str:
    """What the incident's `attribution` says, by fingerprints: for each parameter the ranks that
    stand apart from a strict majority, or why none can be named. A named rank stands apart; it is
    not thereby the one at fault (contract 4a)."""
    parts = []
    for entry in attributed:
        if entry.get("verdict") == "attributed":
            ranks = list(entry.get("outliers") or ())
            parts.append(f"{entry.get('parameter')}: rank{'s' if len(ranks) != 1 else ''} {_ev_common._rank_ranges(ranks, 8)}"
                         " apart from the majority")
        else:
            parts.append(f"{entry.get('parameter')}: no rank named ("
                         f"{_NO_RANK_NAMED.get(str(entry.get('why')), entry.get('why'))})")
    return f"; by fingerprints, {'; '.join(parts[:5])}" if parts else ""


def below_precision_line(evidence: Mapping[str, Any]) -> str | None:
    """One line on the stalls of weights held as 16-bit floats, which are shown and are not incidents:
    how many, from which step, the first names and the reason, and the ranks in the all-ranks view; None when the
    evidence's `stalled_weights` entry shows none."""
    check = (evidence.get("kind_checks") or {}).get("stalled_weights")
    below = check.get("below_precision") if isinstance(check, Mapping) else None
    if not isinstance(below, Mapping):
        return None
    names = [str(name) for name in below.get("parameters") or ()]
    count = below.get("count") if isinstance(below.get("count"), int) else len(names)
    ranks = [rank for rank in below.get("ranks") or () if isinstance(rank, int)]
    where = f" on rank{'s' if len(ranks) != 1 else ''} {_ev_common._rank_ranges(ranks, 8)}" if ranks else ""
    shown = ", ".join(names[:5]) + (f" and {count - min(len(names), 5)} more" if count > min(len(names), 5) else "")
    trained = below.get("trained_before")
    return (f"Stalled weights held as 16-bit floats{where}, shown and not an incident: {count}"
            f" parameter{'s' if count != 1 else ''}{' on a rank at most' if ranks else ''} unchanged on {_ev_common.STALL_STEPS}"
            f" weight checks in a row from step {below.get('step')} ({shown}): {below.get('reason') or _ev_weights.BELOW_PRECISION_REASON}"
            + (f"; {trained} of them had changed before" if isinstance(trained, int) and trained else "")
            + f"; {optimizer_words(below.get('optimizer'))}"
            + (f"; classed at a later check, their onset row not read ({_classed_words(below['classed_at'])})"
               if isinstance(below.get("classed_at"), Mapping) and below["classed_at"] else "")
            + ". below_precision=\"incident\" (--below-precision incident) makes them incidents.")


def _classed_words(classed: Mapping[str, Any]) -> str:
    return ", ".join(f"{name} at step {step}" for name, step in list(classed.items())[:3])


def optimizer_words(optimizer: Any) -> str:
    """What a `below_precision` entry's `optimizer` says, for every reader's text: that an optimizer that stepped holds
    them, or that whether one does is not known and why (with the ranks it is not known on, in a run's entry)."""
    if not isinstance(optimizer, Mapping) or optimizer.get("state") != "known":
        why = optimizer.get("reason") if isinstance(optimizer, Mapping) else None
        ranks = [rank for rank in (optimizer.get("ranks") or ()) if isinstance(rank, int)] if isinstance(
            optimizer, Mapping) else []
        on = f" on rank{'s' if len(ranks) != 1 else ''} {_ev_common._rank_ranges(ranks, 8)}" if ranks else ""
        return f"whether an optimizer that stepped holds them is not known{on}" + (f" ({why})" if why else "")
    return "an optimizer that stepped holds them"


def compute_at_risk_line(evidence: Mapping[str, Any]) -> str | None:
    """The summary's line for one rank's `compute_at_risk`: its hours since the first incident, or why there are none.
    Evidence with incidents and no such key read from a store's report (`detection.source` `server`), which carries
    none, says it is not available there, never a number; other evidence without the key (written before it) gets no
    line. Never says "wasted". None with no incident, and none for a store's report whose only incidents are
    observations other than a stall, which put no compute at risk (`no_compute_at_risk_kinds`)."""
    if "compute_at_risk" not in evidence:
        passed_over = _ev_kinds.no_compute_at_risk_kinds()
        if not any(not isinstance(i, Mapping) or i.get("kind") not in passed_over for i in evidence.get("incidents") or ()):
            return None
        if (evidence.get("detection") or {}).get("source") == "server":
            return f"Compute at risk: {_ev_common.FROM_A_STORES_REPORT}."
        return None
    found = evidence["compute_at_risk"]
    if not isinstance(found, Mapping):
        return None
    head = f"Compute at risk since the first incident ({found.get('incident')} at step {found.get('since_step')})"
    hours = found.get("hours")
    if isinstance(hours, (int, float)) and not isinstance(hours, bool):
        return f"{head}: {hours:.2f} hours of this rank's device, to its last record at step {found.get('until_step')}."
    return f"{head}: not known, as {found.get('reason') or 'its time could not be read'}."


def run_compute_at_risk_line(evidence: Mapping[str, Any]) -> str | None:
    """The cross-rank summary's line for a run's `compute_at_risk` (`run_compute_at_risk`); for a view with incidents
    and no such key (the all-ranks view reads the ranks' reports, which carry none), that it is not available. The
    ranks' incidents count only when one is of a kind compute at risk does not pass over (`no_compute_at_risk_kinds`);
    a run-level incident counts whatever its class, as before Dec 13, 2026, since a hang is where device hours go."""
    found = evidence.get("compute_at_risk")
    if "compute_at_risk" not in evidence:
        listed = [group.get("incident") if isinstance(group, Mapping) else group for group in evidence.get("incident_groups") or ()]
        passed_over = _ev_kinds.no_compute_at_risk_kinds()
        has = bool(evidence.get("run_incidents")) or any(
            not isinstance(i, Mapping) or i.get("kind") not in passed_over for i in listed)
        return f"Compute at risk: {_ev_common.FROM_A_STORES_REPORT}." if has else None
    if not isinstance(found, Mapping):
        return None
    without = [n for n in found.get("ranks_without_incident") or () if isinstance(n, int)]
    rest = (f"; rank{'s' if len(without) != 1 else ''} {_ev_common._rank_ranges(without, 8)} had no incident and"
            f" {'is' if len(without) == 1 else 'are'} not counted") if without else ""
    unknown = [n for n in found.get("ranks_unknown") or () if isinstance(n, int)]
    if unknown:
        rest += (f"; rank{'s' if len(unknown) != 1 else ''} {_ev_common._rank_ranges(unknown, 8)}"
                 f" {'is' if len(unknown) == 1 else 'are'} unknown and not counted")
    head = f"Compute at risk since the run's first incident (step {found.get('since_step')}, rank {found.get('since_rank')})"
    total = found.get("rank_hours")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return f"{head}: {total:.2f} {_ev_common.AT_RISK_UNIT}, each rank from its own first incident{rest}."
    return f"{head}: not known, as {found.get('reason') or 'a rank has no number'}{rest}."


def partial_reason_lines(evidence: Mapping[str, Any], entries: Iterable[Mapping[str, Any]] = ()) -> list[str]:
    """The line that says `data_stalled` was judged in part when its entry carries `reasons_not_judged` and no
    `data_hash` entry of `not_checked` (the run's, or a rank's in `entries`) says so already: a plain loop that noted
    batches with no indices, which is not degraded for it (join, Dec 12, 2026)."""
    check = (evidence.get("kind_checks") or {}).get("data_stalled")
    reasons = check.get("reasons_not_judged") if isinstance(check, Mapping) else None
    if not isinstance(reasons, list) or not reasons:
        return []
    said = [*(evidence.get("not_checked") or ()), *entries]
    if any(isinstance(item, Mapping) and item.get("check") == "data_hash" for item in said):
        return []
    return [f"data_stalled checked in part: {', '.join(map(str, reasons))} not looked for, since no record that drew a"
            " batch carries a batch hash (pass the batch's indices to session.data, or watch the loader with"
            " session.watch_loader, to have it looked for)"]


def incident_summary(evidence: Mapping[str, Any]) -> str:
    """Human- and agent-readable summary matching the bake-off's text document format.

    Evidence from the all-ranks view (`"view": "all_ranks"`) gets the cross-rank summary. The line of
    `compute_at_risk_line` follows the lines of the first incident (`first_of_incidents`)."""
    if evidence.get("view") == _ev_common.ALL_RANKS_VIEW:
        return _all_ranks_summary(evidence)
    lines: list[str] = []
    incidents = evidence.get("incidents", ())
    first = _ev_common.first_of_incidents(incidents)
    at_risk = compute_at_risk_line(evidence)
    moe_incident = next((i for i in incidents if i.get("kind") == "moe_imbalance"), None)
    if moe_incident is not None:
        sample = next((s for s in evidence.get("samples", ()) if isinstance(s, Mapping)
                       and s.get("step") == moe_incident.get("step") and s.get("layer") == moe_incident.get("layer")), None)
        moe: Mapping[str, Any] | None = {**sample, **moe_incident} if sample is not None else moe_incident
    else:
        moe = first_incident(evidence)
    if moe is not None:
        lines += _moe_lines(evidence, moe)
        source = _ev_moe.moe_source_words(evidence).get(str(moe.get("router")))
        if source is not None:
            lines.append(f"  The counts of router {moe.get('router')} are {source}.")
        if moe_incident is not None:
            lines += _scalar_lines(moe_incident)
        lines += _proven_lines("moe_imbalance", "  ")
        if at_risk is not None and first is not None and first is moe_incident:
            lines.append(at_risk)
            at_risk = None
    starved = _starved_line(evidence)
    if starved is not None:
        lines.append(starved)
        lines += _proven_lines("starved_experts", "  ")
        if at_risk is not None and first is not None and first.get("kind") == "starved_experts":
            lines.append(at_risk)
            at_risk = None
    for incident in incidents:
        if incident.get("kind") not in ("moe_imbalance", "starved_experts"):
            lines.append(incident_line(incident))
            lines += _scalar_lines(incident)
            lines += _proven_lines(incident.get("kind"), "  ")
            if at_risk is not None and incident is first:
                lines.append(at_risk)
                at_risk = None
    if at_risk is not None:
        lines.append(at_risk)
    below = below_precision_line(evidence)
    if below:
        lines.append(below)
    classes = _class_line(incidents)
    if classes:
        lines.append(classes)
    pauses = (evidence.get("watchdog") or {}).get("pauses") or {}
    recommended = (evidence.get("watchdog") or {}).get("recommended_silent_seconds")
    if pauses and recommended:
        seen = ", ".join(f"{phase} up to {stats['max_seconds']:.0f} s ({stats['count']}x)" for phase, stats in sorted(pauses.items()))
        lines.append(
            f"Pauses the job reported: {seen}. A silence threshold of {recommended:.0f} s (twice the longest)"
            " would have tolerated them: set the server's --silent-seconds to it or more. This is a measurement of"
            " what happened so far, not a guarantee"
        )
    checked = _ev_checks.checked_line(evidence)
    notes = [checked] if checked else []
    notes += [
        f"Not checked ({item['check']}): {item['reason']}"
        for item in evidence.get("not_checked", ())
        if item["check"] != "resume_lr"
    ]
    notes += partial_reason_lines(evidence)
    if isinstance(evidence.get("slices"), Mapping) and evidence["slices"].get("words"):
        notes.append(f"Slices: {evidence['slices']['words']}.")
    notes += _source_lines(evidence)
    applied = _ev_thresholds.thresholds_line(evidence)
    if applied:
        notes.append(applied)
    ended = run_end_line(evidence)
    if ended:
        notes.append(ended)
    writers = evidence.get("writers")
    if isinstance(writers, Mapping) and writers.get("detail"):
        notes.append(f"Writers: {writers['detail']}.")
    left_out = _ev_records.lines_left_out_line(evidence)
    if left_out:
        notes.append(left_out)
    if not lines:
        return "\n".join(["No incidents detected.", *notes])
    if evidence.get("layer_count"):
        lines.append(_legend(evidence))
    return "\n".join([*lines, *notes])


def _proven_lines(kind: Any, indent: str) -> list[str]:
    """The line under an incident that says how its kind's rule has been proven (`kind_support`): a planted failure
    caught on a GPU run, on CPU only, or not yet tried; none for a kind the table does not hold. Read from the kind,
    as a report's `proven` is left out by the readers of the evidence (`read_server_report`)."""
    words = proven_words(kind)
    return [indent + words] if words else []


def incident_line(incident: Mapping[str, Any]) -> str:
    """The line a summary gives one incident: `_describe`'s sentence, or "Incident at step N: kind" for a kind it has
    no sentence for, as in every summary; for `moe_imbalance` and `starved_experts`, which one rank's summary tells
    with the routers' samples over several lines, the one line the all-ranks summary gives them. Made from the
    incident alone. Each incident of a judge's report carries it as `sentence` (`judge.report_from_evidence`)."""
    kind = incident.get("kind")
    if kind == "moe_imbalance":
        overloaded = ", ".join(str(e) for e in incident.get("overloaded", ())[:6]) or "none"
        dead = ", ".join(str(e) for e in incident.get("dead", ())[:6]) or "none"
        when = (f"collapsed since step {incident.get('step')}, reportable at step {incident['reportable_step']}"
                if incident.get("since_start") and incident.get("reportable_step") is not None
                else f"at step {incident.get('step')}")
        text = (f"MoE imbalance {when}, layer {incident.get('layer', 0):02}:"
                f" overloaded experts {overloaded}; dead experts {dead}")
    elif kind == "starved_experts":
        experts = incident.get("experts", ())
        text = (f"Starved experts from step {incident.get('step')}: {len(experts)} in all, first "
                + ", ".join(f"layer {e['layer']:02} expert {e['expert']}" for e in experts[:3]))
    else:
        try:
            text = _describe(incident)
        except Exception:
            text = None
        text = text or f"Incident at step {incident.get('step')}: {kind}"
    return text


def _group_line(group: Mapping[str, Any]) -> str:
    """One incident group as a sentence, from the first rank's incident."""
    text = incident_line(group["incident"])
    if group["numbers_differ"] and len(group["ranks"]) > 1:
        text += f" (rank {group['incident_rank']}'s numbers)"
    return text


_STORE_WORDS = {
    "current": "every rank's report from tensorquill-server is current",
    "whence": "from tensorquill-server's current reports",
    "unknown": "reports are not current",
    "judge_one": "  To judge one of them here, from its stored parts (slower, in proportion to the run's length):"
                 " python -m tensorquill <run folder> --rank <n>",
}
_RECORDS_FOLDER_WORDS = {
    "current": "every rank is judged here from its records",
    "whence": "here from their records",
    "unknown": "records are not read here",
    "judge_one": None,
}


def _all_ranks_summary(evidence: Mapping[str, Any]) -> str:
    """The cross-rank picture for an agent: what is common to every judged rank, what only some
    ranks show (named), the ranks with nothing, and what is unknown because a rank's report is
    not current. "No incidents" is said only of ranks that are judged."""
    total = evidence.get("rank_count", 0)
    judged = evidence.get("judged_ranks", [])
    unknown = evidence.get("unknown_ranks", [])
    groups = evidence.get("incident_groups", [])
    clean = evidence.get("clean_ranks", [])
    stopped = evidence.get("capture_stopped") if isinstance(evidence.get("capture_stopped"), Mapping) else {}
    others = [n for n in unknown if str(n) not in stopped]
    counted = sorted({*judged, *(evidence.get("judged_to_stop_ranks") or ())})
    not_counted = [n for n in unknown if n not in counted]
    words = _RECORDS_FOLDER_WORDS if "records_folder" in evidence else _STORE_WORDS
    current = words["current"]
    span = evidence.get("last_step")
    through = (
        "" if not span else f" through step {span['max']}" if span["min"] == span["max"]
        else f" through steps {span['min']}-{span['max']}"
    )
    lines: list[str] = []
    if total == 0:
        lines.append("No rank has stored anything for this run yet, so nothing is known about incidents.")
    elif not unknown and not stopped:
        if not groups:
            none = "No incidents in the ranks' step records" if evidence.get("run_incidents") else "No incidents detected"
            lines.append(f"{none} on any of the {total} rank{'s' if total != 1 else ''}: {current}{through}.")
        else:
            with_incidents = evidence.get("ranks_with_incidents", [])
            lines.append(
                f"{len(groups)} distinct incident{'s' if len(groups) != 1 else ''} on {len(with_incidents)} of {total}"
                f" rank{'s' if total != 1 else ''}; {current}{through}."
            )
    else:
        many = len(unknown)
        if not stopped:
            tail = (f"{many} {'is' if many == 1 else 'are'} unknown, and nothing is said about incidents on"
                    f" {'it' if many == 1 else 'them'}")
        else:
            tail = f"{many} {'is' if many == 1 else 'are'} unknown: {_ev_status.capture_stopped_words(stopped)}"
            if (judged_said := _ev_status.judged_to_stop_words(evidence.get("judged_to_stop"))) is not None:
                tail += f"; {judged_said}"
            if not_counted:
                tail += (f"; nothing is said about incidents on rank{'s' if len(not_counted) != 1 else ''}"
                         f" {_ev_common._rank_ranges(not_counted, 8)}")
        if judged or not counted:
            lines.append(f"{len(judged)} of {total} ranks are judged {words['whence']}{through}; {tail}.")
        else:
            lines.append(f"No rank's report is current: {_ev_status.capture_stopped_words(stopped)}; "
                         f"{_ev_status.judged_to_stop_words(evidence.get('judged_to_stop')) or 'nothing is judged'}"
                         + (f"; nothing is said about incidents on rank{'s' if len(not_counted) != 1 else ''}"
                            f" {_ev_common._rank_ranges(not_counted, 8)}" if not_counted else "") + ".")
        if judged and not groups:
            lines.append(f"No incidents on the {len(judged)} judged rank{'s' if len(judged) != 1 else ''}"
                         f" (ranks {_ev_common._rank_ranges(judged, 8)}).")
    common = [g for g in groups if g["on_all_judged_ranks"]]
    partial = [g for g in groups if not g["on_all_judged_ranks"]]
    if common:
        only = len(counted) == 1
        lines.append(
            f"On the only judged rank ({_ev_common._rank_ranges(counted)}):" if only and not stopped
            else f"On rank {_ev_common._rank_ranges(counted)}, judged up to its stop:" if only
            else f"Common to all {len(counted)} judged ranks ({_ev_common._rank_ranges(counted, 8)}):" if not stopped
            else f"Common to all {len(counted)} ranks judged, up to the stop on rank{'s' if len(stopped) != 1 else ''}"
                 f" {_ev_common._rank_ranges([int(n) for n in stopped], 8)} ({_ev_common._rank_ranges(counted, 8)}):"
        )
        for group in common:
            lines += [f"  - {_group_line(group)}", *_proven_lines(group["kind"], "    ")]
    if partial:
        lines.append("Only on some ranks:")
        for group in partial[:SUMMARY_PARTIAL_LINES]:
            ranks = group["ranks"]
            who = (f"rank {ranks[0]} only" if len(ranks) == 1
                   else f"ranks {_ev_common._rank_ranges(ranks, 8)} ({len(ranks)} of {len(counted)})")
            lines.append(f"  - {who}: {_group_line(group)}")
            lines += _proven_lines(group["kind"], "    ")
        rest = partial[SUMMARY_PARTIAL_LINES:]
        if rest:
            kinds: dict[str, int] = {}
            for group in rest:
                kinds[group["kind"]] = kinds.get(group["kind"], 0) + 1
            named = ", ".join(f"{kind} x{count}" for kind, count in sorted(kinds.items()))
            lines.append(f"  - and {len(rest)} more distinct incidents on other ranks ({named}); see incident_groups in"
                         " the evidence file")
    if groups and clean:
        lines.append(f"No incidents on rank{'s' if len(clean) != 1 else ''} {_ev_common._rank_ranges(clean, 8)}"
                     f" ({len(clean)} of {len(judged)} judged).")
    if not_counted:
        by_state = evidence.get("ranks_by_state", {})
        entries = {entry["rank"]: entry for entry in evidence.get("ranks", ())}
        lines.append(f"Unknown (their {words['unknown']}, so these ranks are not counted as having no incidents):")
        for state, ranks in by_state.items():
            if state in ("current", _ev_status.CAPTURE_STOPPED_LOOK) or not any(r in not_counted for r in ranks):
                continue
            first = entries.get(ranks[0], {})
            reason = (first.get("detection") or {}).get("reason", "")
            line = (f"  - rank{'s' if len(ranks) != 1 else ''} {_ev_common._rank_ranges(ranks, 8)} ({state}): {reason}")
            held = [(r, entries[r].get("last_report")) for r in ranks if entries.get(r, {}).get("last_report")]
            if held:
                rank, report = held[0]
                kinds = ", ".join(sorted({i.get("kind", "?") for i in report["incidents"]})) or "no incidents"
                line += (f". Rank {rank}'s last report, through step {report['last_step']}, held {kinds}"
                         + (f" (and the same for {len(held) - 1} others)" if len(held) > 1 else ""))
            lines.append(line)
        if words["judge_one"]:
            lines.append(words["judge_one"])
    differing = evidence.get("thresholds_by_rank") or ()
    if len(differing) > 1:
        usual = differing[0]["thresholds"]
        lines.append("The judged ranks were not all judged by the same thresholds (a judge restarted with others"
                     " judges a rank again only when the rank sends again):")
        for found in differing:
            changed = ", ".join(f"{name} {value!r}" for name, value in found["thresholds"].items()
                                if found is differing[0] or not _ev_thresholds._same_threshold(value, usual.get(name)))
            lines.append(f"  - rank{'s' if len(found['ranks']) != 1 else ''} {_ev_common._rank_ranges(found['ranks'], 8)}: {changed}")
    for incident in evidence.get("run_incidents", ()):
        lines.append(incident_line(incident))
        lines += _proven_lines(incident.get("kind"), "  ")
    at_risk = run_compute_at_risk_line(evidence)
    if at_risk is not None:
        lines.append(at_risk)
    stacks = stopped_stacks_line(evidence.get("stopped_stacks"))
    if stacks:
        lines.append(stacks)
    classes = _class_line([*groups, *evidence.get("run_incidents", ())])
    if classes:
        lines.append(classes)
    watchdog = evidence.get("watchdog") or {}
    pauses, recommended = watchdog.get("pauses") or {}, watchdog.get("recommended_silent_seconds")
    if pauses and recommended:
        seen = ", ".join(f"{phase} up to {stats['max_seconds']:.0f} s ({stats['count']}x)" for phase, stats in sorted(pauses.items()))
        lines.append(
            f"Pauses the job reported: {seen}. A silence threshold of {recommended:.0f} s (twice the longest)"
            " would have tolerated them: set the server's --silent-seconds to it or more."
        )
    below = below_precision_line(evidence)
    if below:
        lines.append(below)
    replica = _ev_replica.replica_line(evidence)
    if replica:
        lines.append(replica)
    activation = _ev_all_ranks._activation_line(evidence)
    if activation:
        lines.append(activation)
    lines += _ev_whole.whole_lines(evidence)
    checked = _ev_all_ranks.all_ranks_checked_line(evidence)
    if checked:
        lines.append(checked)
    lines += [
        f"Not checked ({item['check']}): {item['reason']}"
        for item in evidence.get("not_checked", ())
        if item["check"] != "resume_lr"
    ]
    lines += [f"Not checked {_ev_all_ranks._on_ranks(ranks)} ({item.get('check')}): {item.get('reason')}"
              for item, ranks in rank_not_checked(evidence) if item.get("check") != "resume_lr"]
    lines += partial_reason_lines(evidence, [item for item, _ in rank_not_checked(evidence)])
    lines += _source_lines(evidence)
    applied = _ev_thresholds.thresholds_line(evidence)
    if applied:
        lines.append(applied)
    return "\n".join(lines)


def rank_not_checked(evidence: Mapping[str, Any]) -> list[tuple[dict[str, Any], list[int]]]:
    """The judged ranks' own `not_checked` entries in an all-ranks view, each once with the ranks
    that list it, in the order they are first listed: from each rank's entry of `ranks` (a store's
    reports) and from `not_checked_by_rank` (`combine_rank_evidence`). Empty when no rank lists any."""
    held: dict[str, tuple[dict[str, Any], list[int]]] = {}
    sources = [*(evidence.get("ranks") or ()), *(evidence.get("not_checked_by_rank") or ())]
    for entry in sources:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("rank"), int):
            continue
        for item in entry.get("not_checked") or ():
            if isinstance(item, Mapping):
                found = held.setdefault(json.dumps(item, sort_keys=True, default=str), (dict(item), []))
                if entry["rank"] not in found[1]:
                    found[1].append(entry["rank"])
    return [(item, sorted(ranks)) for item, ranks in held.values()]


def _class_line(incidents: Iterable[Mapping[str, Any]]) -> str | None:
    """The listed kinds by class (`INCIDENT_CLASSES`), or None when nothing is listed."""
    by_class: dict[str, list[str]] = {}
    for incident in incidents:
        kind = str(incident.get("kind"))
        named = by_class.setdefault(_ev_kinds.incident_class(kind) or "unclassified", [])
        if kind not in named:
            named.append(kind)
    if not by_class:
        return None
    order = [*_ev_kinds.INCIDENT_CLASS_NAMES, "unclassified"]
    parts = [f"{name} {', '.join(by_class[name])}" for name in order if name in by_class]
    note = " (observations claim no failure and do not make the run unhealthy)" if "observation" in by_class else ""
    return f"By class: {'; '.join(parts)}{note}"


def _source_lines(evidence: Mapping[str, Any]) -> list[str]:
    """Whether the server is still watching, and whose detectors the incidents come from:
    "no incidents" means something only next to a report that is current."""
    lines = []
    status = evidence.get("watchdog") or {}
    if status.get("summary") == "server_stopped":
        lines.append("The server has stopped: nothing is watching this run for stalls, and no new steps are stored.")
    elif status.get("not_written_for_seconds") is not None and isinstance(status.get("status_clock"), Mapping):
        words = _ev_status._status_old_words(status["not_written_for_seconds"], status["status_clock"])
        lines.append(f"{words[0].upper()}{words[1:]}. Nothing is watching this run for stalls.")
    elif status.get("not_written_for_seconds") is not None:
        lines.append(
            f"The server's status was last written {status['not_written_for_seconds']:.0f} s ago: the server is not"
            " running, or was restarted and no rank of this run has reconnected. Nothing is watching this run for stalls."
        )
    if (said := _ev_status._clock_reason(status.get("status_clock") if isinstance(status.get("status_clock"), dict) else None)):
        lines.append(f"{said['detail'][0].upper()}{said['detail'][1:]}.")
    detection = evidence.get("detection")
    if detection:
        reason = detection["reason"]
        if detection["source"] == "server":
            lines.append(
                f"Incidents are from tensorquill-server's report for rank {detection.get('rank')}: {reason}"
                f" ({detection.get('report_steps')} steps judged)."
            )
        else:
            lines.append(f"Incidents were worked out here from the stored parts, because {reason}.")
    return lines


def _scalar_lines(incident: Mapping[str, Any]) -> list[str]:
    context = incident.get("scalars")
    if not context:
        return []

    def fmt(value: Any) -> str:
        if value is None:
            return "not finite"
        return f"{value:.4g}" if isinstance(value, (int, float)) else str(value)

    parts = [
        f"{name} {fmt(entry['value'])}"
        + (f" (median before {fmt(entry['median_before'])})" if entry.get("median_before") is not None else "")
        for name, entry in sorted(context.items())
    ]
    return [f"  Logged at step {incident['step']}: " + ", ".join(parts)]


def _moe_when(incident: Mapping[str, Any], first: str = "First sampled bad step") -> str:
    """When an MoE incident began, and for a router collapsed since its first step when it became
    reportable too (rules contract, part 3): never that it was found at step 0."""
    if incident.get("since_start") and incident.get("reportable_step") is not None:
        return f"Collapsed since step {incident['step']}, reportable at step {incident['reportable_step']}"
    return f"{first} {incident['step']}"


def _moe_lines(evidence: Mapping[str, Any], incident: Mapping[str, Any]) -> list[str]:
    counts, tokens = incident.get("counts"), incident.get("routed_tokens") or 1
    overloaded = ", ".join(
        f"Expert {expert} ({_percent(counts[expert - 1] / tokens)})" if counts else f"Expert {expert}"
        for expert in incident["overloaded"]
    )
    dead = ", ".join(f"{expert:02}" for expert in incident["dead"])
    diversity = float(incident.get("diversity") or 0.0)
    return [
        f"{_moe_when(incident)}  ·  Layer {incident['layer']:02}"
        f"  ·  Diversity {diversity:.2f}",
        f"Overloaded: {overloaded or 'none'}  ·  Dead experts: {dead or 'none'}",
    ]
