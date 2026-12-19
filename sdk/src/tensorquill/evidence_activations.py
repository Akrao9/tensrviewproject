"""The activation and attention rules: modules whose output the capture could not read
(`layers_not_read`), activation spikes, drift and dead outputs (`detect_activation_anomalies`), and attention
collapse, uniform attention and logit growth (`detect_attention_anomalies`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`, `evidence_moe`.
It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
import json
import math
from collections import deque
from typing import Any, Iterable, Mapping

from . import evidence_system as _ev_system
from . import evidence_common as _ev_common
from . import evidence_moe as _ev_moe


LAYERS_NOT_READ_KINDS = ("activation_spike", "activation_drift", "dead_activations")


def layers_not_read_not_checked(records: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The `layers` entry of `not_checked`: the modules the capture said it could not read, under
    `layers_not_read` (module to why), with `coverage` "partial" when some record carried layer
    statistics and "none" when none did, and then the activation kinds under `kinds`."""
    return layers_not_read_entry(_ev_moe._Said("layers_not_read").feed(records))


NEVER_READ = "no record carried its output: it was not called on any step recorded"


def layers_not_read_entry(said: "_Said") -> dict[str, Any] | None:
    """`layers_not_read_not_checked`'s entry from its state. A module named in `layers=` (`layers_named`) that
    no record carried and the capture gave no reason for is named with NEVER_READ, at the step that said it
    was named (validation finding, Dec 12, 2026). A module the capture chose itself (`"blocks"`, `"all"`) is
    not listed there, as a model may hold a module it never calls (an unused head) for a normal reason."""
    first = dict(said.first)
    read = said.read
    for name, step in said.named.items():
        if name not in said.seen and name not in first:
            first[name] = (step, NEVER_READ)
    if not first:
        return None
    names = sorted(first)
    return {
        "check": "layers",
        "coverage": "partial" if read else "none",
        **({} if read else {"kinds": list(LAYERS_NOT_READ_KINDS)}),
        "modules": names,
        "reason": "layer not read: " + "; ".join(f"{name}: {first[name][1]}" for name in names),
        "step": min(step for step, _ in first.values()),
    }


def name_modules_not_judged(checks: dict[str, dict[str, Any]], not_checked: Iterable[Mapping[str, Any]]) -> None:
    """Name the modules the capture could not read on each activation kind's entry of `checks`,
    as `modules_not_judged`, when a `layers` entry of `not_checked` lists them with coverage
    "partial" and the kind is not itself `unavailable`, as `stalled_weights` names parameters; and the modules
    whose attention the probe did not read at one probe or more on each attention kind's entry, from an
    `attention_not_read` entry with coverage "partial", the same way (what was read of them is still judged)."""
    items = [item for item in not_checked if isinstance(item, Mapping) and item.get("coverage") == "partial"]
    for check_name, kinds in (("layers", LAYERS_NOT_READ_KINDS), ("attention_not_read", _ev_common.ATTN_KINDS)):
        names = sorted({str(name) for item in items if item.get("check") == check_name
                        for name in item.get("modules") or ()})
        for kind in kinds:
            check = checks.get(kind)
            if names and isinstance(check, dict) and check.get("value") != "unavailable":
                check["modules_not_judged"] = names


def _first_in_forward_pass_leads(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The hits ordered largest ratio first, except that the first one in the capture's order leads.

    A change in one block's output travels down the residual stream, so every later block shows it
    too and the largest ratio sits in the last of them (a fault seeded in block 16 of 32 listed
    block 31 first). The first hit, in the order the capture lists the modules, which is the
    model's, is where it showed first. The rest stay by ratio, so the largest is second and a
    list cut to 20 keeps both. Ties keep the model's order.
    """
    if not hits:
        return hits
    first = hits[0]
    return [first] + [h for h in sorted(hits, key=lambda h: -h["ratio"]) if h is not first]


def detect_activation_anomalies(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Activation spikes, drift and dead outputs, each judged against the module's history.

    - `activation_spike`: `abs_max` or `std` at least ACT_SPIKE_FACTOR times its median
      over the previous ACT_WINDOW records. The first module in the model leads the list
      (where it showed first), then the rest by ratio.
    - `activation_drift` (DETECTOR_RULES_CONTRACT.md, part 2): the median of the last
      ACT_RECENT records of `std`, or of the outlier ratio `abs_max / std`, in that order,
      moved ACT_DRIFT_FACTOR times above or below its median over the ACT_WINDOW records
      before those ACT_RECENT. A module is judged from its ACT_DRIFT_NEEDS-th record, so that
      the baseline holds none of its first ACT_WINDOW records: a model trained from scratch
      grows its activations for as long as it trains, and against its first records that
      ratio has no ceiling. A slow drift is not seen, and after a shift the new level becomes
      the baseline within ACT_WINDOW records.
    - `dead_activations`: the recent median `zero_frac` rose ACT_DEAD_RISE above its
      median over the module's first ACT_WINDOW records, as when units stop firing.

    Each ratio of a spike or a drift has its `score` beside it, over the same values as its
    baseline (`robust_score`).

    Returns at most one incident per kind: the first step it happened, the modules
    affected at that step, and how many steps were affected in all.
    """
    state = _ActivationAnomalies()
    state.feed(records)
    return state.result()


class _ActivationAnomalies:
    """`detect_activation_anomalies`'s state, fed records in step order (`feed`, any number of times,
    each batch at or after the steps fed before) and read by `result`, as `_GradSpikes` is.

    Only what the rules read is kept (lane AD11: every module's whole history was): each module's
    last ACT_WINDOW + ACT_RECENT rows (the spike reads the last ACT_WINDOW, the drift the last
    ACT_RECENT and the ACT_WINDOW before them), how many rows it has had, and its dead-output
    baseline, the median `zero_frac` of its first ACT_WINDOW rows, taken when it has
    ACT_WINDOW + ACT_RECENT rows, when those are all still kept."""

    def __init__(self) -> None:
        self.history: dict[str, deque[tuple[float, float, float]]] = {}
        self.rows: dict[str, int] = {}
        self.baselines: dict[str, float] = {}
        self.found: dict[str, dict[str, Any]] = {}
        self.counts: dict[str, int] = {}

    def _report(self, kind: str, step: int, hits: list[dict[str, Any]]) -> None:
        if not hits:
            return
        self.counts[kind] = self.counts.get(kind, 0) + 1
        if kind not in self.found:
            self.found[kind] = {"kind": kind, "step": step, "modules": hits[:20], "affected": len(hits)}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        history, rows, baselines = self.history, self.rows, self.baselines
        outlier = lambda kept: _ev_system._median([a / s for s, a, _ in kept if s > 0] or [0.0])
        for record in sorted(records, key=lambda r: r["step"]):
            step = int(record["step"])
            spikes, drifts, dead = [], [], []
            for name, stats in _ev_common.layer_entries(record):
                std, amax, zfrac = (_ev_system._number(stats.get(k)) for k in ("std", "abs_max", "zero_frac"))
                if std is None or amax is None or zfrac is None:
                    continue
                kept = history.get(name)
                if kept is None:
                    kept = history[name] = deque(maxlen=_ev_common.ACT_WINDOW + _ev_common.ACT_RECENT)
                if rows.get(name, 0) >= _ev_common.ACT_MIN_HISTORY:
                    recent = list(kept)[-_ev_common.ACT_WINDOW:]
                    for key, value, earlier in (
                        ("abs_max", amax, [p[1] for p in recent]),
                        ("std", std, [p[0] for p in recent]),
                    ):
                        base = _ev_system._median(earlier)
                        if base > 0 and value >= _ev_common.ACT_SPIKE_FACTOR * base:
                            spikes.append({"module": name, "stat": key, "value": value,
                                           "baseline": base, "ratio": value / base, **_ev_common.robust_score(value, earlier)})
                            break
                kept.append((std, amax, zfrac))
                count = rows[name] = rows.get(name, 0) + 1
                past = list(kept) if count >= _ev_common.ACT_WINDOW + _ev_common.ACT_RECENT or count >= _ev_common.ACT_DRIFT_NEEDS else None
                if count >= _ev_common.ACT_DRIFT_NEEDS:
                    last, trail = past[-_ev_common.ACT_RECENT:], past[-(_ev_common.ACT_WINDOW + _ev_common.ACT_RECENT):-_ev_common.ACT_RECENT]
                    for key, base, now, earlier in (
                        ("std", _ev_system._median([p[0] for p in trail]), _ev_system._median([p[0] for p in last]), [p[0] for p in trail]),
                        ("abs_max/std", outlier(trail), outlier(last), [a / s for s, a, _ in trail if s > 0]),
                    ):
                        if base > 0 and now > 0 and max(now / base, base / now) >= _ev_common.ACT_DRIFT_FACTOR:
                            drifts.append({"module": name, "stat": key, "baseline": base,
                                           "recent": now, "ratio": now / base, **_ev_common.robust_score(now, earlier)})
                            break
                if count >= _ev_common.ACT_WINDOW + _ev_common.ACT_RECENT:
                    last = past[-_ev_common.ACT_RECENT:]
                    if name not in baselines:
                        baselines[name] = _ev_system._median([p[2] for p in past[:_ev_common.ACT_WINDOW]])
                    base_zero = baselines[name]
                    now_zero = _ev_system._median([p[2] for p in last])
                    if now_zero - base_zero >= _ev_common.ACT_DEAD_RISE:
                        dead.append({"module": name, "baseline": base_zero, "recent": now_zero})
            self._report("activation_spike", step, _first_in_forward_pass_leads(spikes))
            self._report("activation_drift", step, drifts)
            self._report("dead_activations", step, dead)

    def result(self) -> list[dict[str, Any]]:
        """The incidents `detect_activation_anomalies` returns for the records fed so far, new copies."""
        return [{**copy.deepcopy(incident), "affected_steps": self.counts[kind]} for kind, incident in self.found.items()]


def _attention_values(stats: Any) -> tuple[float | None, float | None, int]:
    """One attention module's probe statistics as the rules read them: the mean of its heads'
    finite `entropy_share` (math.fsum over the heads, in order), the largest finite `max_logit`,
    and how many heads had a finite share. NaN shares (rows all masked or invalid) and the
    `-inf` logit of a head with no visible score are left out; with none left, None."""
    if not isinstance(stats, dict):
        return None, None, 0
    shares = [v for v in (_ev_system._number(x) for x in stats.get("entropy_share") or ()) if v is not None] \
        if isinstance(stats.get("entropy_share"), list) else []
    logits = [v for v in (_ev_system._number(x) for x in stats.get("max_logit") or ()) if v is not None] \
        if isinstance(stats.get("max_logit"), list) else []
    share = math.fsum(shares) / len(shares) if shares else None
    return share, (max(logits) if logits else None), len(shares)


class _AttentionSeries:
    """One attention module's share or logit: its baseline and, per kind, the run of probes
    in a row that met the kind's rule (the global index of its last probe and its first one)."""

    __slots__ = ("baseline", "runs")

    def __init__(self) -> None:
        self.baseline: deque[float] = deque()
        self.runs: dict[str, tuple[int, int, dict[str, Any]]] = {}


def _attention_hit(kind: str, value: float, base: float) -> bool:
    if kind == "attention_collapse":
        return base > 0 and value <= _ev_common.ATTN_COLLAPSE_RATIO * base
    if kind == "attention_uniform":
        return value >= _ev_common.ATTN_UNIFORM and value - base >= _ev_common.ATTN_UNIFORM_RISE
    return base > 0 and value >= _ev_common.ATTN_LOGIT_FACTOR * base


def detect_attention_anomalies(
    records: list[dict[str, Any]], *, not_checked: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Attention entropy collapse, uniform attention and logit growth, from the probe's records.

    Each attention module (a block's attention call, named as the probe names it) is judged
    against its own earlier probes: the median of its last ATTN_WINDOW probes that met no rule,
    once it has ATTN_MIN_HISTORY of them. A rule must hold on ATTN_SUSTAIN probes in a row,
    counted over every probe that recorded attention (a probe without the module breaks the
    run), and the incident is dated at the first of them.

    - `attention_collapse`: the layer's mean entropy share at most ATTN_COLLAPSE_RATIO times its
      baseline (attention concentrating on few keys, as in Zhai et al. 2023).
    - `attention_uniform`: the mean entropy share at least ATTN_UNIFORM and at least
      ATTN_UNIFORM_RISE above its baseline: attention that had structure spreads evenly over
      every key, as after a seeded outlier upstream. A layer that was near uniform from the
      start is never reported.
    - `attention_logit_growth`: the largest pre-softmax logit at least ATTN_LOGIT_FACTOR times
      its baseline.

    One incident per kind: the step of the first probe, the probe that confirmed it, the
    modules whose run started there (in the probe's order, at most ATTN_MODULES), how many,
    and how many probes were part of a confirmed run in all. `not_checked` gets a `probe`
    entry when any probe failed (`{"error": ...}` in place of its results), or, when none did,
    when the capture said the probe was given and not run (`{"not_run": why}`, once: a model FSDP1
    shards, or whose ranks' probe options differ). An `attention_not_read` entry names each module a probe
    record lists under `attention_not_read` (an attention reader could not switch it, or met a call it could not
    compute as the model's own kernel) or under `attention_restore_failed` (from that probe on: it may still hold
    what the reader switched it to), with the first step and reason, and under `readers` each reader a probe record
    lists under `attention_reader_failed` (its `modules` raised), so a model read in part is not read as healthy. While
    some probe read the attention of any module its `coverage` is `partial` and the kinds stay checked, each naming
    the modules listed under `modules_not_judged`, as the `layers` entry does: what the probes read of a listed module
    is still judged, and an incident on it stands. With none read the coverage is `none`; with none read, or with a
    reader listed under `readers`, the entry names the kinds, which read `unavailable` (a reader that could not list
    its modules leaves unknown which modules went unread). A probe record's `attention_note_failed` (a reader's
    `note` raised) makes no entry: nothing went unread. Too few probes for a module to be judged and confirmed is not
    an entry: the kinds are then `checked` without
    enough history yet (`kind_checks`, `RECORDS_NEEDED`), and the run is not degraded for it.
    """
    return _AttentionAnomalies().feed(sorted(records, key=lambda r: r["step"])).result(not_checked)


class _AttentionAnomalies:
    """`detect_attention_anomalies`'s state, fed records in step order: each module's series, the
    incidents found, and the step of every probe that recorded attention (with each kind's probes
    in a confirmed run)."""

    def __init__(self) -> None:
        self.shares: dict[str, _AttentionSeries] = {}
        self.logits: dict[str, _AttentionSeries] = {}
        self.found: dict[str, dict[str, Any]] = {}
        self.affected: dict[str, set[int]] = {}
        self.probe_steps: list[int] = []
        self.asked, self.failed = 0, 0
        self.first_failure: tuple[int, Any] | None = None
        self.off: tuple[int, Any] | None = None
        self.not_read: dict[str, tuple[int, str]] = {}
        self.restore_failed: dict[str, tuple[int, str]] = {}
        self.readers_failed: dict[str, tuple[int, str]] = {}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_AttentionAnomalies":
        shares, logits, found, affected, probe_steps = (
            self.shares, self.logits, self.found, self.affected, self.probe_steps)
        asked, failed, first_failure, off = self.asked, self.failed, self.first_failure, self.off
        for record in records:
            probe = record.get("probe")
            if isinstance(probe, dict) and "not_run" in probe:
                if off is None:
                    off = (int(record["step"]), probe["not_run"])
                continue
            if isinstance(probe, dict):
                asked += 1
                if "error" in probe:
                    failed += 1
                    if first_failure is None:
                        first_failure = (int(record["step"]), probe["error"])
            for key, held in (("attention_restore_failed", self.restore_failed),
                              ("attention_reader_failed", self.readers_failed)):
                said = probe.get(key) if isinstance(probe, dict) else None
                if isinstance(said, Mapping):
                    for name, why in said.items():
                        held.setdefault(str(name), (int(record["step"]), str(why)))
            attention = probe.get("attention") if isinstance(probe, dict) and "error" not in probe else None
            unread = probe.get("attention_not_read") if isinstance(probe, dict) and "error" not in probe else None
            if isinstance(unread, Mapping):
                for name, why in unread.items():
                    self.not_read.setdefault(str(name), (int(record["step"]), str(why)))
            if not isinstance(attention, dict) or not attention:
                continue
            index = len(probe_steps)
            step = int(record["step"])
            probe_steps.append(step)
            confirmed: dict[str, list[dict[str, Any]]] = {}
            for module, stats in attention.items():
                share, logit, heads = _attention_values(stats)
                for series_of, value, kinds in (
                    (shares, share, ("attention_collapse", "attention_uniform")),
                    (logits, logit, ("attention_logit_growth",)),
                ):
                    series = series_of.setdefault(module, _AttentionSeries())
                    if value is None:
                        series.runs.clear()
                        continue
                    if len(series.baseline) < _ev_common.ATTN_MIN_HISTORY:
                        series.baseline.append(value)
                        continue
                    base = _ev_system._median(list(series.baseline))
                    flagged = False
                    for kind in kinds:
                        if not _attention_hit(kind, value, base):
                            series.runs.pop(kind, None)
                            continue
                        flagged = True
                        last, length, onset = series.runs.get(kind, (-2, 0, {}))
                        if last != index - 1:
                            length, onset = 0, {
                                "step": step, "value": value, "baseline": base, "baseline_probes": len(series.baseline),
                                "heads": heads, "earlier": list(series.baseline),
                            }
                        length += 1
                        series.runs[kind] = (index, length, onset)
                        if length >= _ev_common.ATTN_SUSTAIN:
                            steps = affected.setdefault(kind, set())
                            steps.update(probe_steps[index - length + 1 : index + 1])
                        if length == _ev_common.ATTN_SUSTAIN:
                            hit = {"module": module, "value": onset["value"], "baseline": onset["baseline"]}
                            if kind == "attention_uniform":
                                hit["rise"] = onset["value"] - onset["baseline"]
                            else:
                                hit["ratio"] = onset["value"] / onset["baseline"]
                                hit.update(_ev_common.robust_score(onset["value"], onset["earlier"]))
                            hit.update(baseline_probes=onset["baseline_probes"], heads=onset["heads"])
                            confirmed.setdefault(kind, []).append(hit)
                    if not flagged:
                        series.baseline.append(value)
                        if len(series.baseline) > _ev_common.ATTN_WINDOW:
                            series.baseline.popleft()
            for kind, hits in confirmed.items():
                if kind not in found:
                    found[kind] = {
                        "kind": kind,
                        "step": probe_steps[index - _ev_common.ATTN_SUSTAIN + 1],
                        "confirmed_step": step,
                        "modules": hits[:_ev_common.ATTN_MODULES],
                        "affected": len(hits),
                    }
        self.asked, self.failed, self.first_failure, self.off = asked, failed, first_failure, off
        return self

    def result(self, not_checked: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        affected, probe_steps = self.affected, self.probe_steps
        asked, failed, first_failure, off = self.asked, self.failed, self.first_failure, self.off
        found = {kind: {**copy.deepcopy(incident), "affected_probes": len(affected[kind]), "probes": len(probe_steps)}
                 for kind, incident in self.found.items()}
        if not_checked is not None and first_failure is not None:
            step, error = first_failure
            not_checked.append({
                "check": "probe",
                "kinds": list(_ev_common.ATTN_KINDS),
                "reason": f"{failed} of {asked} probe{'s' if asked != 1 else ''} failed, the first at step {step}:"
                          f" {error if isinstance(error, str) else json.dumps(error, separators=(',', ':'))}",
                "step": step,
            })
        elif not_checked is not None and off is not None:
            step, why = off
            not_checked.append({
                "check": "probe",
                "kinds": list(_ev_common.ATTN_KINDS),
                "reason": f"the probe was not run: {why if isinstance(why, str) else json.dumps(why, separators=(',', ':'))}",
                "step": step,
            })
        if not_checked is not None and (self.not_read or self.restore_failed or self.readers_failed):
            said: dict[str, list[str]] = {name: [f"the probe read no attention of {name}: {why}"]
                                          for name, (_, why) in self.not_read.items()}
            for name, (at, why) in self.restore_failed.items():
                said.setdefault(name, []).append(
                    f"{name} was not put back after the probe at step {at}: its restore raised {why}, so it may still"
                    " hold what the attention reader switched it to")
            names, readers = sorted(said), sorted(self.readers_failed)
            read = bool(probe_steps)
            not_checked.append({
                "check": "attention_not_read",
                "coverage": "partial" if read else "none",
                **({} if read and not readers else {"kinds": list(_ev_common.ATTN_KINDS)}),
                **({"modules": names} if names else {}),
                **({"readers": readers} if readers else {}),
                "reason": "; ".join([*(part for name in names for part in said[name]), *(
                    f"the attention reader {name} failed: {self.readers_failed[name][1]}" for name in readers)]),
                "step": min(step for step, _ in (
                    *self.not_read.values(), *self.restore_failed.values(), *self.readers_failed.values())),
            })
        return [found[kind] for kind in _ev_common.ATTN_KINDS if kind in found]
