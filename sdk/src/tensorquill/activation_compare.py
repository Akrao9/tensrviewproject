"""The cross-rank activation compare: `replica_activation_mismatch`.

`replica_drift` compares the weights of data-parallel replicas. A fault that corrupts one rank's forward pass and
leaves its weights equal (a device that computes a wrong activation, whose effect is then averaged into every
rank's gradient) is not seen by it. With `init(replica_probe=True)` every rank of a replica group runs the probe's
fixed batch through its weights on the probe's schedule and signs each watched block's whole output (`fold64-v1`,
as a replicated weight is signed), on a record that also holds that step's replica observation (`replica`) and a
signature of the module's buffers as they were when the probe's forward started. This module compares those records
across ranks; no rank waits for another and no collective is issued.

**Peers.** At one launch, group and probe step, the ranks' records are compared only when all of these hold, and
otherwise the step reads `not_compared` with the first reason that fails, in this order (`WHYS`): the records name
a launch (`launch`); at least two ranks were observed (`missing`, or `one_rank` for a group of one); they were
made on the same device type and CUDA device name, with the same CPU threads, signature method and seed
(`device`); the numerical settings their observations record are equal where every rank recorded them
(`settings`); the probe batches whose signature was read are the same (`input`); every rank's record holds a
replica observation (`no_replica_observation`) and the weights it lists are bitwise the same on every rank, the
names and the signatures (`weights_differ`); every rank's record says how many parameters the probed module has
(`parameters_not_recorded`) and its observation lists every one of them (`parameters_not_all_observed`: a frozen
parameter, or one `replica_params=` does not select, is not in it and may differ unseen); every rank's record holds
the buffers' signature
(`buffers_not_recorded`) and it is the same on every rank (`buffers_differ`: under DDP a model with BatchNorm
running statistics, or any buffer a training forward updates that DDP synchronises only at the next forward, gives
this on a healthy run). A block is compared only where every rank observed read it with the same shape and dtype;
the others are listed under `blocks_not_compared`, and a step none of whose blocks could be compared reads
`not_compared` (`blocks`). A rank of the group with no `replica_probe` at the step (its probe failed, its session
stopped, or it has not reached the step yet) is `missing`, never equal.

**Difference.** A block whose signature differs among the compared ranks is a difference. The rank that differs is
named by the replicas' majority rule on signatures (`evidence._attributed_by_signatures`, as it is): a strict
majority with one signature names the others; two ranks are `inconclusive` (`two_ranks`). A rank whose block output
holds a value that is not finite stands apart, as a weight that is not finite does. A step's attribution is its
blocks' when they all give the same one (`blocks_disagree` otherwise).

**When it raises (an invariant).** A difference raises only when the compared ranks made their probe forward on the
CPU and every one of their probe batches was read and equal. On any other device the difference is kept as evidence
(`evidence_only`: `bitwise_not_measured_on_gpu`) and raises nothing: bitwise equality of healthy GPU ranks has not
been measured. With `probe=` a callable the inputs cannot be shown equal: the step is compared, carries the note
`input_not_read`, and raises nothing. Consecutive differing steps of one launch and group whose differences name the
same ranks and blocks are one incident, dated at the first, with `last_step` and `steps`.

**Bounded.** The result keeps counts, the first and last step of each outcome, the first `FULL` differing steps in
full, the latest `LISTED` steps not compared, the first `INCIDENTS` incidents and `NOT_RAISED` differences withheld,
each with its total; an agreeing step is only counted. A judge keeps a step's records only until the step is final
(every rank of its group gave it or is past it, `ProbeCompare.finalize`): what is final is folded into those counts
and lists and let go, so its memory and a look's work do not grow with the run.

**Order of attempts.** As the replica comparison keys a step by its launch: of a rank's attempts, the first whose
record names a launch keeps it, and a later attempt's records under the same launch are set aside (`set_aside`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

from .evidence import NO_PEER_WORDS, _attributed_by_signatures, is_scalar_record

KIND = "replica_activation_mismatch"
SOURCE = "replica_probe"
FULL = 5  # differing steps kept in full (the first)
LISTED = 20  # blocks an entry names, steps not compared listed (the latest), set-aside rows listed (the first)
INCIDENTS = 20  # incidents kept (the first), the rest counted
NOT_RAISED = 5  # differences withheld kept in full (the first), the rest counted
SECTION_BYTES = 1 << 20  # the result's own cap in JSON bytes (`bounded`), far below the intake's 64 MiB
INPUT_NOT_READ = "input_not_read"
NOT_MEASURED = "bitwise_not_measured_on_gpu"
NOT_MEASURED_WORDS = ("bitwise equality of the same computation across GPU ranks has not been measured, so a"
                      " difference there is kept as evidence and raises nothing")
# The reasons a step is not compared, in the order `_entry` tries them.
WHYS = ("launch", "missing", "one_rank", "device", "settings", "input", "no_replica_observation", "weights_differ",
        "parameters_not_recorded", "parameters_not_all_observed", "buffers_not_recorded", "buffers_differ", "blocks")
PARAMETERS_WORDS = ("so a parameter the check did not see may differ between ranks; replica_params= covering the whole"
                    " model makes it comparable, and a model with frozen parameters is not compared in 0.1.0")
BUFFERS_WORDS = ("the ranks' buffers differed when the probe ran (under DDP, BatchNorm running statistics or any"
                 " buffer a training forward updates are each rank's own until DDP broadcasts rank 0's at the next"
                 " forward), so their outputs cannot be compared; SyncBatchNorm on GPUs, track_running_stats=False,"
                 " or LayerNorm or GroupNorm make them comparable")
_PROBE_KEYS = ("launch", "group", "device", "device_name", "threads", "signature", "seed", "input", "parameters",
               "buffers", "blocks", "unread", "not_run", "error")
_M128 = (1 << 128) - 1


def wanted(record: Mapping[str, Any]) -> bool:
    """Whether a record gives the compare anything: a training record with a `replica_probe`."""
    return not is_scalar_record(record) and isinstance(record.get("replica_probe"), Mapping)


def _text(value: Any) -> Any:
    return sys.intern(value) if isinstance(value, str) else value


def _digest(value: Any) -> str:
    return hashlib.blake2b(json.dumps(value, sort_keys=True, default=repr).encode("utf-8", "surrogatepass"),
                           digest_size=16).hexdigest()


def probe_part(record: Mapping[str, Any]) -> dict[str, Any]:
    """What the compare reads of one record, and nothing more: its rank, attempt and step; of its `replica_probe` the
    peers' facts, the input's and the buffers' signatures and each block's signature, shape, dtype and numbers; one
    digest of the replica observation's weights (names and signatures) and one of its numerical settings. Only text
    that is the same at every step is interned (names, the launch, the device): a signature is not, so it goes with
    its part."""
    found = record["replica_probe"]
    part: dict[str, Any] = {"rank": record.get("rank", 0), "attempt": record.get("attempt", 0), "step": record.get("step")}
    probe: dict[str, Any] = {}
    for key in _PROBE_KEYS:
        if key not in found:
            continue
        value = found[key]
        if key in ("input", "buffers"):
            value = value.get("sig") if isinstance(value, Mapping) and isinstance(value.get("sig"), str) else None
        elif key == "blocks" and isinstance(value, Mapping):
            value = {_text(name): ({k: (_text(v) if k == "dtype" else v) for k, v in row.items()
                                    if k in ("sig", "shape", "dtype", "std", "abs_max", "nonfinite")}
                                   if isinstance(row, Mapping) else row) for name, row in value.items()}
        elif key == "unread":
            continue
        elif key == "parameters":
            value = ({"count": value["count"], "first_not_observed": [str(n) for n in (value.get("first_not_observed") or ())][:5]}
                     if isinstance(value, Mapping) and isinstance(value.get("count"), int)
                     and not isinstance(value.get("count"), bool) else None)
        elif key in ("launch", "device", "device_name", "signature") and isinstance(value, str):
            value = _text(value)  # the same on every rank and step: one copy
        probe[key] = value
    if "input" not in probe:
        probe["input"] = None
    part["probe"] = probe
    observation = record.get("replica")
    if isinstance(observation, Mapping):
        params = observation.get("params")
        weights = sorted((str(name), str(row.get("sig"))) for name, row in params.items()
                         if isinstance(row, Mapping)) if isinstance(params, Mapping) else []
        part["weights"] = _digest(weights)
        part["observed"] = len(weights)
        if isinstance(observation.get("settings"), Mapping):
            part["settings"] = _digest(observation["settings"])
            part["settings_values"] = observation["settings"]
    return part


def _same(values: Iterable[Any]) -> bool:
    return len({json.dumps(value, sort_keys=True, default=repr) for value in values}) <= 1


def _key_order(key: tuple[Any, ...]) -> tuple[Any, ...]:
    launch, group, step = key
    return (step, launch is not None, launch or "", list(group))


def _entry(key: tuple[Any, ...], seen: Mapping[int, Mapping[str, Any]],
           why_missing: Mapping[int, str]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """One step's entry and, when it raises, its incident."""
    launch, group, step = key
    observed = sorted(seen)
    missing = [rank for rank in group if rank not in seen]
    entry: dict[str, Any] = {"step": step, "launch": launch, "group": list(group), "observed": observed,
                             **({"missing": missing} if missing else {}),
                             **({"missing_why": {str(r): f"its probe failed: {w}" for r, w in sorted(why_missing.items())}}
                                if why_missing else {})}

    def not_compared(why: str, **more: Any) -> tuple[dict[str, Any], None]:
        return {**entry, "result": "not_compared", "why": why, **more}, None

    probes = {rank: seen[rank]["probe"] for rank in observed}
    if launch is None and observed:
        return not_compared("launch")
    if len(observed) < 2:
        return not_compared("missing" if missing else "one_rank", note=NO_PEER_WORDS)
    if not _same((p.get("device"), p.get("device_name"), p.get("threads"), p.get("signature"), p.get("seed"))
                 for p in probes.values()):
        return not_compared("device")
    settings = [seen[rank].get("settings") for rank in observed]
    if all(isinstance(s, str) for s in settings) and not _same(settings):
        return not_compared("settings")
    read = {rank: p["input"] for rank, p in probes.items() if isinstance(p.get("input"), str)}
    if not _same(read.values()):
        return not_compared("input")
    input_read = len(read) == len(observed)
    if any("weights" not in seen[rank] for rank in observed):
        return not_compared("no_replica_observation", ranks=[rank for rank in observed if "weights" not in seen[rank]])
    if not _same(seen[rank]["weights"] for rank in observed):
        return not_compared("weights_differ")
    if any(not isinstance(p.get("parameters"), Mapping) for p in probes.values()):
        return not_compared("parameters_not_recorded",
                            ranks=[rank for rank, p in probes.items() if not isinstance(p.get("parameters"), Mapping)])
    short = {rank: (seen[rank]["observed"], p["parameters"]["count"]) for rank, p in probes.items()
             if seen[rank]["observed"] < p["parameters"]["count"]}
    if short:
        rank = min(short, key=lambda r: (short[r][0] - short[r][1], r))  # the rank whose observation covers least
        first = probes[rank]["parameters"].get("first_not_observed") or []
        return not_compared("parameters_not_all_observed", observed=short[rank][0], parameters=short[rank][1],
                            **({"not_observed": first} if first else {}))
    if any(not isinstance(p.get("buffers"), str) for p in probes.values()):
        return not_compared("buffers_not_recorded",
                            ranks=[rank for rank, p in probes.items() if not isinstance(p.get("buffers"), str)])
    if not _same(p["buffers"] for p in probes.values()):
        return not_compared("buffers_differ")
    blocks = {rank: p.get("blocks") if isinstance(p.get("blocks"), Mapping) else {} for rank, p in probes.items()}
    left_out: dict[str, str] = {}
    compared: list[str] = []
    differ: list[str] = []
    for name in sorted({name for held in blocks.values() for name in held}):
        rows = {rank: held[name] for rank, held in blocks.items() if isinstance(held.get(name), Mapping)}
        lacking = [rank for rank in observed if rank not in rows]
        if lacking:
            left_out[name] = f"not read on rank{'s' if len(lacking) != 1 else ''} {', '.join(map(str, lacking))}"
        elif not _same(row.get("shape") for row in rows.values()):
            left_out[name] = "shape"
        elif not _same(row.get("dtype") for row in rows.values()):
            left_out[name] = "dtype"
        else:
            compared.append(name)
            if not _same(row.get("sig") for row in rows.values()):
                differ.append(name)
    entry = {**entry, "compared": observed, "device": probes[observed[0]].get("device")}
    if left_out:
        entry["blocks_not_compared"] = dict(list(left_out.items())[:LISTED])
        if len(left_out) > LISTED:
            entry["blocks_not_compared_total"] = len(left_out)
    if not compared:
        return not_compared("blocks")
    entry["blocks_compared"] = len(compared)
    if not input_read:
        entry["note"] = INPUT_NOT_READ
    on_cpu = entry["device"] == "cpu"
    if not on_cpu:
        entry["evidence_only"] = NOT_MEASURED
    entry["can_raise"] = on_cpu and input_read
    if not differ:
        return {**entry, "result": "agree"}, None
    named = differ[:LISTED]
    by_block = {name: _attributed(name, blocks) for name in named}
    verdicts = list({json.dumps(v, sort_keys=True): v for v in by_block.values()}.values())
    attribution = verdicts[0] if len(verdicts) == 1 else {"verdict": "inconclusive", "why": "blocks_disagree",
                                                         "by_block": by_block}
    entry = {**entry, "result": "differ", "blocks_differ": named,
             **({"blocks_differ_total": len(differ)} if len(differ) > LISTED else {}), "attribution": attribution}
    if not entry["can_raise"]:
        return entry, None
    values = [seen[rank].get("settings_values") for rank in observed]
    incident = {
        "kind": KIND, "step": step, "launch": launch, "group": list(group), "blocks": named,
        "blocks_total": len(differ), "attribution": attribution,
        "numbers": {name: {str(rank): {k: blocks[rank][name].get(k) for k in ("std", "abs_max", "nonfinite")}
                           for rank in observed} for name in named},
        **({"numerical_settings": {"same": True, "values": values[0]}} if all(isinstance(v, Mapping) for v in values)
           else {}),
        "source": SOURCE,
    }
    return entry, incident


def _attributed(name: str, blocks: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """The majority rule on signatures for one block whose signatures differ; a rank whose output holds a value that
    is not finite stands apart from the others and never makes the majority."""
    rows = {rank: held[name] for rank, held in blocks.items()}
    apart = {rank for rank, row in rows.items() if _count(row.get("nonfinite")) > 0}
    if not apart or len(rows) == 2:
        return _attributed_by_signatures(rows)
    finite = [rank for rank in sorted(rows) if rank not in apart]
    held: dict[str, list[int]] = {}
    for rank in finite:
        held.setdefault(str(rows[rank].get("sig")), []).append(rank)
    most = max(held.values(), key=len) if held else []
    if 2 * len(most) <= len(rows):
        return {"verdict": "inconclusive", "why": "no_majority"}
    return {"verdict": "attributed", "outliers": [rank for rank in sorted(rows) if rank not in most]}


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


# --- the bounded fold -------------------------------------------------------------------------------------------------


def _first(kept: list[dict[str, Any]], item: dict[str, Any], limit: int) -> None:
    """Keeps the `limit` items of smallest order (`_order`) in `kept`, whatever order they come in."""
    kept.append(item)
    kept.sort(key=_order)
    del kept[limit:]


def _last(kept: list[dict[str, Any]], item: dict[str, Any], limit: int) -> None:
    kept.append(item)
    kept.sort(key=_order)
    del kept[:-limit]


def _order(item: Mapping[str, Any]) -> tuple[Any, ...]:
    return _key_order((item.get("launch"), tuple(item.get("group") or ()), item.get("step")))


def _span(span: dict[str, Any] | None, step: int) -> dict[str, Any]:
    if span is None:
        return {"count": 1, "first": step, "last": step}
    return {"count": span["count"] + 1, "first": min(span["first"], step), "last": max(span["last"], step)}


class _Fold:
    """What the steps folded so far give, bounded: counts, spans, the first `FULL` differing entries, the latest
    `LISTED` gaps, the incidents (consecutive differing steps of one launch and group whose differences name the same
    ranks and blocks are one), the differences withheld. Each (launch, group) is folded in step order."""

    def __init__(self) -> None:
        self.steps: dict[str, Any] | None = None
        self.agree: dict[str, Any] | None = None
        self.differ: dict[str, Any] | None = None
        self.gaps: dict[str, Any] | None = None
        self.full: list[dict[str, Any]] = []
        self.latest: list[dict[str, Any]] = []
        self.by_why: dict[str, int] = {}
        self.compared = 0
        self.can_raise = 0
        self.input_not_read = 0
        self.devices: set[str] = set()
        self.runs: dict[tuple[Any, ...], dict[str, Any]] = {}  # (launch, group): the incident still open
        self.closed: list[dict[str, Any]] = []
        self.closed_total = 0
        self.held: list[dict[str, Any]] = []
        self.held_span: dict[str, Any] | None = None

    def add(self, entry: dict[str, Any], incident: dict[str, Any] | None, withheld: list[dict[str, Any]]) -> None:
        step, place = entry["step"], (entry["launch"], tuple(entry["group"]))
        self.steps = _span(self.steps, step)
        result = entry["result"]
        if result == "not_compared":
            self.gaps = _span(self.gaps, step)
            self.by_why[entry["why"]] = self.by_why.get(entry["why"], 0) + 1
            _last(self.latest, {k: entry[k] for k in ("step", "launch", "group", "why", "missing", "missing_why",
                                                      "note", "ranks", "observed", "parameters", "not_observed")
                                if k in entry}, LISTED)
        else:
            self.compared += 1
            self.can_raise += bool(entry.get("can_raise"))
            self.input_not_read += entry.get("note") == INPUT_NOT_READ
            if entry.get("device") != "cpu":
                self.devices.add(str(entry.get("device")))
            if result == "agree":
                self.agree = _span(self.agree, step)
            else:
                self.differ = _span(self.differ, step)
                _first(self.full, entry, FULL)
        if incident is not None and withheld:
            self.held_span = _span(self.held_span, step)
            _first(self.held, {**incident, "not_read": withheld}, NOT_RAISED)
            incident = None
        open_run = self.runs.get(place)
        if incident is not None:
            same = (json.dumps(incident["attribution"], sort_keys=True), tuple(incident["blocks"]), incident["blocks_total"])
            if open_run is not None and open_run["same"] == same:
                open_run["incident"]["last_step"] = step
                open_run["incident"]["steps"] += 1
                return
            self._close(place)
            self.runs[place] = {"same": same, "incident": {**incident, "last_step": step, "steps": 1}}
        elif open_run is not None:
            self._close(place)

    def _close(self, place: tuple[Any, ...]) -> None:
        open_run = self.runs.pop(place, None)
        if open_run is not None:
            self.closed_total += 1
            _first(self.closed, open_run["incident"], INCIDENTS)

    def result(self) -> dict[str, Any]:
        incidents = list(self.closed)
        for open_run in self.runs.values():
            _first(incidents, dict(open_run["incident"]), INCIDENTS)
        total = self.closed_total + len(self.runs)
        steps = self.steps or {"count": 0}
        out: dict[str, Any] = {
            "v": 2,
            "steps": dict(steps),
            "compared": {"count": self.compared, "can_raise": self.can_raise,
                         **({"evidence_only": self.compared - self.can_raise} if self.compared > self.can_raise else {}),
                         **({"devices": sorted(self.devices)} if self.devices else {}),
                         **({"input_not_read": self.input_not_read} if self.input_not_read else {})},
            **({"agree": dict(self.agree)} if self.agree else {}),
            **({"differ": {**self.differ, "entries": list(self.full)}} if self.differ else {}),
            **({"not_compared": {**self.gaps, "by_why": dict(sorted(self.by_why.items())), "latest": list(self.latest)}}
               if self.gaps else {}),
            "incidents": incidents,
            **({"incidents_total": total} if total > len(incidents) else {}),
            **({"not_raised": list(self.held), "not_raised_steps": dict(self.held_span)} if self.held else {}),
        }
        return out


# --- the comparison kept between looks --------------------------------------------------------------------------------


def _gave(part: Mapping[str, Any] | None, failed: str | None, launch: Any, step: int) -> Mapping[str, Any]:
    """What a rank gave a step, as it is told when the step is final and when the rank gives it again: the part, or
    for a probe that failed only why, with the step and launch (a cell keeps no more of it)."""
    return {"failed": failed, "step": step, "launch": launch} if failed is not None else part  # type: ignore[return-value]


class ProbeCompare:
    """One run's activation compare, given each rank's parts as they come (`take`), kept between looks.

    A step's records are kept until the step is final (`finalize`: every rank of its group gave it, or is past it
    by `past(rank, launch, step)`, and every earlier step of its launch and group is final), then folded into a
    bounded `_Fold` and let go. `result` folds the steps not final into a copy of it, so a look's work is that of the
    steps not final, and the result is what folding every step in order gives (`compare_probes`).

    A rank judged again (`forget`, then `take` of all its parts, then `settle`): its parts for steps already final
    are told by a sum of their digests; if they are not the ones it gave before, `spoiled` is set and the compare
    must be made again from every rank's parts."""

    def __init__(self) -> None:
        self.cells: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.keeps: dict[tuple[int, str], Any] = {}
        self.not_run: dict[int, str] = {}
        self.aside: dict[int, list[Any]] = {}  # rank: [count, the first LISTED rows set aside]
        self.fold = _Fold()
        self.final_upto: dict[tuple[Any, ...], int] = {}  # (launch, group): its last final step
        self.given: dict[int, list[int]] = {}  # rank: [parts given to final steps, the sum of their digests]
        # A rank being given its parts again: the digest of what it gives each final step, the last part for a step
        # winning as in a cell, summed as `given` is at `settle`.
        self.again: dict[int, dict[tuple[Any, ...], int]] = {}
        self.spoiled = False
        self.work = 0  # steps made into entries: what a look costs (a test counts it)

    def take(self, rank: int, parts: Iterable[Mapping[str, Any]]) -> None:
        for part in parts:
            self._take(rank, part)

    def _take(self, rank: int, part: Mapping[str, Any]) -> None:
        probe, step = part.get("probe"), part.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or not isinstance(probe, Mapping):
            return
        if "not_run" in probe:
            self.not_run.setdefault(rank, str(probe.get("not_run")))
            return
        launch = probe.get("launch") if isinstance(probe.get("launch"), str) else None
        group = probe.get("group")
        # A group that is not a list of ranks (integers, not bools) is none: unhashable or mixed members would raise.
        group = tuple(group) if isinstance(group, (list, tuple)) and all(
            isinstance(r, int) and not isinstance(r, bool) for r in group) else ()
        if launch is not None:
            keeper = self.keeps.setdefault((rank, launch), part.get("attempt"))
            if keeper != part.get("attempt"):
                held = self.aside.setdefault(rank, [0, []])
                held[0] += 1
                if len(held[1]) < LISTED:
                    held[1].append({"rank": rank, "attempt": part.get("attempt"), "step": step, "launch": launch})
                return
        key = (launch, group, step)
        if step <= self.final_upto.get((launch, group), -1):
            # A step already folded: its parts come again only when the rank is judged again.
            if rank in self.again:
                failed = str(probe.get("error")) if "error" in probe else None
                self.again[rank][key] = int(_digest(_gave(part, failed, launch, step)), 16)
            else:
                self.spoiled = True
            return
        cell = self.cells.setdefault(key, {"parts": {}, "failed": {}})
        if "error" in probe:
            cell["failed"][rank] = str(probe.get("error"))
            cell["parts"].pop(rank, None)
        else:
            cell["parts"][rank] = part
            cell["failed"].pop(rank, None)
        cell.pop("made", None)

    def forget(self, rank: int) -> None:
        """Everything the rank gave to steps not final, as if it had given nothing; its parts of final steps are
        counted again as they come (`settle`)."""
        for cell in self.cells.values():
            if rank in cell["parts"] or rank in cell["failed"]:
                cell["parts"].pop(rank, None)
                cell["failed"].pop(rank, None)
                cell.pop("made", None)
        for key in [key for key in self.keeps if key[0] == rank]:
            del self.keeps[key]
        self.not_run.pop(rank, None)
        self.aside.pop(rank, None)
        self.again[rank] = {}

    def settle(self) -> None:
        for rank, again in self.again.items():
            if [len(again), sum(again.values()) & _M128] != self.given.get(rank, [0, 0]):
                self.spoiled = True
        self.again = {}

    def _made(self, key: tuple[Any, ...], cell: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if "made" not in cell:
            self.work += 1
            cell["made"] = _entry(key, cell["parts"], cell["failed"])
        return cell["made"]

    def finalize(self, past: Callable[[int, Any, int], bool],
                 rows_not_read: Callable[[Mapping[str, Any]], list[dict[str, Any]]] | None = None) -> None:
        """Folds and lets go each step that is final, in step order within each launch and group."""
        by_place: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        for key in self.cells:
            by_place.setdefault(key[:2], []).append(key)
        for place, keys in by_place.items():
            for key in sorted(keys, key=_key_order):
                cell = self.cells[key]
                launch, group, step = key
                if not all(rank in cell["parts"] or rank in cell["failed"] or past(rank, launch, step) for rank in group):
                    break
                entry, incident = self._made(key, cell)
                withheld = rows_not_read(incident) if incident is not None and rows_not_read is not None else []
                self.fold.add(entry, incident, withheld)
                for rank, part in cell["parts"].items():
                    self._given(rank, _gave(part, None, launch, step))
                for rank, why in cell["failed"].items():
                    self._given(rank, _gave(None, why, launch, step))
                del self.cells[key]
                self.final_upto[place] = step

    def _given(self, rank: int, part: Mapping[str, Any]) -> None:
        held = self.given.setdefault(rank, [0, 0])
        held[0] += 1
        held[1] = (held[1] + int(_digest(part), 16)) & _M128

    def result(self, rows_not_read: Callable[[Mapping[str, Any]], list[dict[str, Any]]] | None = None) -> dict[str, Any]:
        """The compare's result: the final steps' fold with the steps not final folded into a copy, in order."""
        fold = copy.deepcopy(self.fold)
        for key in sorted(self.cells, key=_key_order):
            entry, incident = self._made(key, self.cells[key])
            withheld = rows_not_read(incident) if incident is not None and rows_not_read is not None else []
            fold.add(entry, incident, withheld)
        out = fold.result()
        if self.not_run:
            out["not_run"] = [{"rank": rank, "reason": why} for rank, why in sorted(self.not_run.items())]
        aside_total = sum(held[0] for held in self.aside.values())
        if aside_total:
            rows: list[dict[str, Any]] = []
            for _, held in sorted(self.aside.items()):
                for row in held[1]:
                    _first(rows, row, LISTED)
            out["set_aside"] = rows
            if aside_total > len(rows):
                out["set_aside_total"] = aside_total
        return out

    def asked(self) -> bool:
        """Whether any rank wrote a `replica_probe`: the run's object then carries the compare's result."""
        return bool(self.cells or self.fold.steps or self.not_run or self.aside)


def compare_probes(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Every rank's `replica_probe` records of one run compared (the module's rules), bounded as the module says.
    `records` are every rank's records as written, each rank's in its own order."""
    compare = ProbeCompare()
    for record in records:
        if wanted(record):
            compare.take(record.get("rank", 0), [probe_part(record)])
    return compare.result()


def asked(found: Mapping[str, Any]) -> bool:
    """Whether a result holds anything: a step, a rank that did not run the compare, or a row set aside."""
    return bool(_number((found.get("steps") or {}).get("count")) or found.get("not_run") or found.get("set_aside"))


def status_section(found: dict[str, Any]) -> dict[str, Any]:
    """The result as the judge puts it under the status's `replica.probe`: bounded, and with the `not_checked` entry
    the kind's check gives where it is unavailable, which the server's run state counts as it counts a rank's."""
    out = bounded(found)
    gap = kind_check(out)[1]
    return {**out, "not_checked": gap} if gap is not None else out


def step_entries(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every step's entry, in order and unbounded: what `compare_probes` counts and keeps a few of. For a reader that
    wants each step of a short run, and for tests."""
    compare = ProbeCompare()
    for record in records:
        if wanted(record):
            compare.take(record.get("rank", 0), [probe_part(record)])
    return [compare._made(key, compare.cells[key])[0] for key in sorted(compare.cells, key=_key_order)]


def bounded(found: dict[str, Any], limit: int = SECTION_BYTES) -> dict[str, Any]:
    """The result within `limit` JSON bytes: when it is larger (a very large group or very many blocks), its full
    entries are cut first, then all but the first incident's numbers, and `cut` says what was cut. The counts, the
    spans and the first incident always stay, so a cut never hides that something was raised."""
    if len(json.dumps(found, default=repr)) <= limit:
        return found
    out = copy.deepcopy(found)
    cut: list[str] = []
    for path in (("differ", "entries"), ("not_compared", "latest"), ("not_raised",), ("set_aside",)):
        holder = out
        for key in path[:-1]:
            holder = holder.get(key) or {}
        if holder.get(path[-1]):
            holder[path[-1]] = []
            cut.append(".".join(path))
        if len(json.dumps(out, default=repr)) <= limit:
            break
    if len(json.dumps(out, default=repr)) > limit and out.get("incidents"):
        total = out.get("incidents_total", len(out["incidents"]))
        out["incidents"] = [{k: v for k, v in out["incidents"][0].items() if k != "numbers"}]
        if total > 1:
            out["incidents_total"] = total
        cut.append("incidents")
    out["cut"] = {"limit_bytes": limit, "lists": cut}
    return out


# Why a result was not sent (`not_sent`), in words for a reader.
NOT_SENT_WORDS = {"over_cap": "even its stub did not fit beside the ranks' replica comparison in the intake's cap"}


def not_sent(found: Mapping[str, Any], why: str = "over_cap") -> dict[str, Any]:
    """What stays of the result under the status's `replica.probe` when even its stub (`bounded`) does not fit beside
    the replica comparison in the intake's cap: that it was not sent, why (a code of `NOT_SENT_WORDS`), a
    `not_checked` entry for the server's run state (its check only: a reader gives the words, `kind_check`), and,
    where an incident was raised, the first one's kind and step with `incidents_total`, so that no reader takes the
    kind for one not configured, or the run for healthy. At most about 170 JSON bytes."""
    out: dict[str, Any] = {"v": found.get("v"), "not_sent": why, "not_checked": {"check": "replica_probe"}}
    first = first_incident(found)
    if first is not None:
        out["incidents"] = [{"kind": KIND, "step": first.get("step")}]
        out["incidents_total"] = found.get("incidents_total", 1)
    return out


# --- what a reader says of it ---------------------------------------------------------------------------------------

NEEDS = ("replica_probe (replica_probe=True, with probe= and replica_group=) on every judged rank, and at least two"
         " ranks")


def _ranks(ranks: Sequence[int]) -> str:
    return f"rank{'s' if len(ranks) != 1 else ''} {', '.join(str(r) for r in ranks)}"


def _number(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def kind_check(found: Any, needs: str = NEEDS) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The run's `replica_activation_mismatch` entry of `kind_checks` from the compare's result (`compare_probes`, or
    `replica.probe` in the server's status), and the `not_checked` entry that goes with it when it is unavailable.

    `not_configured`: no rank wrote a `replica_probe` (the option is off, or it lacked `probe=` or a replica group),
    or every step is a group of one rank (`NO_PEER_WORDS`). `checked`: some step was compared on ranks whose
    differences can raise (the CPU, every input read). `unavailable`, with `check` `replica_probe` and the reason,
    when it was asked for and: some rank did not run it (a sharded model, `not_run`); or the steps compared could not
    raise (another device than the CPU, or a probe batch whose signature was not read); or no step was compared (the
    latest step's reason, in words for differing buffers). `coverage` counts the steps and compared ones and lists the
    latest `LISTED` steps not compared."""
    if not isinstance(found, Mapping):
        return {"value": "not_configured", "enough_history": False, "needs": needs}, None
    if "not_sent" in found:
        reason = f"the activation compare's result was not sent: {NOT_SENT_WORDS.get(found['not_sent'], found['not_sent'])}"
        return ({"value": "unavailable", "enough_history": False, "needs": needs, "check": "replica_probe",
                 "reason": reason}, {"check": "replica_probe", "kinds": [KIND], "reason": reason})
    steps = _number((found.get("steps") or {}).get("count"))
    compared = found.get("compared") if isinstance(found.get("compared"), Mapping) else {}
    gaps = found.get("not_compared") if isinstance(found.get("not_compared"), Mapping) else {}
    not_run = [e for e in found.get("not_run") or () if isinstance(e, Mapping)]
    count, raising = _number(compared.get("count")), _number(compared.get("can_raise"))
    latest = [g for g in gaps.get("latest") or () if isinstance(g, Mapping)]
    coverage = {"steps": steps, "compared": count,
                **({"evidence_only": count - raising} if count > raising else {}),
                **({"not_compared": latest} if latest else {}),
                **({"not_compared_omitted": _number(gaps.get("count")) - len(latest)}
                   if _number(gaps.get("count")) > len(latest) else {})}
    if not steps and not not_run:
        return {"value": "not_configured", "enough_history": False, "needs": needs}, None
    if steps and not not_run and _number((gaps.get("by_why") or {}).get("one_rank")) == steps:
        return {"value": "not_configured", "enough_history": False, "needs": needs, "note": NO_PEER_WORDS,
                "coverage": coverage}, None
    reasons = []
    if not_run:
        by_reason: dict[str, list[int]] = {}
        for e in not_run:
            by_reason.setdefault(str(e.get("reason")), []).append(e.get("rank"))
        reasons.extend(f"the activation compare was not run on {_ranks(ranks)}: {why}" for why, ranks in by_reason.items())
    if raising and not not_run:
        return {"value": "checked", "enough_history": True, "needs": needs, "coverage": coverage}, None
    if raising:
        pass  # compared, but some rank did not run it: the reason above
    elif count:
        devices = [str(d) for d in compared.get("devices") or ()]
        if devices:
            reasons.append(f"{count} probe step{'s' if count != 1 else ''} compared on {', '.join(devices)}:"
                           f" {NOT_MEASURED_WORDS}")
        elif _number(compared.get("input_not_read")):
            reasons.append("the probe batch is a callable (probe=), so the ranks' inputs could not be shown to be the"
                           " same: differences are kept as evidence and raise nothing")
    elif steps and not latest:
        # The list of the latest steps not compared was cut (`bounded`): their counts by reason are what is left.
        by_why = gaps.get("by_why") if isinstance(gaps.get("by_why"), Mapping) else {}
        counted = ", ".join(f"{why} on {_number(n)}" for why, n in sorted(by_why.items()))
        reasons.append(f"none of the {steps} probe step{'s' if steps != 1 else ''} was compared"
                       + (f" ({counted})" if counted else "")
                       + "; the list of the latest steps not compared was cut to keep the result within its size")
    elif steps:
        last = latest[-1]
        why = next(iter((last.get("missing_why") or {}).items()), None)
        reasons.append(f"none of the {steps} probe step{'s' if steps != 1 else ''} was compared: the latest,"
                       f" step {last.get('step')}, {last.get('why')}"
                       + (f", missing {_ranks(last['missing'])}" if last.get("missing") else "")
                       + (f" (rank {why[0]}: {why[1]})" if why else "")
                       + (f": {BUFFERS_WORDS}" if last.get("why") == "buffers_differ" else "")
                       + (f": the replica observation the check rests on covered {last.get('observed')} of the"
                          f" {last.get('parameters')} parameters of the probed module"
                          + (f" (left out: {', '.join(str(n) for n in last['not_observed'])}"
                             + (", and more" if _number(last.get('parameters')) - _number(last.get('observed'))
                                > len(last['not_observed']) else "") + ")" if last.get("not_observed") else "")
                          + f", {PARAMETERS_WORDS}" if last.get("why") == "parameters_not_all_observed" else ""))
    reason = "; ".join(reasons)
    check = {"value": "unavailable", "enough_history": False, "needs": needs, "check": "replica_probe", "reason": reason,
             "coverage": coverage}
    return check, {"check": "replica_probe", "kinds": [KIND], "reason": reason}


def first_incident(found: Any) -> dict[str, Any] | None:
    """The first incident of the compare's result, as a run incident: one for the kind, as each detector gives its
    first; the others are in the result's `incidents` (the first `INCIDENTS`, `incidents_total` counting them)."""
    if not isinstance(found, Mapping):
        return None
    return next((dict(i) for i in found.get("incidents") or () if isinstance(i, Mapping)), None)


def describe(incident: Mapping[str, Any]) -> str:
    """One sentence for a `replica_activation_mismatch` incident."""
    if "blocks" not in incident:  # the first incident of a result that was not sent (`not_sent`): its kind and step
        return (f"At step {incident.get('step')} the ranks' activation compare raised {KIND}; what it found was not"
                f" sent: {NOT_SENT_WORDS['over_cap']}.")
    blocks = [str(b) for b in incident.get("blocks") or ()]
    total = incident.get("blocks_total") if isinstance(incident.get("blocks_total"), int) else len(blocks)
    shown = ", ".join(blocks[:3]) + (f" and {total - 3} more" if total > 3 else "")
    attribution = incident.get("attribution") if isinstance(incident.get("attribution"), Mapping) else {}
    if attribution.get("verdict") == "attributed":
        outliers = list(attribution.get("outliers") or ())
        who = f"{_ranks(outliers)} {'stands' if len(outliers) == 1 else 'stand'} apart from the others"
    else:
        who = f"which rank is wrong is not known ({attribution.get('why', 'inconclusive')})"
    group = ", ".join(str(r) for r in incident.get("group") or ())
    steps = _number(incident.get("steps"))
    more = (f", and at every probe step after it to step {incident.get('last_step')} ({steps} steps)"
            if steps > 1 else "")
    return (f"At step {incident.get('step')} the ranks {group} ran the same probe input, with parameters and buffers that"
            f" hash equal on these ranks, on the CPU, and computed different outputs in {shown}{more}: {who}.")


def line(found: Any, check: Any) -> str | None:
    """One line on the compare for a summary, or None when nothing was asked for."""
    if not isinstance(found, Mapping) or not isinstance(check, Mapping):
        return None
    coverage = check.get("coverage") if isinstance(check.get("coverage"), Mapping) else None
    if coverage is None:
        return f"Activation compare: {check.get('reason')}." if check.get("value") == "unavailable" else None
    said = f"Activation compare: {coverage.get('compared', 0)} of {coverage.get('steps', 0)} probe steps compared"
    differ = found.get("differ") if isinstance(found.get("differ"), Mapping) else None
    if differ:
        entries = [e for e in differ.get("entries") or () if isinstance(e, Mapping)]
        first = entries[0] if entries else {}
        said += (f"; outputs differ at {differ.get('count')} step{'s' if differ.get('count') != 1 else ''}"
                 f" ({differ.get('first')} to {differ.get('last')})"
                 + (f", first in {', '.join(str(b) for b in (first.get('blocks_differ') or ())[:3])}" if first else "")
                 + (" (evidence only: not raised)" if not found.get("incidents") else ""))
    if check.get("value") == "unavailable":
        said += f"; not checked: {check.get('reason')}"
    return said + "."


def not_raised_words(found: Mapping[str, Any]) -> str:
    """The differences the judge withheld because a row their comparison reads could not be read (`not_raised`), in
    words and bounded: their count, first and last step, and the first `NOT_RAISED` of them with the rows that
    withheld each, or, where `bounded` cut that list, the count and steps alone. Empty when there is none."""
    held = [e for e in found.get("not_raised") or () if isinstance(e, Mapping)]
    span = found.get("not_raised_steps") if isinstance(found.get("not_raised_steps"), Mapping) else {}
    count = _number(span.get("count")) or len(held)
    cut = found.get("cut") if isinstance(found.get("cut"), Mapping) else {}
    if not held:
        return "" if not count or "not_raised" not in (cut.get("lists") or ()) else (
            f"{count} difference{'s' if count != 1 else ''} in the activations {'were' if count != 1 else 'was'} seen"
            f" and not raised, from step {span.get('first')} to {span.get('last')}; the list of them was cut to keep"
            " the result within its size")
    said = []
    for entry in held:
        group = ", ".join(str(rank) for rank in entry.get("group") or ())
        why = "; ".join(f"rank {row.get('rank')}'s {row.get('column')} could not be read at step {row.get('step')}"
                        for row in (entry.get("not_read") or ())[:3] if isinstance(row, Mapping))
        said.append(f"a difference in the activations of ranks {group} was seen at step {entry.get('step')} and not"
                    f" raised, because {why or 'a row its comparison reads could not be read'}")
    head = "" if count == 1 else (f"{count} differences in the activations were seen and not raised, from step"
                                  f" {span.get('first')} to {span.get('last')}; the first {len(held)}: ")
    return head + "; ".join(said)
