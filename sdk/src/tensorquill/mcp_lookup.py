"""The lookup id of an incident (`lookup_id`, `lookup_ids`): the id the trigger hands a woken agent as `mcp_id`, which
names whose incident it is, and how `get_incident` finds the incident such an id names (`_parse_lookup`,
`_looked_up`), a stall's by its episode in the trigger's state file (`_stall_of_episode`). The comment above
`_STALL_KINDS` says what the id is.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here. `trigger` imports `lookup_ids`
through `mcp_server`.

Imports: the standard library and, of the package, `evidence`, `jsontext`, `mcp_source` and `mcp_render`, and
`trigger` inside `_stall_of_episode`. It must not import `mcp_server` or a module of tools, which import it.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .jsontext import loads as _json_loads
from .evidence import ALL_RANKS_VIEW
from .mcp_source import ToolError, _ranges
from .mcp_render import _entries


# The lookup id (wave AH, P5-1, Nov 22, 2026): what the trigger hands a woken agent as `mcp_id`,
# beside its delivery id. `<run_id>/<ranks>/<kind>@<step>`, with `#2` onwards for the second
# incident of that kind and step ON THOSE RANKS, where `<ranks>` is `rank0`, `ranks0-3,7` or `run`.
# Unlike a list id (`<kind>@<step>`, numbered over the whole view), it says whose incident it is,
# so it finds the same incident whether the server was started on the run folder, a `rank=<n>`
# folder, a capture or an evidence file, and whether the watcher looked at one rank or all of
# them. A list id never holds a `/`, so the two forms cannot be mistaken for each other.
#
# A stall's lookup id (`job_stalled`, `rank_silent`) is of its episode instead: the trigger's
# delivery id in this form, with `~2` onwards for a later episode fired at the same kind and step.
# It is resolved only against the trigger's state file (`_stall_of_episode`).


_STALL_KINDS = ("job_stalled", "rank_silent")  # read from the server's status: one at a time for a run


def _base_id(kind: Any, step: Any) -> str:
    return f"{kind}@{step}" if isinstance(step, int) and not isinstance(step, bool) else str(kind)


def lookup_id(run_id: Any, ranks: Iterable[Any], kind: Any, step: Any, nth: int = 1) -> str:
    """The lookup id of the `nth` incident of `kind` at `step` on `ranks` of `run_id` (see above)."""
    numbers = sorted({r for r in ranks if isinstance(r, int) and not isinstance(r, bool)})
    who = f"rank{'s' if len(numbers) != 1 else ''}{_ranges(numbers).replace(' ', '')}" if numbers else "run"
    return f"{run_id}/{who}/{_base_id(kind, step)}" + (f"#{nth}" if nth > 1 else "")


def _parse_lookup(wanted: str) -> dict[str, Any] | None:
    """A lookup id's parts, read from the right (a run id may hold a `/`); None for anything else,
    a list id among them."""
    head, slash, last = wanted.rpartition("/")
    run, slash2, who = head.rpartition("/")
    if not slash or not slash2 or not run or not last:
        return None
    if who == "run":
        ranks: list[int] = []
    else:
        spans = who[5:] if who.startswith("ranks") else who[4:] if who.startswith("rank") else ""
        ranks = []
        for span in spans.split(","):
            first, dash, end = span.partition("-")
            if not first.isdecimal() or (dash and not end.isdecimal()) or (dash and int(end) < int(first)):
                return None
            if len(ranks) + int(end or first) - int(first) > 1_000_000:  # the whole id's ranks, not each span's
                return None
            ranks.extend(range(int(first), int(end or first) + 1))
    last, tilde, episode = last.partition("~")
    if tilde and (not episode.isdecimal() or int(episode) < 1):
        return None
    base, hash_, number = last.partition("#")
    if hash_ and (not number.isdecimal() or int(number) < 1 or tilde):
        return None
    kind, at, step = base.partition("@")
    if not kind or (at and not step.isdecimal()):
        return None
    return {"run": run, "who": who, "ranks": ranks, "kind": kind, "step": int(step) if at else None,
            "nth": int(number) if hash_ else 1, "episode": int(episode) if tilde else 1}


def lookup_candidates(opened: Mapping[str, Any], kind: Any, step: Any, ranks: Iterable[Any]) -> list[dict[str, Any]]:
    """The entries a lookup id can mean, in the list's order: of that kind at that step (None: an
    incident with no whole-number step), and, in the all-ranks view, a group that holds every one
    of `ranks` or an incident of the run as a whole. One rank's evidence is of its own rank: the
    caller sees that it is the right one. The trigger numbers its lookup ids with this same list."""
    wanted = {r for r in ranks if isinstance(r, int) and not isinstance(r, bool)}
    found = []
    for entry in _entries(opened):
        incident = entry["incident"]
        at = incident.get("step")
        at = at if isinstance(at, int) and not isinstance(at, bool) else None
        if incident.get("kind") != kind or at != step:
            continue
        group = entry.get("group")
        if group is not None and not wanted <= set(group.get("ranks") or ()):
            continue
        found.append(entry)
    return found


def lookup_ids(evidence: Mapping[str, Any], run_id: Any, units: Iterable[tuple[Mapping[str, Any], Iterable[Any]]]) -> list[str]:
    """The lookup id of each `(incident, ranks)` of `evidence` (the trigger's units, at the look
    they were read in): the incident's place among the candidates for its ranks."""
    opened = {"shape": "all_ranks" if evidence.get("view") == ALL_RANKS_VIEW else "rank", "evidence": evidence}
    out = []
    for incident, ranks in units:
        ranks = list(ranks)
        step = incident.get("step")
        step = step if isinstance(step, int) and not isinstance(step, bool) else None
        candidates = lookup_candidates(opened, incident.get("kind"), step, ranks)
        nth = next((n for n, entry in enumerate(candidates, 1) if entry["incident"] is incident), 1)
        out.append(lookup_id(run_id, ranks, incident.get("kind"), step, nth))
    return out


def _looked_up(source: "Source", wanted: str, lookup: Mapping[str, Any], rank: int | None) -> tuple[dict[str, Any], dict[str, Any], int | None]:
    """The source opened for a lookup id, the entry it names there, and the rank to read series
    of. Refused by name when the id is of another run, of a rank this evidence is not of, or of
    an incident that is not listed (any more)."""
    ranks = lookup["ranks"]
    opened = source.open(rank)
    own = opened["source"].get("rank")
    if opened["shape"] == "rank" and rank is None and ranks and isinstance(own, int) and own not in ranks:
        opened = source.open(ranks[0])  # a capture of several ranks; an evidence file of another rank says so
        own = opened["source"].get("rank")
    run = opened["source"].get("run_id")
    if run is not None and str(run) != lookup["run"]:
        raise ToolError(
            f"{wanted!r} is an incident of the run {lookup['run']!r}, and this server was started on the run"
            f" {str(run)!r} ({opened['source'].get('path')}). Start a server on that run's capture, evidence file or"
            " run folder to look it up."
        )
    if opened["shape"] == "rank" and ranks and isinstance(own, int) and own not in ranks:
        raise ToolError(f"{wanted!r} is an incident of rank {_ranges(ranks)}; this answer would be rank {own}'s evidence,"
                        " which says nothing about it.")
    if lookup["kind"] in _STALL_KINDS:
        return opened, _stall_of_episode(source, opened, wanted, lookup), rank
    candidates = lookup_candidates(opened, lookup["kind"], lookup["step"], ranks)
    if len(candidates) < lookup["nth"]:
        entries = _entries(opened)
        known = ", ".join(e["id"] for e in entries[:20]) or "none"
        more = f" and {len(entries) - 20} more" if len(entries) > 20 else ""
        who = f"rank{'s' if len(ranks) != 1 else ''} {_ranges(ranks)}" if ranks else "the run"
        raise ToolError(
            f"no incident matches {wanted!r}: {_base_id(lookup['kind'], lookup['step'])} is listed"
            f" {len(candidates)} time{'s' if len(candidates) != 1 else ''} for {who} here. The incidents here are:"
            f" {known}{more}. Call list_incidents for the current list."
        )
    if rank is None and len(ranks) == 1:
        rank = ranks[0]
    return opened, candidates[lookup["nth"] - 1], rank


class _NotIdentifiable(Exception):
    """A stall's lookup id whose episode cannot be shown to be the one of the stall listed now."""

    def __init__(self, reason: str, current: Mapping[str, Any] | None) -> None:
        super().__init__(reason)
        self.reason, self.current = reason, current


def _stall_of_episode(source: "Source", opened: Mapping[str, Any], wanted: str, lookup: Mapping[str, Any]) -> dict[str, Any]:
    """The entry of the stall listed now, when it is established to be of the episode `wanted`
    fired for; `_NotIdentifiable` otherwise.

    A stall's kind and step change inside one episode, and a later stall of the run, or the job
    started again, can read exactly as an earlier one did (the same kind, rank and step). So
    nothing in the incident says which episode it is of: only the trigger's state file does, beside
    the evidence file the watcher writes. Established means all of: this server reads that evidence
    file; its state file lists, as this run's open episode, the firing the id names (its delivery
    id), kept with its baseline; the run lists exactly one stall; and that stall does not end the episode
    by the trigger's own rule (`trigger.episode_ended_by`: no step beyond where it stopped, no new
    attempt). The last holds even in the moment between the watcher writing a new stall and the
    trigger looking at it, when the state file still names the earlier episode."""
    from .trigger import episode_ended_by, state_path_handed

    stalls = [e for e in _entries(opened) if e["incident"].get("kind") in _STALL_KINDS]
    current = stalls[0] if len(stalls) == 1 else None

    def no(reason: str) -> _NotIdentifiable:
        return _NotIdentifiable(reason, current)

    if not stalls:
        raise no("the run lists no stall now: the one this id fired for is over, or is not listed at the moment (as in the"
                 " window after a server restart)")
    if current is None:
        raise no(f"the evidence lists {len(stalls)} stalls, so none can be taken for the one this id fired for")
    kind, where, _ = source.locate()
    if kind != "evidence":
        raise no(f"this server was started on {where}, which has no trigger state beside it. Which stall episode is open is"
                 " kept only beside the evidence file the trigger named (`TENSORQUILL_EVIDENCE`, `evidence` in its document):"
                 " start the server on that file to look a stall up by the id the trigger gave")
    state_path = state_path_handed(where)  # the one the trigger keeps, for any output name (wave AP, AO-06)
    try:
        state = _json_loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise no(f"the trigger's state file {state_path} is missing or cannot be read, so nothing says which stall episode"
                 " is open. It is kept beside the evidence file the trigger named (`TENSORQUILL_EVIDENCE`): start the"
                 " server on that file") from None
    step = lookup["step"]
    delivery = f"{lookup['run']}/{lookup['who']}/{lookup['kind']}/{step}" + (f"/{lookup['episode']}" if lookup["episode"] > 1 else "")
    episodes = state.get("episodes") if isinstance(state, dict) else None
    episode = episodes.get(lookup["run"]) if isinstance(episodes, dict) else None
    if not isinstance(episode, dict):
        raise no("the trigger's state lists no open stall episode for this run: the one this id fired for is over")
    if episode.get("delivery") != delivery:
        raise no("the stall episode this id fired for is over: the trigger's state shows another episode open for this run"
                 f" ({episode.get('delivery')})")
    if not isinstance(episode.get("ranks"), dict):
        raise no("the trigger's state does not hold what this episode was stopped at when it fired, so the stall listed"
                 " now cannot be shown to be the same one")
    ended = episode_ended_by(episode, current["incident"])
    if ended is not None:
        raise no("the stall listed now is not the one this id fired for: it shows "
                 + ("a new attempt of the job" if ended == "attempt" else "a step stored beyond where that one stopped")
                 + " since")
    asked = _base_id(lookup["kind"], step)
    return {**current, "looked_up_as": asked} if current["id"] != asked else dict(current)


def _delivery_id_hint(wanted: str) -> str:
    """For an id shaped as the trigger's delivery id (`<run_id>/<ranks>/<kind>/<step>`): what to pass instead."""
    parts = wanted.split("/")
    if len(parts) >= 4 and parts[-1].isdecimal() and len(parts) >= 5 and parts[-2].isdecimal():
        parts = parts[:-1]  # a later stall episode at the same step: `/<n>` after the step
    if len(parts) < 4 or not (parts[-3] == "run" or parts[-3].startswith("rank")):
        return ""
    made = "/".join(parts[:-2]) + f"/{parts[-2]}@{parts[-1]}" if parts[-1].isdecimal() else "/".join(parts[:-1])
    return (f" {wanted!r} looks like the trigger's delivery id (`id`, `TENSORQUILL_INCIDENT_ID`), which is not a lookup"
            f" id. Pass the `mcp_id` the trigger gave beside it (`TENSORQUILL_INCIDENT_MCP_ID`): most likely {made!r}.")
