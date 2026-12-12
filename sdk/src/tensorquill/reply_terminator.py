"""The rule of `reply_terminator_masked` (row 29's second half, Dec 12, 2026): a reply whose content was trained ended on
a declared terminator that was not a loss target, so the model is not trained to stop.

It reads each step record's `data["reply_endings"]` block, which `reply_endings.ReplyEndings` makes when it is given to
the capture (opt-in), and nothing else. The step is the optimizer step the microbatches were drawn for, so a
terminator masked in any microbatch of an accumulated step is that step's, and the microbatch is named.

- Under the declared policy `require` (`ReplyEndings(..., require=True)`), the first step with a masked terminator is
  the incident, an invariant, with the counts that step had (masked, eligible as the denominator, supervised), the
  first microbatch, the rank, the attempt, the policy, its `source` (`data.reply_endings`) and a `reason`; later
  affected steps extend it (`through_step`,
  `steps_affected`, `total_masked` and `total_eligible` over the affected steps).
- Under `observe` (no policy declared) a masked terminator is an observation: the `not_checked` entry
  `reply_terminator_policy` says how many and from which step, and the kind reads `unavailable`, since whether the
  terminator was meant to be trained was not said.
- Microbatches noted without a count, or whose count could not be read, are the entry `reply_endings_unread`; steps
  that counted replies but none that could be judged (all truncated, missing, padded, unknown, excluded or in an
  empty microbatch) are the entry `reply_endings_eligible`. Each makes the kind `unavailable`, never clean.
- A microbatch with no supervised target is `loss_mask_empty`'s: its replies are counted as `empty_batch`, never as
  masked, so one fault has one headline.

Imports nothing beyond the standard library, so every reader (the judge, the MCP server) can run it without torch.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

KIND = "reply_terminator_masked"
POLICY_CHECK = "reply_terminator_policy"
UNREAD_CHECK = "reply_endings_unread"
ELIGIBLE_CHECK = "reply_endings_eligible"
CHECKS = (POLICY_CHECK, UNREAD_CHECK, ELIGIBLE_CHECK)
COUNT_FIELDS = (
    "replies", "eligible", "supervised", "masked", "excluded", "empty_batch", "truncated", "missing", "pad_only",
    "unknown", "rows_without_reply",
)
NOT_JUDGED = ("truncated", "missing", "pad_only", "unknown", "excluded", "empty_batch", "rows_without_reply")
MAX_MICROBATCHES = 16
_SAID = ("boundary", "mask_key", "shift", "ignore_index")


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def reply_block(data: Any) -> Mapping[str, Any] | None:
    """A step's `data["reply_endings"]`, or None."""
    block = data.get("reply_endings") if isinstance(data, Mapping) else None
    return block if isinstance(block, Mapping) else None


def has_reply_endings(data: Any) -> bool:
    """Whether a step record's `data` carries readable reply-ending counts for at least one microbatch."""
    block = reply_block(data)
    if block is None:
        return False
    counted = _count(block.get("counted"))
    return bool(counted) and all(_count(block.get(field)) is not None for field in COUNT_FIELDS)


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


class ReplyTerminatorMasked:
    """`reply_terminator_masked`'s running state, fed step records in order (`RankJudge` keeps one)."""

    __slots__ = ("found", "observed", "unread", "totals", "steps")

    def __init__(self) -> None:
        self.found: dict[str, Any] | None = None
        self.observed: dict[str, Any] | None = None
        self.unread: dict[str, Any] | None = None
        self.totals = dict.fromkeys(COUNT_FIELDS, 0)
        self.steps = 0

    def _not_read(self, step: int, batches: int, reason: str | None) -> None:
        if self.unread is None:
            self.unread = {"check": UNREAD_CHECK, "kinds": [KIND], "unread_batches": 0, "steps": 0,
                           "first_step": step, "last_step": step, "first_reason": reason}
        entry = self.unread
        entry["unread_batches"] += batches
        entry["steps"] += 1
        entry["last_step"] = step
        if entry["first_reason"] is None:
            entry["first_reason"] = reason

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "ReplyTerminatorMasked":
        for record in records:
            data = record.get("data")
            block = reply_block(data)
            if block is None:
                continue
            step = int(record["step"])
            counted = _count(block.get("counted"))
            counts = {field: _count(block.get(field)) for field in COUNT_FIELDS}
            batches = _count(data.get("batches")) if isinstance(data, Mapping) else None
            if counted is None or any(value is None for value in counts.values()):
                self._not_read(step, max(batches or 0, 1), "the record's reply_endings block could not be read")
                continue
            unread = _count(block.get("unread")) or 0
            uncounted = max(0, (batches or 0) - counted - unread)
            if unread + uncounted > 0:
                said = block.get("unread_reason")
                reason = said if isinstance(said, str) and said else (
                    "noted with no reply_endings count" if uncounted else None)
                self._not_read(step, unread + uncounted, reason)
            if counted == 0:
                continue
            self.steps += 1
            for field in COUNT_FIELDS:
                self.totals[field] += counts[field] or 0
            masked = counts["masked"] or 0
            if masked == 0:
                continue
            if block.get("policy") == "require":
                self._violation(record, block, counts, step)
            else:
                self._observation(block, counts, step)
        return self

    def _violation(self, record: Mapping[str, Any], block: Mapping[str, Any], counts: Mapping[str, Any],
                   step: int) -> None:
        if self.found is not None:
            found = self.found
            found["through_step"] = step
            found["steps_affected"] += 1
            found["total_masked"] += counts["masked"]
            found["total_eligible"] += counts["eligible"]
            return
        incident: dict[str, Any] = {"kind": KIND, "step": step, "through_step": step, "steps_affected": 1}
        rank = record.get("rank")
        if isinstance(rank, int) and not isinstance(rank, bool):
            incident["rank"] = rank
        attempt = record.get("attempt")
        if isinstance(attempt, int) and not isinstance(attempt, bool):
            incident["attempt"] = attempt
        incident["masked"] = counts["masked"]
        incident["eligible"] = counts["eligible"]
        incident["supervised"] = counts["supervised"]
        first = _count(block.get("first_masked_mb"))
        if first is not None:
            incident["first_microbatch"] = first
        listed = block.get("masked_mbs")
        if isinstance(listed, list):
            kept = [mb for mb in listed if _count(mb) is not None][:MAX_MICROBATCHES]
            if kept:
                incident["microbatches"] = kept
        incident["policy"] = "require"
        for key in _SAID:
            value = block.get(key)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                incident[key] = value
        terms = block.get("terminators")
        if isinstance(terms, list):
            incident["terminators"] = [t for t in terms if _count(t) is not None][:16]
        incident["total_masked"] = counts["masked"]
        incident["total_eligible"] = counts["eligible"]
        incident["source"] = "data.reply_endings"
        where = f" (microbatch {first})" if first is not None else ""
        incident["reason"] = (
            f"{counts['masked']} of {counts['eligible']} replies with trained content at step {step}{where} ended on a "
            f"declared terminator that was not a loss target at the position the loss uses (shift "
            f"{incident.get('shift', 'unknown')}, boundary {incident.get('boundary', 'unknown')}), under the declared "
            "policy require")
        self.found = incident

    def _observation(self, block: Mapping[str, Any], counts: Mapping[str, Any], step: int) -> None:
        if self.observed is None:
            self.observed = {"check": POLICY_CHECK, "kinds": [KIND], "first_step": step, "last_step": step, "steps": 0,
                             "masked": 0, "eligible": 0}
            first = _count(block.get("first_masked_mb"))
            if first is not None:
                self.observed["first_microbatch"] = first
        entry = self.observed
        entry["last_step"] = step
        entry["steps"] += 1
        entry["masked"] += counts["masked"]
        entry["eligible"] += counts["eligible"]

    def result(self) -> dict[str, Any] | None:
        return copy.deepcopy(self.found) if self.found is not None else None

    def not_checked_entries(self) -> list[dict[str, Any]]:
        """The `not_checked` entries that make the kind `unavailable`, in a fixed order: the observation made without
        a policy, the microbatches not read, and steps with no reply that could be judged."""
        out: list[dict[str, Any]] = []
        if self.observed is not None:
            entry = dict(self.observed)
            entry["reason"] = (
                f"{entry['masked']} of {entry['eligible']} judged replies on {_plural(entry['steps'], 'step')} from "
                f"step {entry['first_step']} ended on a declared terminator that was not a loss target, and no "
                "policy says it must be one (ReplyEndings(..., require=True)), so this is an observation, not a "
                "judged incident")
            out.append(entry)
        if self.unread is not None:
            entry = {k: v for k, v in self.unread.items() if k != "first_reason"}
            why = self.unread["first_reason"]
            entry["reason"] = (
                f"{_plural(entry['unread_batches'], 'microbatch', 'microbatches')} on {_plural(entry['steps'], 'step')} "
                f"from step {entry['first_step']} had no reply-ending count"
                + (f" (the first: {why})" if why else "") + ", so their replies were not checked")
            out.append(entry)
        if self.steps > 0 and self.totals["eligible"] == 0:
            entry = {"check": ELIGIBLE_CHECK, "kinds": [KIND], "steps": self.steps, "replies": self.totals["replies"]}
            for field in NOT_JUDGED:
                entry[field] = self.totals[field]
            said = ", ".join(f"{field} {self.totals[field]}" for field in NOT_JUDGED if self.totals[field])
            entry["reason"] = (
                f"no reply ending could be judged on {_plural(self.steps, 'step')} ({said or 'no reply found'}): a "
                "reply is judged only when it ends on a declared terminator that has a target and its content is "
                "trained")
            out.append(entry)
        return out
