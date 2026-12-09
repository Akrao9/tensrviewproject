"""One rank's evidence: `RankJudge`, the one code path for every rule (`feed`, `feed_all`, `evidence`),
and `build_evidence`, which feeds it a source's records; with the writers block and the run's end
(`with_writers`, `with_run_end`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`, `evidence_records`, `evidence_moe`, `evidence_steps`, `evidence_gradients`,
`evidence_activations`, `evidence_trends`, `evidence_weights`, `evidence_liveness`, `evidence_thresholds`,
`evidence_checks`, `evidence_status`, `evidence_replica`. It must not import `evidence`, nor a module after it in
the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
import inspect
import math
from array import array
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import manifest as _manifest
from .flight import COLUMNS_NOT_READ, ColumnsNotRead
from .identity import check as check_identity, in_list, is_scalar_record
from .sink import is_records_path, read_end_marker, writers_block
from .data_checks import DataStalled, EpochOrder, LossMaskEmpty, ResumeState, resume_state_result
from .evidence_system import SystemIncidents, _LatestMemory, _number as _finite
from .evidence_common import (
    DRIFT_TOLERANCE, OVERLOAD_THRESHOLD, STARVE_RATIO, STARVE_WINDOW, UPDATE_WINDOW, _ScalarContext, _carried,
    _gradient_key, _held_spread_table,
)
from .evidence_kinds import INCIDENT_CLASSES, with_classes
from .evidence_records import (
    _Superseded, _load_counted, _run_of, _whole_attempt, check_one_run, in_attempt_order, set_apart_scalars,
)
from .evidence_moe import (
    _LastTopK, _MoeSamples, _MoeSource, _NegativeCounts, _RouterStarts, _RoutersRead, _RoutingEntropy, _Said,
    _StarvedFirsts, _StarvedMarks, _entropy_refusals, _name_starting_state, _router_sizes, _top_k_at_end,
    refused_routers_entry, routers_not_read_entry,
)
from .evidence_steps import (
    _LossScale, _NonFinite, _RepeatedSteps, _ResumeLr, _SkippedUpdates, _lr_values, resume_lr_incident,
)
from .evidence_gradients import (
    _GradSpikes, _UpdateSpikes, grads_not_read_entry, name_gradients_not_judged, update_not_read_entry,
    update_spike_not_checked,
)
from .evidence_activations import (
    _ActivationAnomalies, _AttentionAnomalies, layers_not_read_entry, name_modules_not_judged,
)
from .evidence_trends import _Measurements
from .evidence_weights import BELOW_PRECISION_SHOWN, _StalledWeights
from .evidence_liveness import _check_other_sources, detect_watchdog_incidents
from .evidence_thresholds import _off_default, check_thresholds
from .evidence_checks import (
    _ColumnsUnread, _InputCounts, _RowsUnread, _unavailable, checked_where_reported, checkpoint_tensors_block,
    kind_checks, other_kind_checks,
)
from .evidence_status import (
    RUN_STATES, _clock_said, _ended_stop, _per_rank_run_state, _reason, _status_age, _watchdog_beside, read_watchdog,
    run_state,
)
from .evidence_replica import (
    _ReplicaDrift, _ReplicaObservations, _observation, _replica_incident, _replica_object, replica_kind_check,
)


START_OVER = "start_over"


def _arrival_mark(record: Mapping[str, Any]) -> int:
    """Whether a record holds a replica observation (1), a gathered spread the column holds (2) and the store's
    mark of a column not read (4): the values of a record that `feed_all`'s first reading judges for good
    (`_ReplicaObservations`, `_ColumnsUnread`), besides its step, attempt, rank and run ID."""
    return ((_observation(record) is not None) | ((_held_spread_table(record) is not None) << 1)
            | (isinstance(record.get(COLUMNS_NOT_READ), ColumnsNotRead) << 2))


def _whole_run_fact(record: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a record says of the whole-run facts (`_router_sizes`, `_gradient_key`): its routers
    with their sizes, in its order, and whether its `clip_grad_norm` holds a value."""
    moe = record.get("moe")
    sizes = tuple(_router_sizes([record]).items()) if isinstance(moe, Mapping) else ()
    return sizes, _carried(record.get("clip_grad_norm")), tuple(sorted(_entropy_refusals([record]), key=repr))


class RankJudge:
    """One rank's detectors, fed that rank's records a batch at a time.

        judge = RankJudge(rank=None, overload_threshold=..., drift_tolerance=..., starve_window=...,
                          starve_ratio=..., update_window=...)
        judge.feed(records)   # "ok", or "start_over"
        judge.evidence()      # build_evidence(every record fed, the same options)

    The options are `build_evidence`'s six detector options and `rank`, refused as it refuses them
    (`check_thresholds`). `build_evidence` itself judges through a judge fed once (lane 1 of the
    one-engine work, Nov 30, 2026), so each rule has one code path.

    **The first feed** that holds a record of the judged rank takes the records as `build_evidence`
    takes them, in the order they were written: any attempts, rows of an attempt that a later one
    replaced, steps in any order. It reads the whole-run facts (each router and its largest size,
    whether the run clips: `_router_sizes`, `_gradient_key`), resolves the attempts
    (`resolve_attempts`), puts the steps in order and feeds the rules.

    **Every later feed** is judged forward only. It answers `"start_over"`, and judges none of
    the records it was handed, when one of them cannot be judged that way:

    - a row of an attempt that is not the newest (a late row of a replaced attempt);
    - a row at or before the newest step judged: a later attempt that replaces steps judged, a row
      that came late, a step written twice;
    - a step that is not an `int` (and so might not keep the rules' order), here or in a feed before;
    - a whole-run fact that changes: a router not seen before or larger than before, or the first
      record that clips (its gradient series is the whole run's).

    A new attempt whose first step is after every step judged continues. After `"start_over"` the
    judge refuses to be fed (`RuntimeError`) and `evidence()` is still the evidence of the records
    it judged; `why` says what was refused. The caller makes a new judge and gives it the rank's
    records **from the first, in one feed or through `feed_all`**, since a first feed takes any order:
    fed again in pieces from the first, the same row would be refused again (`[step 0, step 1, step 0]`
    fed two and then one). `feed_all` reads them in pieces and holds one piece at a time.

    Records of another rank (with `rank` given, only their ranks are noted, as `ranks_in_source`),
    of several ranks (no `rank`) or of several runs raise the `ValueError` `build_evidence` raises,
    and so does every later call; a record whose identity is not valid raises `MalformedRecordError`,
    named by its place among every record fed.

    **What is kept.** No record. Each rule keeps its running state, as its whole-run function feeds
    it (each such function is its state fed every record): the windows the rules read
    (`SPIKE_WINDOW`, `update_window`, `STARVE_WINDOW`, `ACT_WINDOW`, `ATTN_WINDOW`, `INPUT_WINDOW`,
    `MEMORY_GROWTH_READINGS`, `ORDER_COMPARE`), a few numbers a parameter, module, router or expert,
    and per step only what a rule reads at every point:

    - each record's step and the `scalars` entries a context can name, copied compactly
      (`_ScalarContext`), for the context of an incident dated at any step: 24 bytes a step and 9
      bytes a logged value (measured at 6,500 Granite records with 50 scalars a step, Nov 30, 2026:
      11.0 MB held against 8.1 MB with none, about 9 bytes a scalar a step; it was 39.2 MB against
      6.9 MB when the record's map itself was kept);
    - the total gradient norm of each step, and each attention module's largest logit at each probe
      (`_TrendSeries`, the points of `robust_trend`), with the two thirds of each kept sorted;
    - for each attempt, its steps and how often each was written (`_RepeatedSteps`);
    - the run's history as the resume rules read it: each step's learning rate, batch hash and loss
      scale, and the checkpoint saves (`_ResumeLr`, `data_checks.ResumeState`);
    - each attention probe's step (`_AttentionAnomalies`), and each replica observation or gathered
      spread (`_ReplicaObservations`), on the steps that have one;
    - the MoE samples, one a router and step (`_MoeSamples`): the evidence's `samples`. With
      `samples=False` they are made and judged and not kept, and the evidence's `samples` is empty:
      the one way its evidence differs from `build_evidence`'s, for a judge that writes a server's
      report, which carries none (the server's detectors keep none either).

    Measured on an Apple M1 Pro (16 GB, Python 3.12.3, load average 4 to 7 from other work), Nov 30,
    2026, on `v1-gpu-ec089de/granite-collapse/granite-full.jsonl` (650 records of 24 routers, about
    27 kB each) repeated with its steps renumbered and fed 650 at a time: feeding 650 more records
    took 1.28, 1.14 and 1.14 ms a record after 650, 6,500 and 65,000 records (1.17, 1.19 and 1.22
    with `samples=False`; the whole-run Python judgment was about 1.1 ms a record). `evidence()` after
    it took 1.5, 4.4 and 27 ms, and 1.1, 1.6 and 6.6 ms with `samples=False`: the rest is the copy of
    the samples list handed out. What still grows without samples is `_TrendSeries`: inserting a point
    into a sorted third moves the entries after it (`bisect.insort`, a memory move linear in the
    history, at C speed). The judge held 3.6, 7.7 and 44.6 MB besides its samples (`tracemalloc`,
    about 0.6 kB a record); the samples took 18, 200 and 2,013 MB.

    A look costs what was fed since the last look: each trend takes its new points into its sorted
    thirds when it is next asked for (`_TrendSeries.trend`), one at a time while they are at most 400
    and at most an eighth of the series, else by sorting the two thirds again, near where the two
    cost the same (the comment there has the figures). 64,350 points taken in one at a time made a
    look take 643 ms (the lane's reviewer, Nov 30, 2026); sorted again, a series of 65,000 random
    points takes 4.4 ms (M1 Pro, Nov 30, 2026).

    **`feed_all`** judges a rank read twice chunk by chunk, as one feed of every record would, and
    holds one chunk of records at a time: for the judge worker, after "start_over" or at its start.
    Measured with `tracemalloc`, `samples=False`, the Granite records read from their JSON text a
    chunk of 650 at a time (M1 Pro, Nov 30, 2026): one feed of all 6,500 records peaked at 644 MB
    (about 99 kB a record read, so about 6.4 GB at 65,000, not run), `feed_all` at 139 MB with
    6,500 and 177 MB with 65,000, holding 8.7 and 45.6 MB after; it took 58 s against 51 s at 6,500
    (both under `tracemalloc`), its chunks read twice. `build_evidence`'s own path, one feed, runs
    the same passes over the records in hand, with no comparison of a second reading: 1.005 times the
    base's time at 650 records and 0.986 at 6,500 (median of 9 and 5 runs, load average 3.5 to 4.6
    from other work, Nov 30, 2026).

    **An error.** Any exception out of `feed` or `feed_all` (a malformed record, records of several
    ranks or runs, a rule that raised, chunks that changed between their readings) stops the judge
    for good: the rules' states may hold part of that feed, so every later `feed`, `feed_all` and
    `evidence` raises that first error, and the caller makes a new judge. An error while the evidence
    is built (`evidence`, or `build_evidence` and the watcher on a judge they hold; any
    `BaseException`, a `KeyboardInterrupt` too, wherever it lands) changes no rule state and does not
    stop the judge: it is raised at that look and the next look builds again, with no rebuild of the
    rank. What the builders keep between looks is dropped when such an error cuts them short, and
    worked out again at the next look from the numbers the judge keeps per step: a trend's sorted
    thirds (marked unfinished before they are touched, sorted again from the series' points at the
    next call, about 4 ms at 65,000 points), the replica comparison and the repeated steps (each
    stored in one statement once made, else made again from what is kept: the cost of a look that
    makes them). The rest of a look's work is made again at every look anyway. The samples `evidence` hands out are the judge's own list (`_MoeSamples`): a
    reader must not change them in place.
    """

    def __init__(
        self,
        *,
        rank: int | None = None,
        overload_threshold: float = OVERLOAD_THRESHOLD,
        drift_tolerance: float = DRIFT_TOLERANCE,
        starve_window: int = STARVE_WINDOW,
        starve_ratio: float = STARVE_RATIO,
        update_window: int = UPDATE_WINDOW,
        samples: bool = True,
        below_precision: str = BELOW_PRECISION_SHOWN,
    ) -> None:
        check_thresholds(overload_threshold=overload_threshold, drift_tolerance=drift_tolerance,
                         starve_window=starve_window, starve_ratio=starve_ratio,
                         update_window=update_window, below_precision=below_precision, none_given=True)
        self.rank = rank
        self.keep_samples = samples
        self.options: dict[str, Any] = {
            "overload_threshold": overload_threshold, "drift_tolerance": drift_tolerance,
            "starve_window": starve_window, "starve_ratio": starve_ratio,
            "update_window": update_window, "below_precision": below_precision,
        }
        self.state = "ok"
        self.why: str | None = None  # what a "start_over" refused
        self.handed: list[dict[str, Any]] | None = None  # the last `samples` list given out
        self._error: BaseException | None = None
        self._given = 0  # records handed to `feed`, for the place a malformed one is named by
        self._held: set[int] = set()  # every rank of the training records handed (`ranks_in_source`)
        self._ranks: set[int] = set()  # the ranks judged: one at most
        self._runs: set[Any] = set()  # the runs of the training records judged
        self._scalar_runs: dict[Any, set[Any]] = {}  # the runs of the scalar-only records, by rank
        self._started = False

    # --- feeding ---------------------------------------------------------------------------

    def feed(self, records: Iterable[Mapping[str, Any]]) -> str:
        """Judges `records`, the next records of the rank in the order they were written: "ok", or
        "start_over" when they cannot be judged forward (the class docstring)."""
        self._refuse()
        try:
            held, ranks, runs = set(self._held), set(self._ranks), set(self._runs)
            given: list[dict[str, Any]] = []
            for item in records:
                check_identity(item, in_list(self._given))
                self._given += 1
                given.append(dict(item))
            training = self._own(given, held, ranks, runs)
            self._check_ranks(ranks, runs)
            state = self._take(training)
            if state == "ok":
                self._ranks, self._runs, self._held = ranks, runs, held
            return state
        except BaseException as error:
            self._stop(error)
            raise

    def feed_all(self, chunks: Callable[[], Iterable[Iterable[Mapping[str, Any]]]]) -> str:
        """Judges every record of the rank, read chunk by chunk, as one `feed` of all of them judges
        them (and so as `build_evidence` does), without holding them all: `chunks` is a function of no
        argument that gives a new iterator of the same lists of records, in the order they were
        written, each time it is called (a caller reads the store's parts again). Only a judge fed
        nothing takes it; it answers "ok", and `feed` goes on forward from there.

        It reads the chunks at least twice (`_passes`): once to check them and resolve the attempts,
        keeping per record of the rank its step, its attempt and the number of its whole-run facts (24
        bytes a record, and each distinct set of routers with their sizes once), and once to judge
        them. `chunks` is called once more for each attempt instead of once when an attempt's records
        do not come together (a late row of an attempt after a later one began): 1 + the number of
        attempts calls then (10 on the reviewer's mutation lists). An attempt whose own steps go back
        is held whole while it is judged. A store's parts, read attempt by attempt, give neither case.

        Held at any time: the 24 bytes a record (and a byte, `_arrival_mark`), and references to the
        records of the chunk being read. Neither reading copies the records it judges and lets go: what
        a rule keeps of one it copies itself, and no rule changes a record. What is held across a chunk
        boundary is `feed_all`'s own deep copy: the last row of the step being read (the resume rules
        read a step's last row once the next step shows), and, on the rare reading of an attempt whose
        own steps go back, every record of that attempt (a deep copy each). So when the caller makes a
        chunk, none of the records it gave before is held (counted with weak references,
        `test_feed_all_holds_no_record_of_the_caller_s_across_a_chunk`): one record of `feed_all`'s
        own is, and the caller may clear, refill or change its maps for the next chunk. That copy costs:
        chunks of 1 took about 25% longer than chunks of 650 at 6,500 Granite records (10.1 s against
        8.1 s, the lane's reviewer, Nov 30, 2026), one deep copy a chunk. Not protected: records inside
        one chunk that share a nested object the caller overwrites while it is still giving that chunk;
        only reuse across chunks is.

        The second reading is compared with the first, place by place: the number of records of the
        rank, each one's step, attempt, rank and run ID, its routers with their sizes and whether it
        clips (the whole-run facts), whether it holds a replica observation and a gathered spread, and
        each record's identity check (`check_identity`) again. Any difference raises `RuntimeError`
        (an identity error raises `MalformedRecordError`) and stops the judge. The first reading has
        judged for good what the states of every attempt read: each record's step, attempt, rank and
        run ID (superseded rows, repeated steps) and the contents of its replica observation and
        gathered spread (the replica comparison). Every other value, and the gathered spreads again
        for `replica_drift`, is judged from the second reading: a second reading that keeps what is
        compared and changes the contents of an observation or a spread is not refused: it is judged with
        the first reading's for the replica comparison and the second's for the rest."""
        self._refuse()
        if self._given or self._started or self.state != "ok":
            raise RuntimeError("feed_all judges a rank from its first record: this RankJudge was fed before")
        try:
            self._passes(self._checked(chunks()), lambda: self._again(chunks()), verify=True)
            return "ok"
        except BaseException as error:
            self._stop(error)
            raise

    def _checked(self, chunks: Iterable[Iterable[Mapping[str, Any]]]) -> Iterable[list[dict[str, Any]]]:
        """`feed_all`'s first reading: each chunk checked as `feed` checks it, its training records of
        the rank given on (the caller's own maps: this reading keeps none of them, and the rules
        change none); the ranks and runs are checked once every chunk was read, as one feed checks
        them, before anything is judged in the second reading."""
        held, ranks, runs = set(self._held), set(self._ranks), set(self._runs)
        for chunk in chunks:
            given: list[Any] = []
            for item in chunk:
                check_identity(item, in_list(self._given))
                self._given += 1
                given.append(item)
            training = self._own(given, held, ranks, runs)
            given = chunk = item = None  # type: ignore[assignment]  # let the chunk go before the next is read
            if training:
                yield training
            training = None  # type: ignore[assignment]
        self._check_ranks(ranks, runs)
        self._ranks, self._runs, self._held = ranks, runs, held

    def _again(self, chunks: Iterable[Iterable[Mapping[str, Any]]]) -> Iterable[list[dict[str, Any]]]:
        """`feed_all`'s second reading: each chunk's training records of the rank, each record
        checked again (`check_identity`, named by its place among all the records read)."""
        index = 0
        for chunk in chunks:
            given: list[Any] = []
            for item in chunk:
                check_identity(item, in_list(index))
                index += 1
                given.append(item)
            training, _ = set_apart_scalars(given)
            given = chunk = item = None  # type: ignore[assignment]
            if self.rank is not None:
                training = [r for r in training if r.get("rank", 0) == self.rank]
            if training:
                yield training
            training = None  # type: ignore[assignment]

    def _own(self, given: list[dict[str, Any]], held: set[int], ranks: set[int], runs: set[Any]) -> list[dict[str, Any]]:
        """The training records of the judged rank among `given`; the ranks and runs seen are added
        to the sets given, and the runs of the scalar-only records to the judge's own."""
        training, scalar_only = set_apart_scalars(given)
        held.update(int(r.get("rank", 0)) for r in training)
        if self.rank is not None:
            training = [r for r in training if r.get("rank", 0) == self.rank]
            scalar_only = [r for r in scalar_only if r.get("rank", 0) == self.rank]
        ranks.update(int(r.get("rank", 0)) for r in training)
        for record in scalar_only:
            self._scalar_runs.setdefault(record.get("rank", 0), set()).add(_run_of(record))
        runs.update(_run_of(r) for r in training)
        return training

    def _check_ranks(self, ranks: set[int], runs: set[Any]) -> None:
        if len(ranks) > 1:
            raise ValueError(f"these records come from ranks {sorted(ranks)}; pass rank= to read one of them")
        scalar_runs = (set().union(*self._scalar_runs.values()) if not ranks
                       else self._scalar_runs.get(next(iter(ranks)), set()))
        check_one_run([{"run_id": run} for run in runs | scalar_runs])

    def _refuse(self) -> None:
        """Raises the error that stopped this judge, if one did, and refuses a judge that answered
        "start_over"."""
        if self._error is not None:
            raise self._error
        if self.state != "ok":
            raise RuntimeError(
                f"this RankJudge answered \"start_over\" ({self.why}): make a new one and feed it the rank's"
                " records from the first, in one feed or with feed_all")

    def _stop(self, error: BaseException) -> None:
        """Any error out of `feed` or `feed_all` stops the judge for good: the states may hold part of
        a feed, so every later call raises the first error, and the caller starts over."""
        if self._error is None:
            self._error = error

    def _take(self, records: list[dict[str, Any]]) -> str:
        """Judges training records of the one rank and run, checked and copied already."""
        self._refuse()
        try:
            if not records:
                return "ok"
            if not self._started:
                self._started = True
                self._first(records)
                return "ok"
            why = self._refused(records)
            if why is not None:
                self.state, self.why = START_OVER, why
                return START_OVER
            self._append(records)
            return "ok"
        except BaseException as error:
            self._stop(error)
            raise

    def _first(self, every: list[dict[str, Any]]) -> None:
        """The first feed: every record of the rank in hand, judged by the passes `feed_all` makes."""
        self._passes(iter([every]), lambda: iter([every]))

    def _empty(self) -> None:
        """The states of a judge fed no record of its rank."""
        self._router_sizes, self._grad_key, self._attempts = {}, "grad_norm", {}
        self._entropy_dropped = set()
        self._whole_steps, self._last_step, self.run_id = True, None, None
        self._start_states(0)
        self._rule_states()

    def _start_states(self, rank: Any) -> None:
        """The states, before any record. The rule states that read the whole-run facts are made by
        `_rule_states` once the facts are known."""
        options = self.options
        self.superseded = _Superseded()
        self.repeated = _RepeatedSteps()
        self.replica = _ReplicaObservations(options["drift_tolerance"])
        self.observed = False  # whether a record of any attempt holds a replica observation
        self.resume_lr = _ResumeLr(rank)
        self.resume_state = ResumeState(rank)
        self.unread_rows = _RowsUnread()  # every row of every attempt (`_ColumnsUnread`)

    def _rule_states(self) -> None:
        options = self.options
        self.moe = _MoeSamples(dict(self._router_sizes), {}, options["overload_threshold"])
        self.moe.keep = self.keep_samples
        self.starved = _StarvedMarks(options["starve_window"], options["starve_ratio"])
        self.starved_firsts = _StarvedFirsts()
        self.entropy = _RoutingEntropy(self._router_sizes, self._entropy_dropped)
        self.starts = _RouterStarts()
        self.grad = _GradSpikes(self._grad_key)
        self.activation = _ActivationAnomalies()
        self.non_finite = _NonFinite()
        self.inputs = _InputCounts(self._grad_key)
        self.unread_columns = _ColumnsUnread()
        self.said = {field: _Said(field) for field in ("moe_refused", "update_not_read", "grads_not_read",
                                                       "layers_not_read")}
        self.routers_read = _RoutersRead()
        self.negative = _NegativeCounts()
        self.moe_source = _MoeSource()
        self.skipped = _SkippedUpdates()
        self.memory = _LatestMemory()
        self.top_k = _LastTopK()
        self.update = _UpdateSpikes(self._grad_key, options["update_window"])
        self.loss_scale = _LossScale()
        self.stalled = _StalledWeights()
        self.attention = _AttentionAnomalies()
        self.data_stalled = DataStalled()
        self.epoch_order = EpochOrder()
        self.loss_mask_empty = LossMaskEmpty()
        self.system = SystemIncidents()
        self.replica_drift = _ReplicaDrift(options["drift_tolerance"])
        self.replica_records = 0  # records that count with an observation or a gathered spread
        self.measurements = _Measurements(self._grad_key)
        self.scalars = _ScalarContext()
        self.count = 0  # the records that count
        self.max_step = 0  # the largest of their steps, as a whole number
        self.newest_ts: float | None = None
        self.has_scalars = False
        self.step_attempts: dict[Any, None] = {}  # attempts in step order (`newest_attempt`)

    def _passes(self, first: Iterable[list[dict[str, Any]]], again: Any, verify: bool = False) -> None:
        """Judges a rank's training records given twice, chunk by chunk, in the order they were
        written: `first` once, then `again()` (a new iterator of the same chunks) once, or once for
        each attempt when an attempt's records do not come together (`feed_all`).

        The first pass keeps, per record, its step, its attempt (as a number for each attempt) and the
        number of its whole-run facts (the routers it carries with their sizes, and whether it clips;
        each distinct set kept once), in three `array`s of 8 bytes an entry, and feeds the states that
        read every attempt in the order written. From those it resolves the attempts as
        `resolve_attempts` does, and reads the whole-run facts of the records that count, in step
        order, as `_router_sizes` and `_gradient_key` do. The second pass feeds each attempt's records
        in step order to the resume rules (each step once, the last row written for it) and those that
        count to the other rules: in that order the records that count are in step order, since an
        attempt's records that count are all before the next attempt's first step. An attempt whose
        own steps go back is held whole and put in order (a capture never writes one)."""
        steps, attempts, facts = array("q"), array("q"), array("q")
        marks = bytearray()  # what of each record the first reading judged for good (`_arrival_mark`)
        attempt_of: dict[Any, int] = {}  # each attempt, numbered in the order it first appears
        lowest: list[list[Any]] = []  # each attempt's lowest step, its first place, and that record's run ID
        ordered: list[bool] = []  # each attempt's steps never go back
        last_of: list[int] = []
        together = True  # each attempt's records come together
        fact_of: dict[tuple[Any, ...], int] = {}
        whole = True
        rank: Any = None
        started = False
        index = 0
        for chunk in first:
            if not chunk:
                continue
            if not started:
                started = True
                rank = chunk[0].get("rank", 0)
                self._start_states(rank)
            self._feed_arrival(chunk)
            for record in chunk:
                raw = record["step"]
                whole = whole and type(raw) is int
                step = int(raw)
                key = record.get("attempt", 0)
                number = attempt_of.get(key)
                if number is None:
                    number = attempt_of[key] = len(attempt_of)
                    lowest.append([step, index, record.get("run_id")])
                    ordered.append(True)
                    last_of.append(step)
                else:
                    if attempts[-1] != number:
                        together = False
                    if step < last_of[number]:
                        ordered[number] = False
                    if step < lowest[number][0]:
                        lowest[number] = [step, index, record.get("run_id")]
                    last_of[number] = step
                fact = _whole_run_fact(record)
                number_of_fact = fact_of.get(fact)
                if number_of_fact is None:
                    number_of_fact = fact_of[fact] = len(fact_of)
                steps.append(step)
                attempts.append(number)
                facts.append(number_of_fact)
                marks.append(_arrival_mark(record))
                index += 1
            chunk = record = None  # type: ignore[assignment]  # let the chunk go before the next is read
        if not started:
            return
        self._started = True
        # The attempts' cutoffs, as `resolve_attempts` makes them: every record of an attempt at or
        # after a later attempt's first step was rolled back.
        cutoff = [0] * len(lowest)
        cut: float = math.inf
        for number in reversed(range(len(lowest))):
            cutoff[number] = cut
            cut = min(cut, lowest[number][0])
        # The whole-run facts of the records that count, read in step order (`_router_sizes`).
        first_place: dict[int, tuple[int, int]] = {}
        last_step: int | None = None
        for place in range(index):
            step = steps[place]
            if step < cutoff[attempts[place]]:
                known = first_place.get(facts[place])
                if known is None or (step, place) < known:
                    first_place[facts[place]] = (step, place)
                if last_step is None or step > last_step:
                    last_step = step
        by_number = {number: fact for fact, number in fact_of.items()}
        sizes_found: dict[str, int] = {}
        clips = False
        refusals: set[tuple[Any, str]] = set()
        for number in sorted(first_place, key=first_place.__getitem__):
            sizes, clip, refused = by_number[number]
            clips = clips or clip
            refusals.update(refused)
            for name, size in sizes:
                if name not in sizes_found or size > sizes_found[name]:
                    sizes_found[name] = size
        self._router_sizes = sizes_found
        self._entropy_dropped = refusals
        self._grad_key = "clip_grad_norm" if clips else "grad_norm"
        self._attempts = dict.fromkeys(attempt_of)
        self._whole_steps = whole
        self._last_step = last_step if whole else None
        counted = [number for number in range(len(lowest)) if lowest[number][0] < cutoff[number]]
        self.run_id: Any = lowest[counted[0]][2] if counted else None
        self._rule_states()
        same = (attempt_of, facts, fact_of, marks) if verify else None
        if together and all(ordered):
            self._second(again(), steps, attempts, cutoff, ordered, None, index, same)
        else:
            for number in range(len(lowest)):
                self._second(again(), steps, attempts, cutoff, ordered, number, index, same)

    def _second(self, chunks: Iterable[list[dict[str, Any]]], steps: Any, attempts: Any, cutoff: list[Any],
                ordered: list[bool], only: int | None, total: int, same: Any = None) -> None:
        """One second pass of `_passes`: the records of attempt `only`, or of every attempt. With
        `same` (`feed_all`: the attempts' numbers, each record's facts number and the facts' numbers),
        each record is compared with what the first reading kept at its place."""
        place = 0
        pending: list[Any] = []  # the last row read of the step the resume rules have not yet read
        held: list[tuple[int, int, dict[str, Any]]] = []  # the attempt's records, when its steps go back
        rank = next(iter(self._ranks), None)
        for chunk in chunks:
            counted: list[dict[str, Any]] = []
            for record in chunk:
                if place >= total or int(record["step"]) != steps[place] or (same is not None and (
                        same[0].get(record.get("attempt", 0)) != attempts[place]
                        or same[2].get(_whole_run_fact(record)) != same[1][place]
                        or _arrival_mark(record) != same[3][place]
                        or int(record.get("rank", 0)) != rank or _run_of(record) not in self._runs)):
                    raise RuntimeError("feed_all's chunks gave other records the second time they were read")
                number = attempts[place]
                place += 1
                if only is not None and number != only:
                    continue
                if not ordered[number]:
                    # One attempt a pass (`_passes`), held whole across the chunks: `feed_all`'s own copy.
                    held.append((steps[place - 1], place, copy.deepcopy(record) if same is not None else record))
                    continue
                self._second_row(number, steps[place - 1], record, cutoff, pending, counted)
            if counted:
                self._feed_rules(counted)
            if pending and same is not None:
                # The row the resume rules read once its step's last row is known, held across the
                # chunk boundary: `feed_all`'s own copy, since the caller may reuse or change its maps.
                pending[2] = copy.deepcopy(pending[2])
            chunk = counted = record = None  # type: ignore[assignment]  # let the chunk go before the next is read
        if place != total:
            raise RuntimeError("feed_all's chunks gave other records the second time they were read")
        if held:
            held.sort(key=lambda row: (row[0], row[1]))
            counted = []
            for step, after, record in held:
                self._second_row(attempts[after - 1], step, record, cutoff, pending, counted)
            if counted:
                self._feed_rules(counted)
        if pending:
            self._resume_row(*pending)

    def _second_row(self, number: int, step: int, record: dict[str, Any], cutoff: list[Any], pending: list[Any],
                    counted: list[dict[str, Any]]) -> None:
        attempt = record.get("attempt", 0)
        if pending and (pending[0] != attempt or pending[1] != step):
            self._resume_row(*pending)
        pending[:] = [attempt, step, record]
        if step < cutoff[number]:
            counted.append(record)

    def _resume_row(self, attempt: Any, step: int, record: Mapping[str, Any]) -> None:
        self.resume_state.row(attempt, step, record)  # first: a load inside the attempt places the rate's comparison
        self.resume_lr.row(attempt, step, _lr_values(record), self.resume_state.placed)

    def _refused(self, records: list[dict[str, Any]]) -> str | None:
        """Why `records` cannot be judged forward, or None."""
        if not self._whole_steps:
            return "a step that is not a whole number"
        attempts = list(self._attempts)
        newest = attempts[-1]
        last = self._last_step
        for record in records:
            step = record["step"]
            if type(step) is not int:
                return "a step that is not a whole number"
            attempt = record.get("attempt", 0)
            if attempt != newest:
                if attempt in attempts:
                    return "a row of an attempt that is not the newest"
                attempts.append(attempt)
                newest = attempt
            if last is not None and step <= last:
                return "a row at or before a step judged"
            last = step
        sizes = self._router_sizes
        for name, size in _router_sizes(records).items():
            if name not in sizes or size > sizes[name]:
                return "a whole-run fact changed"
        if self._grad_key != "clip_grad_norm" and _gradient_key(records) == "clip_grad_norm":
            return "a whole-run fact changed"
        # A router refused in an attempt after its entries were seen (as probabilities, on a step of enough tokens):
        # its earlier entries of that attempt are not judged after all, so the rank is judged again from its first.
        seen = set(self.entropy.first) | {str(name) for record in records
                                          if isinstance(record.get("token_entropy"), Mapping)
                                          for name in record["token_entropy"]}
        for attempt, name in _entropy_refusals(records):
            if (attempt, name) not in self.entropy.dropped and name in seen:
                return "a whole-run fact changed"
        return None

    def _append(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            self._attempts.setdefault(record.get("attempt", 0))
        self._last_step = records[-1]["step"]
        self._feed_arrival(records)
        for record in records:
            self._resume_row(record.get("attempt", 0), int(record["step"]), record)
        self._feed_rules(records)

    def _feed_arrival(self, records: list[dict[str, Any]]) -> None:
        """Feeds the states that read every attempt the records in the order they were written."""
        self.superseded.feed(records)
        self.unread_rows.feed(records)
        self.repeated.feed(records)
        self.replica.feed(records)
        if not self.observed:
            self.observed = any(_observation(r) is not None for r in records)

    def _feed_rules(self, records: list[dict[str, Any]]) -> None:
        """Feeds the rules kept in states the records that count, in step order."""
        records = self.negative.feed(records)  # a router whose counts held a negative number, refused from there on
        self.count += len(records)
        for record in records:
            self.max_step = max(self.max_step, int(record["step"]))
            stamp = _finite(record.get("ts"))
            if stamp is not None and (self.newest_ts is None or stamp > self.newest_ts):
                self.newest_ts = stamp
            if not self.has_scalars and record.get("scalars"):
                self.has_scalars = True
            self.step_attempts.setdefault(_whole_attempt(record.get("attempt", 0)) or 0)
            self.replica_records += _observation(record) is not None or _held_spread_table(record) is not None
        self.inputs.feed(records)
        self.unread_columns.feed(records)
        for said in self.said.values():
            said.feed(records)
        self.routers_read.feed(records)
        self.entropy.feed(records)
        self.moe_source.feed(records)
        self.skipped.feed(records)
        self.memory.feed(records)
        self.top_k.feed(records)
        self.update.feed(records)
        self.loss_scale.feed(records)
        self.stalled.feed(records)
        self.attention.feed(records)
        self.data_stalled.feed(records)
        self.epoch_order.feed(records)
        self.loss_mask_empty.feed(records)
        self.system.feed(records)
        self.replica_drift.feed(records)
        self.measurements.feed(records)
        self.scalars.feed(records)
        made = self.moe.feed(records)
        self.starved.feed(made)
        self.starved_firsts.feed(made)
        self.starts.feed(made)
        self.grad.feed(records)
        self.activation.feed(records)
        self.non_finite.feed(records)

    # --- what was judged ---------------------------------------------------------------------

    def evidence(self) -> dict[str, Any]:
        """`build_evidence` on every record fed, with the same options. The samples it hands out are
        the judge's own (`_MoeSamples`): a reader must not change them in place."""
        if self._error is not None:
            raise self._error
        # An error while the evidence is built does not stop the judge (the class docstring).
        return _build_evidence([], None, judge=self, rank=self.rank, **self.options)

    def moe_flagged(self) -> dict[str, Any]:
        """How many MoE samples had an overloaded or dead expert, and the last step one did, as a server's
        report gives them (`moe_flagged`): counted as the samples are made, kept or not (`samples=False`)."""
        moe = getattr(self, "moe", None)
        return {"samples": moe.flagged if moe is not None else 0,
                "last_step": moe.last_flagged if moe is not None else None}

    def _ruled(self) -> dict[str, Any]:
        """What the rules found, as `_build_evidence` puts it into the evidence: the samples, the
        incidents of the rules in their order, `not_checked`, the kind checks, each judged resume's
        `tensors` and the routers."""
        if not self._started:
            self._empty()
        options = self.options
        router_sizes = self._router_sizes
        routers = list(router_sizes)
        router_top_k = _top_k_at_end(self.top_k.found, routers)
        self.handed = list(self.moe.samples)
        samples = self.handed
        incidents: list[dict[str, Any]] = []
        moe_hit = self.starts.first()
        if moe_hit is not None:
            incidents.append(
                {
                    "kind": "moe_imbalance",
                    "step": moe_hit["step"],
                    "layer": moe_hit["layer"],
                    "router": moe_hit.get("router", f"layer-{moe_hit['layer']:02}"),
                    "diversity": moe_hit["diversity"],
                    "overloaded": moe_hit["overloaded"],
                    "dead": moe_hit["dead"],
                    # A router collapsed since its first step: when it began is `step`, when it
                    # became reportable is `reportable_step` (rules contract, part 3).
                    **{key: moe_hit[key] for key in ("since_start", "reportable_step") if key in moe_hit},
                }
            )
        starved_hit = self.starved_firsts.result()
        if starved_hit is not None:
            incidents.append(starved_hit)
        entropy_hit = self.entropy.result()
        if entropy_hit is not None:
            incidents.append(entropy_hit)
        update_judged = self.update.result()
        # `repeated_steps` alone looks at what a later attempt replaced.
        for hit in (self.grad.result(), update_judged[0], self.stalled.result(options["below_precision"]),
                    self.repeated.result(), self.loss_scale.result()[0]):
            if hit is not None:
                incidents.append(hit)
        not_checked: list[dict[str, Any]] = copy.deepcopy(self.resume_lr.skipped)
        resume_hit = resume_lr_incident(self.resume_lr.changes)
        if resume_hit is not None:
            incidents.append(resume_hit)
        incidents.extend(hit for hit in resume_state_result([self.resume_state], not_checked) if hit is not None)
        # each judged resume's `tensors` (`checkpoint_tensors`)
        tensor_entries = copy.deepcopy(self.resume_state.tensors)
        for data_hit in (self.data_stalled.result(), self.epoch_order.result(), self.loss_mask_empty.result()):
            if data_hit is not None:
                incidents.append(data_hit)
        lm_partial = self.loss_mask_empty.not_checked_entry()
        if lm_partial is not None:
            not_checked.append(lm_partial)
        incidents.extend(self.activation.result())
        incidents.extend(self.attention.result(not_checked))
        non_finite_hit = self.non_finite.result()
        if non_finite_hit is not None:
            incidents.append(non_finite_hit)
        incidents.extend(self.system.result(not_checked))
        refused = refused_routers_entry(self.said["moe_refused"])
        if refused is not None:
            not_checked.append(refused)
        # Routers recorded with no tokens on any step (section 8): right after the refused ones.
        unread_routers = routers_not_read_entry(self.routers_read.read)
        if unread_routers is not None:
            not_checked.append(unread_routers)
        entropy_unread = self.entropy.entry()
        if entropy_unread is not None:
            not_checked.append(entropy_unread)
        not_read = update_not_read_entry(self.said["update_not_read"])
        if not_read is not None:
            not_checked.append(not_read)
        # Right after `update_size`, the other entry of `update_spike`, and before `gradients`: where
        # the server puts it (WAVE_AE_CONTRACT.md, `clip_groups_beside_other_entries`).
        clip_groups = update_spike_not_checked(update_judged[1])
        if clip_groups is not None:
            not_checked.append(clip_groups)
        grads_unread = grads_not_read_entry(self.said["grads_not_read"])
        if grads_unread is not None:
            not_checked.append(grads_unread)
        layers_unread = layers_not_read_entry(self.said["layers_not_read"])
        if layers_unread is not None:
            not_checked.append(layers_unread)
        # Stored columns that could not be read (`flight.ColumnsNotRead`): last, so that a kind another entry names
        # keeps that entry's reason.
        unread_entries = self.unread_rows.entries(self.unread_columns)
        withheld = self.replica_drift.not_raised
        for entry in unread_entries:
            if withheld and entry["column"] == "extra_json":
                # A gathered spread over the tolerance on a record whose extra_json was not read is not raised: the
                # spread the record held may be another (`_ReplicaDrift.not_raised`).
                count, last = self.replica_drift.not_raised_count, self.replica_drift.not_raised_last
                entry["not_raised"] = [{"step": step, "source": "replica_spread"} for step in withheld]
                entry["not_raised_count"], entry["not_raised_last_step"] = count, last
                more = count - len(withheld)
                entry["reason"] += (f"; a gathered spread over the tolerance was seen at step"
                                    f"{'s' if len(withheld) != 1 else ''} {', '.join(map(str, withheld))}"
                                    + (f" and {more} more, the last at step {last}," if more > 0 else "")
                                    + " and not raised, since the record's extra_json, which can hold the spread read"
                                    " in its place, could not be read")
        not_checked.extend(unread_entries)
        counts = self.inputs.result()
        counts["token_entropy"] = self.entropy.judged
        rank_checks = kind_checks(counts, not_checked, starve_window=options["starve_window"],
                                  update_window=options["update_window"])
        _name_starting_state(rank_checks, self.starts.starting())
        name_gradients_not_judged(rank_checks, not_checked)
        name_modules_not_judged(rank_checks, not_checked)
        below = self.stalled.below_precision(options["below_precision"])
        if below is not None:  # a 16-bit stall: shown with its reason, not an incident
            rank_checks["stalled_weights"]["below_precision"] = below
        return {
            "samples": samples, "incidents": incidents, "not_checked": not_checked, "rank_checks": rank_checks,
            "tensors": tensor_entries, "routers": routers, "expert_count": max(router_sizes.values(), default=0),
            "router_top_k": router_top_k,
        }

    def _parts(self) -> dict[str, Any]:
        """The rest of the evidence that is read from the records besides the rules' incidents: the last step,
        the replica observations, the scalar context, the trends, memory, the measurements and the like."""
        return {
            "last_step": self.max_step,
            "newest_ts": lambda: self.newest_ts,
            "drift_hit": self.replica_drift.result(),
            "replica": self.replica.result() if self.observed else None,
            "replica_records": self.replica_records if self.observed else 0,
            "has_scalars": self.has_scalars,
            "context": self.scalars.context,
            "run_id": self.run_id,
            "trends": self.measurements.weight_trends(),
            "head_trends": self.measurements.head_trends(),
            "memory": self.memory.result(),
            "moe_source": self.moe_source.result(),
            "skipped_updates": self.skipped.result(),
            "superseded": self.superseded.late,
            "measurements": self.measurements.blocks(),
            "steps_judged": bool(self.count),
            "attempt": next(reversed(self.step_attempts), None),
        }


def build_evidence(
    source: str | Path | Iterable[Mapping[str, Any]],
    *,
    rank: int | None = None,
    overload_threshold: float = OVERLOAD_THRESHOLD,
    drift_tolerance: float = DRIFT_TOLERANCE,
    starve_window: int = STARVE_WINDOW,
    starve_ratio: float = STARVE_RATIO,
    watchdog: str | Path | Mapping[str, Any] | None = None,
    flight_recorder: str | Path | None = None,
    flight_recorder_prefix: str | None = None,
    traincheck: str | Path | None = None,
    run_manifest: str | Path | Mapping[str, Any] | None = None,
    update_window: int = UPDATE_WINDOW,
    records_file: str | Path | None = None,
    attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
    below_precision: str = BELOW_PRECISION_SHOWN,
) -> dict[str, Any]:
    """Build viewer-neutral detector evidence from captured step records.

    `attempt_order` gives each rank's attempts oldest first by `(run_id, rank)` where the
    records' own order cannot, as for a rank's several local files (`attempt_order_across`,
    contract 1). The records are put in that order first (`in_attempt_order`).

    `run_end` says whether the session that wrote a local `.jsonl` file closed it
    (`sink.read_end_marker`): read from `source` when that is the file, or from `records_file`
    for a caller that hands over records it has already read. Any state but `closed` means the
    run is not known to have finished. A server's store or a list of records has none.
    `writers`, for that same file, is there only when another process wrote the same run ID and
    rank at once, in a file of its own beside it (`<run_id>.rank<N>.<pid>.jsonl`,
    `sink.writers_block`): `{"state": "several", "files", "detail"}`. The file then holds one of the
    rank's writers, not the rank's whole, whatever its run state says of its own records.

    The evidence's `run` block (project, name, run ID) is read from the run manifest
    (`manifest.py`): the one beside `source` when that is a path, or `run_manifest`, which is
    the manifest itself, its file, or the `.jsonl` file or run folder it sits beside (for a
    caller that hands over records it has already read). A run without a manifest reads as
    project `uncategorized` with its run ID as its name.

    The detectors read one rank's steps. `rank` picks that rank out of a run directory or a
    list of records; records of several ranks with no `rank` given raise `ValueError`,
    because merged they repeat step numbers and give incidents that belong to neither rank.
    The evidence names the rank judged (`rank`), and, when `rank` picked it out of a file or list
    that also held other ranks, every rank that source held (`ranks_in_source`, L21): such an
    evidence file beside a file of several ranks is that one rank's.

    `watchdog` is the server's `watchdog.json` (a path or the parsed document). A run directory
    or one of its `rank=` folders automatically reads the run's status; its progress verdict
    becomes `job_stalled` or `rank_silent`.
    `flight_recorder` is a directory of PyTorch Flight Recorder dumps (one pickle per rank,
    `flight_recorder_prefix` the common start of their names): PyTorch's analyzer runs over
    them and its first problem becomes `collective_hang` or `collective_desync`. When the
    analyzer is missing (PyTorch before 2.10) or the dumps cannot be read, the check is
    listed under `not_checked` with the reason.
    `traincheck` is TrainCheck's `violations_summary.json` (or its results directory):
    the violated invariants become one `traincheck_violation` incident.

    Each router's experts per token are the `moe_top_k` its records carry (1 where none does).
    `overload_threshold` is the base assignment-share threshold for top-1 and top-2.
    Top-3 and higher use a per-router baseline once ten unflagged samples are available.
    `update_window` is how many of the last step-to-step changes of the update size make the
    baseline of `update_spike` (`detect_update_spikes`), where the rule's paper averages once
    over the run's learning-rate warm-up.
    `below_precision` is what a stall of a weight held as a 16-bit float is (`detect_stalled_weights`):
    "shown", the default, lists it under `kind_checks.stalled_weights.below_precision` with its reason
    and raises no incident for it, so it neither marks the run unhealthy nor fires a trigger; "incident"
    judges it as every other stall, as before the option.

    A value of the options the detectors refuse (a negative or non-finite number, a window
    below 1 or not whole, a bool, a `below_precision` other than "shown" or "incident")
    raises `ValueError` before anything is read (`check_thresholds`).

    When one of the options is not the default, the evidence lists them all as `thresholds`
    (the name a server's report gives them), and `thresholds_line` names those that differ. At
    the defaults there is no such key, so that evidence is what it was before the key.
    """
    return _build_evidence(
        source, None, rank=rank, overload_threshold=overload_threshold, drift_tolerance=drift_tolerance,
        starve_window=starve_window, starve_ratio=starve_ratio, watchdog=watchdog,
        flight_recorder=flight_recorder, flight_recorder_prefix=flight_recorder_prefix, traincheck=traincheck,
        run_manifest=run_manifest, update_window=update_window,
        records_file=records_file, attempt_order=attempt_order, below_precision=below_precision,
    )


# The keyword options `watch` passes on to `build_evidence` (`rank` and `source` are `watch`'s own).
_BUILD_OPTIONS = frozenset(inspect.signature(build_evidence).parameters) - {"source", "rank"}


def _build_evidence(
    source: str | Path | Iterable[Mapping[str, Any]],
    memo: "_Incremental | None",
    *,
    rank: int | None = None,
    overload_threshold: float = OVERLOAD_THRESHOLD,
    drift_tolerance: float = DRIFT_TOLERANCE,
    starve_window: int = STARVE_WINDOW,
    starve_ratio: float = STARVE_RATIO,
    watchdog: str | Path | Mapping[str, Any] | None = None,
    flight_recorder: str | Path | None = None,
    flight_recorder_prefix: str | None = None,
    traincheck: str | Path | None = None,
    run_manifest: str | Path | Mapping[str, Any] | None = None,
    update_window: int = UPDATE_WINDOW,
    records_file: str | Path | None = None,
    attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
    below_precision: str = BELOW_PRECISION_SHOWN,
    identity_checked: bool = False,
    judge: "RankJudge | None" = None,
    unread_from: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """`build_evidence`, with the states of the detectors that read every record kept in `memo` when
    one is given (`watch`), and else in a state made for this read (lane AD11).
    `identity_checked` says the records handed in were checked already (`watch`: its `_Tail` checks
    each as it reads it), so they are copied and not checked again. `judge` is a `RankJudge` whose
    records are the source (`RankJudge.evidence`): nothing is read, and its rules' states are used.
    `unread_from` (`watch`, `_unread_entry`) is a `not_checked` entry for a line the source holds that could not be
    read: it is listed, and every kind it names reads `unavailable` with its reason."""
    # Refused here before anything is read.
    check_thresholds(overload_threshold=overload_threshold, drift_tolerance=drift_tolerance,
                     starve_window=starve_window, starve_ratio=starve_ratio,
                     update_window=update_window, below_precision=below_precision, none_given=True)
    held_ranks: list[int] | None = None
    if judge is not None:
        every_attempt = []
        left_out = 0
        ranks = sorted(judge._ranks)
        if rank is not None:
            held_ranks = sorted(judge._held)
    # The training records alone are judged: no engine judges a scalar-only record, and none is a
    # step, so the evidence is the training records' (WAVE_AL_CONTRACT.md section 4.6, Q4 a). A file's
    # or a list's scalar-only records are read too, and set apart only once the records are known to
    # be of one run, theirs included, as `scalar_series` and the MCP series check them (BUG-29). A
    # store's `scalars-*` objects are not read for it: a store's rank folder is of one run.
    whole = not (isinstance(source, (str, Path)) and Path(source).is_dir())
    if judge is not None:
        pass  # read by the judge as it was fed
    elif rank is not None and whole:
        # A file or list is read whole either way: the ranks it holds are kept, so the evidence
        # can say it judged one of several (L21). A store's rank folder holds one rank.
        everything, left_out = _load_counted(source, None, checked=identity_checked, scalars=True)
        held_ranks = sorted({int(r.get("rank", 0)) for r in everything if not is_scalar_record(r)})
        own = [r for r in everything if r.get("rank", 0) == rank]
    else:
        own, left_out = _load_counted(source, rank, checked=identity_checked, scalars=whole)
    if judge is None:
        every_attempt, scalar_only = set_apart_scalars(own)
        if attempt_order:
            every_attempt = in_attempt_order(every_attempt, attempt_order)
        ranks = sorted({int(r.get("rank", 0)) for r in every_attempt})
        if len(ranks) > 1:
            raise ValueError(f"these records come from ranks {ranks}; pass rank= to read one of them")
        # The judged rank's scalar-only records: another rank's are that rank's.
        check_one_run([*every_attempt, *(r for r in scalar_only if not ranks or r.get("rank", 0) == ranks[0])])
    samples: list[dict[str, Any]]
    incidents: list[dict[str, Any]]
    not_checked: list[dict[str, Any]]
    rank_checks: dict[str, dict[str, Any]]
    # The rules are judged by a `RankJudge`: `watch` keeps one between looks (`_Incremental`)
    # and feeds it each look's new records; `RankJudge.evidence` hands its own; a single read
    # feeds a new one every record (since Nov 30, 2026).
    if judge is None:
        options = {"overload_threshold": overload_threshold, "drift_tolerance": drift_tolerance,
                   "starve_window": starve_window, "starve_ratio": starve_ratio,
                   "update_window": update_window, "below_precision": below_precision}
        if memo is not None:
            judge = memo.judge(every_attempt, options)
        else:
            judge = RankJudge(**options)
            judge._take(every_attempt)
    status = read_watchdog(watchdog if watchdog is not None else _watchdog_beside(source))
    ruled = judge._ruled()
    samples, incidents, not_checked, rank_checks = (
        ruled["samples"], ruled["incidents"], ruled["not_checked"], ruled["rank_checks"])
    if unread_from is not None:
        not_checked = [*not_checked, dict(unread_from)]
    tensor_entries = ruled["tensors"]
    routers, expert_count, router_top_k = ruled["routers"], ruled["expert_count"], ruled["router_top_k"]
    parts = judge._parts()
    # A status is expected where a server stores the run (a directory of its parts, or one
    # part) or when one was named. A local file or a list of records has no server to miss.
    status_expected = watchdog is not None or (
        isinstance(source, (str, Path)) and (Path(source).is_dir() or Path(source).suffix == ".parquet")
    )
    stream_incidents = detect_watchdog_incidents(status)
    incidents.extend(stream_incidents)
    last_step = parts["last_step"]
    newest_ts = parts["newest_ts"]

    traincheck_summary, recorder_summary = _check_other_sources(
        incidents, stream_incidents, not_checked, last_step=last_step, newest_ts=newest_ts,
        traincheck=traincheck, flight_recorder=flight_recorder, flight_recorder_prefix=flight_recorder_prefix,
    )
    drift_hit = parts["drift_hit"]
    if drift_hit is not None:
        incidents.append(drift_hit)
    # The ranks' replica observations (SDK-22). Every record as written, in attempt order: a rank's
    # later attempt under one launch is set aside, which the rollback would hide. One rank's
    # records compare with no other rank, so they raise nothing here and the kind's entry says
    # which ranks were not in the records read; the gathered spreads above are judged as before.
    replica: dict[str, Any] | None = None
    if parts["replica"] is not None:
        result, replica_details = parts["replica"]
        replica = _replica_object(result, drift_tolerance)
        observed_hit = _replica_incident(replica, replica_details)
        if observed_hit is not None:
            incidents.append(observed_hit)
        rank_checks["replica_drift"] = replica_kind_check(
            rank_checks["replica_drift"], replica, all_ranks=False,
            records=parts["replica_records"],
            held_ranks=held_ranks or ())

    if parts["has_scalars"]:
        for incident in incidents:
            context = parts["context"](incident["step"])
            if context:
                incident["scalars"] = context
    with_classes(incidents)

    run_id = parts["run_id"]
    trends = parts["trends"]
    head_trends = parts["head_trends"]
    memory = parts["memory"]
    evidence = {
        "schema_version": 1,
        "run_id": run_id,
        # The rank judged (lane U7, Nov 19, 2026): a reader that holds records of several ranks
        # beside this file (`mcp_server`) uses its samples only for this rank.
        "rank": ranks[0] if ranks else rank,
        # The ranks the file or list held when it held others than the one judged (L21): its
        # evidence is that one rank's, and the others are not judged in it.
        **({"ranks_in_source": held_ranks} if held_ranks is not None and held_ranks != [rank] else {}),
        "run": _manifest.run_block(run_id, _manifest.find_manifest(
            run_manifest if run_manifest is not None else source, run_id)),
        "layer_count": len(routers),
        "expert_count": expert_count,
        "router_names": routers,
        # How each router's counts reached the capture (rules contract, part 7), where it said.
        **({"moe_source": sourced} if (sourced := parts["moe_source"]) else {}),
        "overload_threshold": overload_threshold,
        "top_k": router_top_k,
        "starve_window": starve_window,
        "starve_ratio": starve_ratio,
        # The six the detectors ran with, under the name a server's report lists them by, and
        # only when one is not the default: evidence at the defaults is what it was before.
        **({"thresholds": ran_with} if _off_default(ran_with := {
            "overload_threshold": overload_threshold, "drift_tolerance": drift_tolerance,
            "starve_window": starve_window, "starve_ratio": starve_ratio,
            "update_window": update_window, "below_precision": below_precision,
        }) else {}),
        "incidents": incidents,
        "samples": samples,
        # The ranks' replica observations compared (`compare_replicas`), only where a record holds one.
        **({"replica": replica} if replica is not None else {}),
        **({"run_end": read_end_marker(ended)} if (ended := _records_file(source, records_file)) else {}),
        # Another process's file of the same run ID and rank beside it (`sink.writers_block`): this
        # file holds one of the rank's writers, not the rank's whole.
        **({"not_checked": not_checked} if not_checked else {}),
        # Skipped updates by who reported them (contract, section 1).
        **({"skipped_updates": skipped} if (skipped := parts["skipped_updates"]) else {}),
        # What each judged resume's load said of the checkpoint's tensors (CHECKPOINT_TENSOR_CONTRACT.md,
        # section 4); only where a load recorded `tensors`.
        **({"checkpoint_tensors": tensors_block} if (tensors_block := checkpoint_tensors_block(tensor_entries)) else {}),
        **({"lines_left_out": left_out} if left_out else {}),
        # Rows of an attempt after a later attempt's first row (contract 1): kept, not progress.
        **({"superseded_rows": late} if (late := parts["superseded"]) else {}),
        **({"weight_trends": trends} if trends else {}),
        # The four measurements (rules contract, part 6), made here from the records, as `weight_trends` is.
        **parts["measurements"],
        **({"head_trends": head_trends} if head_trends else {}),
        **({"memory": memory} if memory else {}),
        **({"flight_recorder": recorder_summary} if recorder_summary else {}),
        **({"traincheck": traincheck_summary} if traincheck_summary else {}),
        **({"watchdog": {**{k: status[k] for k in (
            "summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
            "silent_floor_seconds", "critical_seconds",
        ) if k in status}, **_clock_said(status)}} if status else {}),
    }
    if unread_from is not None:
        # Each kind it names, as `kind_checks` makes a kind a `not_checked` entry names, with its counts as they were.
        for kind in unread_from.get("kinds") or ():
            check = rank_checks.get(kind)
            if isinstance(check, Mapping) and check.get("value") != "unavailable":
                rank_checks[kind] = _unavailable(unread_from, **{key: check[key] for key in (
                    "records", "records_needed", "enough_history", "needs") if key in check})
    others = other_kind_checks(
        status=status, status_expected=status_expected, not_checked=not_checked,
        flight_recorder=flight_recorder is not None, traincheck=traincheck is not None,
    )
    # Every kind, in the order `INCIDENT_CLASSES` lists them, none called not configured beside its incident.
    evidence["kind_checks"] = checked_where_reported(
        {kind: {**rank_checks, **others}[kind] for kind in INCIDENT_CLASSES}, incidents)
    evidence["run_state"] = _per_rank_run_state(evidence, status, _status_age(status), steps_judged=parts["steps_judged"],
                                                attempt=parts["attempt"])
    ended = _records_file(source, records_file)
    return with_writers(evidence, writers_block(ended) if ended else None)


def with_writers(evidence: dict[str, Any], writers: Mapping[str, Any] | None) -> dict[str, Any]:
    """`evidence` of one local records file with `writers` (`sink.writers_block`) when another
    process wrote the same run ID and rank in a file of its own beside it. The file then holds one
    of the rank's writers, not the rank's whole, so a run state that would read healthy or degraded
    reads `unknown`, with the writers as its reason (code `several_writers`); an unhealthy one
    stays so, with the reason added. With no `writers`, `evidence` as it is."""
    if not writers:
        return evidence
    found = dict(evidence.get("run_state") or {})
    state = found.get("state") if found.get("state") in RUN_STATES else "unknown"
    if RUN_STATES.index(state) < RUN_STATES.index("unknown"):
        state = "unknown"
    reason = _reason("unknown", "several_writers", str(writers.get("detail") or "two processes wrote this rank"))
    return {**evidence, "writers": dict(writers),
            "run_state": {**found, "state": state, "reasons": [*(found.get("reasons") or ()), reason]}}


# The reasons `run_state` lists after `capture_stopped`, in its order (for `with_run_end`).
_AFTER_CAPTURE_STOPPED = ("rank_state_unknown", "no_status", "server_stopped", "status_old", "status_summary",
                          "liveness_not_checked", "not_checked", "observations", "several_writers")


def with_run_end(evidence: Mapping[str, Any], run_end: Mapping[str, Any]) -> dict[str, Any]:
    """`evidence` of one local records file that was built from its records rather than from the file
    (the MCP server's, kept while the records stay the same), with `run_end` read from the file now
    (`sink.read_end_marker`). Its `run_state` is then what `build_evidence` of the file gives: a stop
    notice (`run_end` `capture_stopped`, WAVE_AS_CONTRACT.md section 5.1) adds the `capture_stopped`
    reason at the place `run_state` puts it, and the state is the worst reason's. A `capture_stopped`
    reason already there (a server's status gave it) is left as it is. Evidence built from records
    holds no notice's reason, so one kept from before a notice appeared gains it here."""
    found = dict(evidence.get("run_state") or {})
    reasons = [r for r in found.get("reasons") or () if isinstance(r, Mapping)]
    rank = evidence.get("rank", 0)
    stopped = isinstance(run_end, Mapping) and run_end.get("state") == "capture_stopped"
    if stopped and not any(r.get("code") == "capture_stopped" for r in reasons):
        made = run_state(incidents=(), steps_judged=True, status=None, status_expected=False,
                         stopped_here={rank: _ended_stop(rank, run_end) or {"reason": run_end.get("reason")}})
        reason = next(r for r in made["reasons"] if r["code"] == "capture_stopped")
        at = next((i for i, r in enumerate(reasons) if r.get("code") in _AFTER_CAPTURE_STOPPED), len(reasons))
        reasons.insert(at, reason)
    state = max((r.get("state") for r in reasons if r.get("state") in RUN_STATES), key=RUN_STATES.index,
                default="healthy")
    return {**evidence, "run_end": dict(run_end), "run_state": {**found, "state": state, "reasons": reasons}}


def _records_file(source: Any, records_file: Any) -> Path | None:
    """The local `.jsonl` file whose end marker the evidence reports, if there is one."""
    for candidate in (records_file, source):
        if isinstance(candidate, (str, Path)) and is_records_path(candidate):
            return Path(candidate)
    return None
