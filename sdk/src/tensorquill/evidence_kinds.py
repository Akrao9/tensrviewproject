"""The incident kinds: the ones the server works out (`SERVER_KINDS`), the class of each kind
(`INCIDENT_CLASSES`, `incident_class`, `with_classes`), and what each kind is judged from (`INPUT_NEEDS`,
`KIND_INPUTS`, `RECORDS_NEEDED`, `COLUMN_KINDS`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`. It must not
import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

from typing import Any, Iterable

from .data_checks import DATA_STALL_STEPS
from .evidence_system import INPUT_WINDOW, MEMORY_GROWTH_READINGS, SYSTEM_KINDS
from .evidence_common import (
    ACT_DRIFT_NEEDS, ACT_MIN_HISTORY, ACT_RECENT, ACT_WINDOW, ATTN_KINDS, ATTN_MIN_HISTORY, ATTN_SUSTAIN,
    ENTROPY_MIN_HISTORY, ENTROPY_SUSTAIN, OVERLOAD_MIN_HISTORY, SCALE_SKIP_RUN, SPIKE_MIN_HISTORY, SPIKE_SUSTAIN,
    STALL_STEPS, STARVE_WINDOW, UPDATE_WINDOW,
)


# The kinds `tensorquill-server` works out itself and writes to a rank's `incidents.json`.
SERVER_KINDS = (
    "moe_imbalance", "starved_experts", "grad_spike", "update_spike", "stalled_weights", "repeated_steps",
    "loss_scale_trouble", "resume_lr_change", "resume_data_mismatch", "resume_incomplete", "data_stalled", "epoch_order_repeated",
    "loss_mask_empty",
    "activation_spike", "activation_drift", "dead_activations", *ATTN_KINDS, "non_finite", "replica_drift",
    *SYSTEM_KINDS, "routing_entropy_collapse",
)
# What each incident kind claims, on every incident as `class` (in `evidence.json`, and in the
# server's `incidents.json` and `watchdog.json`, whose table, `INCIDENT_CLASSES` in
# `server/src/watchdog.rs`, must be this one; test_incident_classes.py holds the two identical):
#   invariant    something that should never happen in a healthy run, by a fixed rule
#   anomaly      a statistical judgement against a baseline (the run's own history)
#   observation  context that does not claim a failure, such as an intended change at a resume
# Only invariants and anomalies make a run `unhealthy` (see `run_state`).
INCIDENT_CLASS_NAMES = ("invariant", "anomaly", "observation")
INCIDENT_CLASSES: dict[str, str] = {
    "moe_imbalance": "anomaly",
    "starved_experts": "anomaly",
    "grad_spike": "anomaly",
    "update_spike": "anomaly",
    "stalled_weights": "invariant",
    "repeated_steps": "invariant",
    "loss_scale_trouble": "invariant",
    "resume_lr_change": "observation",
    "resume_data_mismatch": "observation",
    "resume_incomplete": "observation",
    "data_stalled": "invariant",
    "epoch_order_repeated": "invariant",
    "loss_mask_empty": "invariant",
    "duplicate_batches": "invariant",
    "activation_spike": "anomaly",
    "activation_drift": "anomaly",
    "dead_activations": "anomaly",
    "attention_collapse": "anomaly",
    "attention_uniform": "anomaly",
    "attention_logit_growth": "anomaly",
    "non_finite": "invariant",
    "replica_drift": "invariant",
    "memory_growth": "anomaly",
    "memory_pressure": "observation",
    "allocator_retries": "observation",
    "hardware_errors": "invariant",
    "gpu_throttled": "observation",
    "input_starvation": "anomaly",
    "memory_imbalance": "observation",
    "job_stalled": "observation",
    "rank_silent": "observation",
    "collective_hang": "invariant",
    "collective_desync": "invariant",
    "traincheck_violation": "invariant",
    "routing_entropy_collapse": "anomaly",
    "replica_activation_mismatch": "invariant",
}


def incident_class(kind: Any) -> str | None:
    """The class of an incident kind (`INCIDENT_CLASSES`), or None for a kind this version
    does not know. Taken from the kind, never from an incident's own `class`."""
    return INCIDENT_CLASSES.get(kind) if isinstance(kind, str) else None


def _class_key(kind: Any) -> dict[str, str]:
    found = incident_class(kind)
    return {"class": found} if found is not None else {}


def with_classes(incidents: Iterable[dict[str, Any]]) -> None:
    """Put `class` on each incident of a known kind, right after `kind`, in place. A kind
    this version does not know keeps whatever it has."""
    for incident in incidents:
        found = incident_class(incident.get("kind"))
        if found is None:
            continue
        items = [(k, v) for k, v in incident.items() if k != "class"]
        at = next((i + 1 for i, (k, _) in enumerate(items) if k == "kind"), 0)
        items.insert(at, ("class", found))
        incident.clear()
        incident.update(items)


# --- What was checked ----------------------------------------------------------------------
#
# `evidence["kind_checks"]` gives every incident kind one of three values, so that "no
# incidents" can be read against what could have been found:
#   checked         records carried the kind's inputs and its rule ran over them (or the file
#                   it is read from was given and read)
#   not_configured  the capture was never set up to provide them: no record carries the
#                   input, or the file was not given. Nothing is said about the kind, and
#                   nothing is wrong with the monitoring
#   unavailable     the inputs were asked for and could not be judged: a `not_checked` entry
#                   names the kind (a probe that failed, a reading that could not be taken,
#                   a resume that could not be compared, a file that could not be read), or
#                   a server stores the run and its progress status is missing
# Only `unavailable` makes a run `degraded` (see `run_state`).
#
# A kind is `checked` from its first record, and a rule that is still warming up does not
# degrade a run. So each kind also says whether its rule has had enough history
# (`enough_history`), and the server's kinds give the two numbers it is worked out from:
# `records`, the records that carried the kind's input, against `records_needed`
# (`RECORDS_NEEDED`). "Nothing found" for a kind that is `checked` without enough history
# is not a verdict: its rule could not have fired yet.
KIND_CHECK_VALUES = ("checked", "not_configured", "unavailable")
# What each count of `input_counts` counts, as an evidence file names it under `needs`.
INPUT_NEEDS: dict[str, str] = {
    "moe": "moe: a router's expert counts",
    "grad_total": "grad_norm or clip_grad_norm",
    "update": "update_rms with grad_norm or clip_grad_norm (updates=True)",
    "weight_check": "weights_unchanged with grad_norms (full capture)",
    "steps": "step records",
    "loss_scale": "step_skipped (scaler=)",
    "lr": "lr",
    "data": "data (session.watch_loader)",
    "data_hash": "data with a batch hash (session.watch_loader; ids= for an IterableDataset)",
    "data_loss_mask": "data with token and loss-mask counts (batch_stats=True)",
    "checkpoint": "checkpoint, or grad_scale (scaler=)",
    "layers": "layers (full capture)",
    "attention": "probe with attention (probe=)",
    "numbers": "layers, grad_norm, clip_grad_norm or grad_norms",
    "replica_spread": "replica_spread (replica_group=)",
    "cuda": "system.cuda (system=True)",
    "nvml": "system.nvml (system=True)",
    "data_wait": "data_wait with step_time (data_wait=True)",
    "token_entropy": "token_entropy (token_entropy=True on a router read from its logits)",
}
# The input each of the server's kinds is judged from; test_kind_checks.py holds its keys to
# `SERVER_KINDS`.
KIND_INPUTS: dict[str, str] = {
    "moe_imbalance": "moe", "starved_experts": "moe", "grad_spike": "grad_total",
    "update_spike": "update", "stalled_weights": "weight_check", "repeated_steps": "steps", "loss_scale_trouble": "loss_scale", "resume_lr_change": "lr",
    "resume_data_mismatch": "data_hash", "resume_incomplete": "checkpoint", "data_stalled": "data",
    "epoch_order_repeated": "data_hash", "loss_mask_empty": "data_loss_mask", "activation_spike": "layers", "activation_drift": "layers",
    "dead_activations": "layers", "attention_collapse": "attention", "attention_uniform": "attention",
    "attention_logit_growth": "attention", "non_finite": "numbers", "replica_drift": "replica_spread",
    "memory_growth": "cuda", "memory_pressure": "cuda", "allocator_retries": "cuda", "hardware_errors": "nvml",
    "gpu_throttled": "nvml", "input_starvation": "data_wait", "routing_entropy_collapse": "token_entropy",
}
# How many records carrying a kind's input (`records`, as `input_counts` counts them) its
# rule needs: `records_needed` in `kind_checks`, and `enough_history` is `records >=
# records_needed`. One definition for every kind:
#
#   For each rule of the kind, take the fewest records it can report an incident on. The
#   kind needs the largest of those: from then on every one of its rules could have fired.
#
# A kind with one rule and no warm-up needs 1. The rules, and the fewest records each can
# report on (the largest is the entry below):
#   moe_imbalance         share (top-1, top-2) 1; collapse (top-k >= 3, during warm-up) 1;
#                         diversity drop (top-k >= 3) OVERLOAD_MIN_HISTORY earlier samples and
#                         the one judged
#   starved_experts       a full window: the `starve_window` option (STARVE_WINDOW)
#   grad_spike            the total: SPIKE_MIN_HISTORY earlier norms and the one judged, 11;
#                         one parameter: SPIKE_MIN_HISTORY earlier norms, then SPIKE_SUSTAIN in
#                         a row
#   update_spike          one record to compare the first with, the `update_window` option
#                         (UPDATE_WINDOW) changes that make the first baseline, and the one judged
#   stalled_weights       STALL_STEPS weight checks in a row
#   loss_scale_trouble    a scale below the floor 1; SCALE_SKIP_RUN consecutive scaler-confirmed skips
#   data_stalled          no batch: DATA_STALL_STEPS steps in a row, 3; the same batch: the
#                         batch and DATA_STALL_STEPS steps that repeat it
#   epoch_order_repeated  the shortest pass that can be repeated has two different batches,
#                         and the next pass must match both
#   activation_spike      ACT_MIN_HISTORY earlier records and the one judged
#   activation_drift      ACT_DRIFT_NEEDS: the module's first ACT_WINDOW records, which are never
#                         its baseline, then ACT_WINDOW records as the baseline and ACT_RECENT
#                         more (rules contract, part 2)
#   dead_activations      the first ACT_WINDOW records as the baseline and ACT_RECENT more
#   the attention kinds   ATTN_MIN_HISTORY probes as the baseline, then ATTN_SUSTAIN in a row
#   memory_growth         MEMORY_GROWTH_READINGS readings, each above the one before
#   hardware_errors       an Xid 1; an ECC count above the attempt's first reading 2
#   input_starvation      the share: one window of INPUT_WINDOW steps, 20; the rise: the first
#                         full window as the baseline and one more step
#   routing_entropy_collapse  ENTROPY_MIN_HISTORY records as a router's baseline, then ENTROPY_SUSTAIN
#                         in a row
#   every other kind      1: the rule reads one record (`non_finite`, `replica_drift`,
#                         `memory_pressure`, `allocator_retries`, `gpu_throttled`), or compares a
#                         resume or a repeated step with what earlier attempts wrote, which the
#                         count of records leaves out once a later attempt has replaced them
#                         (`repeated_steps` and the three resume kinds)
#
# This is a floor, not a promise. `records` counts every record that carried the input, and
# a rule may count fewer: a parameter, module or router seen on fewer records has less
# history of its own; a total that is not finite or belongs to a skipped step is left out;
# the memory, hardware and data-wait rules start over at each attempt; an epoch must end
# before the next can be compared with it; and a starved expert also needs enough tokens in
# the window. So `enough_history` false means the kind's slowest rule cannot have fired, and
# true means the count has reached what that rule needs. A kind can report before it has
# enough history, through one of its rules that needs less. test_kind_checks.py holds this table
# to counts worked out by hand from the rules.
RECORDS_NEEDED: dict[str, int] = {
    "moe_imbalance": OVERLOAD_MIN_HISTORY + 1,
    "starved_experts": STARVE_WINDOW,
    "grad_spike": SPIKE_MIN_HISTORY + SPIKE_SUSTAIN,
    "update_spike": UPDATE_WINDOW + 2,
    "stalled_weights": STALL_STEPS,
    "repeated_steps": 1,
    "loss_scale_trouble": SCALE_SKIP_RUN,
    "resume_lr_change": 1,
    "resume_data_mismatch": 1,
    "resume_incomplete": 1,
    "data_stalled": DATA_STALL_STEPS + 1,
    "epoch_order_repeated": 4,
    "loss_mask_empty": 1,
    "activation_spike": ACT_MIN_HISTORY + 1,
    "activation_drift": ACT_DRIFT_NEEDS,
    "dead_activations": ACT_WINDOW + ACT_RECENT,
    "attention_collapse": ATTN_MIN_HISTORY + ATTN_SUSTAIN,
    "attention_uniform": ATTN_MIN_HISTORY + ATTN_SUSTAIN,
    "attention_logit_growth": ATTN_MIN_HISTORY + ATTN_SUSTAIN,
    "non_finite": 1,
    "replica_drift": 1,
    "memory_growth": MEMORY_GROWTH_READINGS,
    "memory_pressure": 1,
    "allocator_retries": 1,
    "hardware_errors": 2,
    "gpu_throttled": 1,
    "input_starvation": INPUT_WINDOW + 1,
    "routing_entropy_collapse": ENTROPY_MIN_HISTORY + ENTROPY_SUSTAIN,
}
# The kinds a `not_checked` entry stands for when it lists none itself (`kinds`). The
# `attention` entry ("too few probes") is no longer written: it is read from evidence and
# server reports made before `enough_history`.
_CHECK_KINDS: dict[str, tuple[str, ...]] = {
    "resume_lr": ("resume_lr_change",),
    "resume_data": ("resume_data_mismatch",),
    "resume_state": ("resume_incomplete",),
    "loss_mask_coverage": ("loss_mask_empty",),
    "attention": ATTN_KINDS,
    "probe": ATTN_KINDS,
    "update_size": ("update_spike",),
    "flight_recorder": ("collective_hang", "collective_desync"),
    "traincheck": ("traincheck_violation",),
}
# The kinds whose input a stored row's JSON-text column holds (`flight.JSON_OBJECT_COLUMNS`): when that column
# could not be read on a record (`flight.ColumnsNotRead`), these kinds are not judged on that
# record, and the `columns_not_read` entry of `not_checked` makes each `unavailable` (`_ColumnsUnread`). From
# `KIND_INPUTS`: `checkpoint` is in checkpoint_json, `data` in data_json, `cuda` and `nvml` in system_json, and the
# attention in probe_json. `extra_json` holds every field with no column of its own: the replica observation and
# its launch (`replica_drift`), who skipped a step and whether the scaler applied it (`loss_scale_trouble`, and the
# steps `update_spike` and `stalled_weights` leave out), the clip calls (`update_spike`), the optimizer's ownership and the weights' dtypes
# (`stalled_weights`), and the capture's own words that a router, a gradient, a layer or an update could not be
# read (`moe_refused`, `grads_not_read`, `layers_not_read`, `update_not_read`), whose kinds then cannot say so:
# `moe_imbalance`, `starved_experts` and `grad_spike` are listed because those capture marks travel there. A
# router's token entropy (`token_entropy`, read by `routing_entropy_collapse`) and a probe's block signatures
# (`replica_probe`, compared across ranks by `replica_activation_mismatch`) have no column either. It
# also holds what a typed column could not hold (`flight._row`): a layer's or a router's
# field the struct has no place for, or one of a type it cannot hold, and an entry that is not an object
# (`_structs`: `non_finite` reads every number of a layer, the activation kinds and `moe_imbalance` their own
# fields); a map entry `_SPLIT` refuses, by its value's type or, on the sender's Arrow check, by its name (a lone
# surrogate) or an integer past the column's range (`grad_norms`, read by `non_finite`, `grad_spike` and
# `stalled_weights`; `update_rms`, `weight_norms`, `moe`, `moe_top_k`, `replica_spread`); a scalar the
# column holds only rounded or not at all (`_scalars`: an incident's logged values, no kind); and a whole value
# the column refuses, a bool, other text or an integer past a float (`ts`, `lr`, `grad_norm`, `grad_scale`,
# `data_wait` and the like), which every rule reads as absent already (`_carried`, `_finite`), so that no kind
# reads it there. `tests/test_column_kinds_proof.py` holds the table to every golden record set and shared case.
COLUMN_KINDS: dict[str, tuple[str, ...]] = {
    "extra_json": ("moe_imbalance", "starved_experts", "grad_spike", "update_spike", "stalled_weights",
                   "loss_scale_trouble", "activation_spike", "activation_drift", "dead_activations", "replica_drift",
                   "non_finite", "routing_entropy_collapse", "replica_activation_mismatch"),
    "probe_json": ATTN_KINDS,
    "data_json": ("resume_data_mismatch", "data_stalled", "epoch_order_repeated", "loss_mask_empty"),
    # resume_lr_change too (Dec 5, 2026): a load recorded inside an attempt decides where the rate is compared.
    "checkpoint_json": ("resume_incomplete", "resume_lr_change"),
    "system_json": ("memory_growth", "memory_pressure", "allocator_retries", "hardware_errors", "gpu_throttled"),
}
