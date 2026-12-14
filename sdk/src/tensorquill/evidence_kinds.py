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
from .evidence_frozen import FROZEN_RECORDS_NEEDED
from .evidence_system import INPUT_WINDOW, MEMORY_GROWTH_READINGS, SYSTEM_KINDS
from .evidence_common import (
    ACT_DRIFT_NEEDS, ACT_MIN_HISTORY, ACT_RECENT, ACT_WINDOW, ATTN_KINDS, ATTN_MIN_HISTORY, ATTN_SUSTAIN,
    ENTROPY_MIN_HISTORY, ENTROPY_SUSTAIN, OVERLOAD_MIN_HISTORY, SCALE_SKIP_RUN, SPIKE_MIN_HISTORY, SPIKE_SUSTAIN,
    STALL_STEPS, STARVE_WINDOW, UPDATE_WINDOW,
)


SERVER_KINDS = (
    "moe_imbalance", "starved_experts", "grad_spike", "update_spike", "stalled_weights", "repeated_steps",
    "loss_scale_trouble", "resume_lr_change", "resume_data_mismatch", "resume_incomplete", "data_stalled", "epoch_order_repeated",
    "loss_mask_empty", "resume_config_mismatch",
    "frozen_weights_changed",
    "reply_terminator_masked",
    "activation_spike", "activation_drift", "dead_activations", *ATTN_KINDS, "non_finite", "replica_drift",
    *SYSTEM_KINDS, "routing_entropy_collapse",
)
INCIDENT_CLASS_NAMES = ("invariant", "anomaly", "observation")
INCIDENT_CLASSES: dict[str, str] = {
    "moe_imbalance": "anomaly",
    "starved_experts": "anomaly",
    "grad_spike": "observation",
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
    "resume_config_mismatch": "observation",
    "frozen_weights_changed": "invariant",
    "reply_terminator_masked": "invariant",
    "duplicate_batches": "invariant",
    "activation_spike": "anomaly",
    "activation_drift": "anomaly",
    "dead_activations": "anomaly",
    "attention_collapse": "anomaly",
    "attention_uniform": "anomaly",
    "attention_logit_growth": "anomaly",
    "non_finite": "invariant",
    "replica_drift": "invariant",
    "memory_growth": "observation",
    "memory_pressure": "observation",
    "allocator_retries": "observation",
    "hardware_errors": "invariant",
    "gpu_throttled": "observation",
    "input_starvation": "observation",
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


def observation_kinds() -> frozenset[str]:
    """The kinds whose class is `observation`, read from `INCIDENT_CLASSES` when called."""
    return frozenset(kind for kind, found in INCIDENT_CLASSES.items() if found == "observation")


def no_compute_at_risk_kinds() -> frozenset[str]:
    """The kinds compute at risk passes over (Dec 13, 2026): the observations, which claim no failure, but a stalled
    job and a silent rank, observations too, since a hang is where device hours go while nothing is sent, and their
    compute at risk is counted as it was before (docs/adr/sdk-evidence/grad-spike-an-observation.md)."""
    return observation_kinds() - {"job_stalled", "rank_silent"}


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


KIND_CHECK_VALUES = ("checked", "not_configured", "unavailable")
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
    "resume_config": "a checkpoint load recorded with resume_config= (its saved and current configuration)",
    "frozen_check": "frozen_weights (frozen_check=)",
    "data_reply_endings": "data with reply-ending counts (reply_endings=)",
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
KIND_INPUTS: dict[str, str] = {
    "moe_imbalance": "moe", "starved_experts": "moe", "grad_spike": "grad_total",
    "update_spike": "update", "stalled_weights": "weight_check", "repeated_steps": "steps", "loss_scale_trouble": "loss_scale", "resume_lr_change": "lr",
    "resume_data_mismatch": "data_hash", "resume_incomplete": "checkpoint", "data_stalled": "data",
    "epoch_order_repeated": "data_hash", "loss_mask_empty": "data_loss_mask", "resume_config_mismatch": "resume_config", "frozen_weights_changed": "frozen_check", "reply_terminator_masked": "data_reply_endings", "activation_spike": "layers", "activation_drift": "layers",
    "dead_activations": "layers", "attention_collapse": "attention", "attention_uniform": "attention",
    "attention_logit_growth": "attention", "non_finite": "numbers", "replica_drift": "replica_spread",
    "memory_growth": "cuda", "memory_pressure": "cuda", "allocator_retries": "cuda", "hardware_errors": "nvml",
    "gpu_throttled": "nvml", "input_starvation": "data_wait", "routing_entropy_collapse": "token_entropy",
}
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
    "resume_config_mismatch": 1,
    "frozen_weights_changed": FROZEN_RECORDS_NEEDED,
    "reply_terminator_masked": 1,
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
_CHECK_KINDS: dict[str, tuple[str, ...]] = {
    "resume_lr": ("resume_lr_change",),
    "resume_data": ("resume_data_mismatch",),
    "resume_state": ("resume_incomplete",),
    "loss_mask_coverage": ("loss_mask_empty",),
    "resume_config": ("resume_config_mismatch",),
    "frozen_weights": ("frozen_weights_changed",),
    "reply_terminator_policy": ("reply_terminator_masked",),
    "reply_endings_unread": ("reply_terminator_masked",),
    "reply_endings_eligible": ("reply_terminator_masked",),
    "attention": ATTN_KINDS,
    "probe": ATTN_KINDS,
    "update_size": ("update_spike",),
    "flight_recorder": ("collective_hang", "collective_desync"),
    "traincheck": ("traincheck_violation",),
}
COLUMN_KINDS: dict[str, tuple[str, ...]] = {
    "extra_json": ("moe_imbalance", "starved_experts", "grad_spike", "update_spike", "stalled_weights",
                   "loss_scale_trouble", "activation_spike", "activation_drift", "dead_activations", "replica_drift",
                   "non_finite", "routing_entropy_collapse", "replica_activation_mismatch", "frozen_weights_changed"),
    "probe_json": ATTN_KINDS,
    "data_json": ("resume_data_mismatch", "data_stalled", "epoch_order_repeated", "loss_mask_empty",
                  "reply_terminator_masked"),
    "checkpoint_json": ("resume_incomplete", "resume_lr_change", "resume_config_mismatch"),
    "system_json": ("memory_growth", "memory_pressure", "allocator_retries", "hardware_errors", "gpu_throttled"),
}
