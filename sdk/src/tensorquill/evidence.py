"""Turn captured JSONL records into detector evidence and a Rerun recording.

The evidence dictionary uses the same schema as `experiments/moe-bakeoff`, so the stock
Rerun blueprint, `verify_rerun.py` and the Rune inspector can all read it directly, while
adding `incidents` for MoE routing imbalance, chronically starved experts, gradient
spikes, weights left unchanged by the optimizer, repeated step numbers, activation
spikes, drift and dead outputs, non-finite activations/gradients and cross-GPU
parameter drift.

Since Dec 6, 2026 most of the code lives in modules split from this one, each of which imports only
modules before it in this order: `evidence_common`, `evidence_kinds`, `evidence_records`,
`evidence_moe`, `evidence_steps`, `evidence_gradients`, `evidence_activations`, `evidence_trends`,
`evidence_weights`, `evidence_liveness`, `evidence_thresholds`, `evidence_checks`,
`evidence_status`, `evidence_replica`, `evidence_rank`, `evidence_all_ranks`, `evidence_watch`,
`evidence_summary`. This module keeps the rest and imports every name of theirs again, so
`tensorquill.evidence.<name>` finds each as before. A test that replaces a name for its duration
replaces it on each module whose code reads it.
"""

from __future__ import annotations

import argparse
import bisect
import contextvars
import copy
import hashlib
import inspect
import io
import json
import math
import os
import re
import secrets
import statistics
import sys
import threading
import time
import warnings
from array import array
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import manifest as _manifest
# A record's identity fields (WAVE_AF_CONTRACT.md, section 1): checked where records are loaded,
# before either engine is chosen, by lane F's one check (`identity.check`).
from .jsontext import loads as _json_loads
from .flight import COLUMNS_NOT_READ, JSON_OBJECT_COLUMNS, ColumnsNotRead, _encodable
from .identity import (
    MAX_EXPECTED_RANKS, MalformedRecordError, check as check_identity, in_file, in_list, in_part, is_scalar_record,
    plainly_valid,
)
from .sink import (
    MEMBER_MOST_BYTES,
    _inflate,
    beside_records,
    is_gzip_records,
    is_records_path,
    read_end_marker,
    read_members,
    read_records,
    records_lines,
    writers_block,
)
from .data_checks import (
    CHANGES_LISTED,
    DATA_STALL_STEPS,
    DataStalled,
    EpochOrder,
    ResumeState,
    resume_state_result,
    _hash as _batch_hash,
    _int as _data_int,
)
from .evidence_system import (
    INPUT_WINDOW,
    MEMORY_GROWTH_READINGS,
    SYSTEM_KINDS,
    describe_system,
    detect_memory_imbalance,
    latest_memory,
    SystemIncidents,
    _LatestMemory,
    _median,
    _number as _finite,
)
# runs.py imports from this module only inside its functions, so this import makes no cycle.
from .runs import rows_not_newer_note
from .kind_support import proven_words

from .evidence_common import (
    ACT_DEAD_RISE, ACT_DRIFT_FACTOR, ACT_DRIFT_NEEDS, ACT_MIN_HISTORY, ACT_RECENT, ACT_SPIKE_FACTOR, ACT_WINDOW,
    ALL_RANKS, ALL_RANKS_VIEW, ATTN_COLLAPSE_RATIO, ATTN_KINDS, ATTN_LOGIT_FACTOR, ATTN_MIN_HISTORY, ATTN_MODULES,
    ATTN_SUSTAIN, ATTN_UNIFORM, ATTN_UNIFORM_RISE, ATTN_WINDOW, DIVERSITY_DROP, DRIFT_TOLERANCE, ENTROPY_COLLAPSE_RATIO,
    ENTROPY_GAP, ENTROPY_MIN_HISTORY, ENTROPY_ROUTERS, ENTROPY_STEPS_SHOWN, ENTROPY_SUSTAIN, ENTROPY_WINDOW,
    NO_PEER_WORDS, OVERLOAD_JUMP, OVERLOAD_MIN_HISTORY, OVERLOAD_THRESHOLD, OVERLOAD_WINDOW, SCALE_FLOOR,
    SCALE_SKIP_RUN, SCORE_MIN_HISTORY, SCORE_SCALE, SPIKE_FACTOR, SPIKE_MIN_HISTORY, SPIKE_SUSTAIN, SPIKE_WINDOW,
    STALL_ONSETS, STALL_STEPS, STARVE_MIN_EXPECTED, STARVE_RATIO, STARVE_WINDOW, UNREAD_SPREAD_STEPS_KEPT, UPDATE_ALPHA,
    UPDATE_WINDOW, _INT64, _SCORE_WORDS, _ScalarContext, _UNCARRIED, _WIRE_NON_FINITE, _carried, _gradient_key,
    _held_spread_table, _held_update_sizes, _is_non_finite, _lr_list, _object, _rank_key, _rank_order, _rank_ranges,
    _recorded_diversity, _router_counts, _router_total, _spread_table, _spread_values, _unchanged_names, _weight_check,
    _wire_float, _with_score, layer_entries, robust_score, scalar_context, score_words,
)
from .evidence_kinds import (
    COLUMN_KINDS, INCIDENT_CLASSES, INCIDENT_CLASS_NAMES, INPUT_NEEDS, KIND_CHECK_VALUES, KIND_INPUTS, RECORDS_NEEDED,
    SERVER_KINDS, _CHECK_KINDS, _class_key, incident_class, with_classes,
)
from .evidence_records import (
    ATTEMPT_ORDER_FILE, _PART_NAME, _RANK_FOLDER, _SAMPLES_HERE, _SCALARS_NAME, _Superseded, _Tail, _WHOLE,
    _attempt_number, _attempt_place, _checked_part, _copies, _evidence_text, _json_text, _jsonl_lines, _load_counted,
    _newest_part, _newest_stamp, _other_rank_folder, _own_rank, _parquet_parts, _rank_dirs, _rank_folder, _read_part,
    _run_of, _sink_member_length, _whole_attempt, _whole_pieces, _write_evidence_text, _write_output,
    attempt_order_across, attempt_order_report, attempts_first_seen, check_one_run, default_evidence_path,
    in_attempt_order, json_safe, lines_left_out_line, load_records, merged_scalar_points, rank_number, read_jsonl,
    records_refusal, replace_atomically, resolve_attempts, resolve_attempts_across, run_of, scalar_points_in_order,
    scalar_series, set_apart_scalars, stored_attempt_order, superseded_rows, write_evidence,
)
from .evidence_moe import (
    ENTROPY_ABOVE, ENTROPY_CHECK, ENTROPY_PROBABILITIES_WORDS, MOE_KINDS, MOE_ROUTING_CHECK, MOE_SOURCE_WORDS,
    MOE_START_GRACE, NEGATIVE_COUNTS_SHOWN, _EntropySeries, _LastTopK, _MoeSamples, _MoeSource, _NegativeCounts,
    _RouterStarts, _RoutersRead, _RoutingEntropy, _Said, _StarvedFirsts, _StarvedMarks, _dead_experts_significant,
    _diversity_from_counts, _entropy_idle, _entropy_mean, _entropy_refusals, _flagged_sample, _jump_overloaded,
    _mark_starved, _moe_samples, _name_starting_state, _router_sizes, _router_top_k, _steps_words, _top_k_at_end,
    _top_k_entries, detect_starved_experts, effective_overload_threshold, moe_source, moe_source_words,
    refused_routers_entry, routers_not_read_entry, routers_not_read_not_checked, routers_refused,
)
from .evidence_steps import (
    PARTIAL_STEP_WORDS, RESUME_LR_TOLERANCE, SKIPPED_BY, _LossScale, _NO_ATTEMPT, _NonFinite, _RepeatedSteps, _ResumeLr,
    _SkippedUpdates, _compare_resume, _loss_scale_judged, _lr_values, _non_finite_gradients, partial_step,
    resume_lr_incident, skipped_by, skipped_updates,
)
from .evidence_gradients import (
    CLIP_GROUPS_NONE_REASON, CLIP_GROUPS_REASON, GRADS_NOT_READ_KINDS, GRADS_NOT_READ_NAMED, _Baseline, _GradSpikes,
    _UpdateSpikes, _clip_calls, _spiking_parameters, _split_totals, _update_spikes_judged, _weight_kind, _window_store,
    detect_grad_spikes, detect_update_spikes, grads_not_read_entry, grads_not_read_not_checked,
    name_gradients_not_judged, update_not_read_entry, update_spike_not_checked,
)
from .evidence_activations import (
    LAYERS_NOT_READ_KINDS, _ActivationAnomalies, _AttentionAnomalies, _AttentionSeries, _attention_hit,
    _attention_values, _first_in_forward_pass_leads, detect_activation_anomalies, detect_attention_anomalies,
    layers_not_read_entry, layers_not_read_not_checked, name_modules_not_judged,
)
from .evidence_trends import (
    HEAD_NUMBERS, MEASUREMENTS_LISTED, MEASUREMENT_BLOCKS, TREND_MIN_POINTS, _Measurements, _TrendSeries,
    _sorted_median, attention_trends, gradient_trend, head_logit_trends, robust_trend, update_trends, weight_jumps,
    weight_norm_trends,
)
from .evidence_weights import (
    BELOW_PRECISION_INCIDENT, BELOW_PRECISION_REASON, BELOW_PRECISION_SHOWN, BELOW_PRECISION_VALUES, SIXTEEN_BIT_DTYPES,
    _StallTrack, _StalledWeights, _class_not_read, _held_as_16bit, _joined_evidence, _optimizer_evidence,
    detect_stalled_weights,
)
from .evidence_liveness import (
    STACK_ODD_SHARE, _STACK_CAVEATS, _STOPPED_STATES, _capture_stopped_keys, _capture_stopped_text,
    _check_other_sources, _frame_key, _library_file, _main_frames, _missing_counted, _missing_listed, _missing_omitted,
    _progress_incidents, capture_stopped_step_words, detect_watchdog_incidents, group_stopped_stacks, rank_is_stopped,
    stack_signature, stuck_at,
)
from .evidence_thresholds import (
    BELOW_PRECISION_UNLISTED, THRESHOLD_DEFAULTS, THRESHOLD_NAMES, _count, _given_thresholds, _judged_thresholds,
    _off_default, _read_thresholds, _same_threshold, _same_value, _threshold_problem, _threshold_text,
    _thresholds_by_rank, _thresholds_moved, applied_thresholds, check_thresholds, thresholds_assumed, thresholds_line,
)
from .evidence_checks import (
    COLUMNS_NOT_READ_CHECK, CROSS_RANK_COLUMNS, KIND_NOTES, LIVENESS_KINDS, NOT_RAISED_LISTED, NOT_READ_ROWS_LISTED,
    REPORTED_NOTE, REPORTED_NOTES, UNREAD_RECORD_CHECK, _ColumnsUnread, _InputCounts, _NO_STATUS, _PARTIAL_CHECKS,
    _RowsUnread, _SERVER_STOPPED, _STATUS_NEEDS, _WHOLE_LISTS, _checkpoint_tensors_by_rank, _cross_unread,
    _cross_unread_check, _cross_unread_not_checked, _finite_number, _kinds_not_checked, _liveness_not_checked, _noted,
    _partial_check, _reported_kinds, _stopped_before_the_end, _unavailable, _unread_entry, _withheld_summary,
    _withheld_words, checked_counts, checked_line, checked_where_reported, checkpoint_tensors_block, input_counts,
    kind_checks, kind_history, kinds_by_value, other_kind_checks, records_needed,
)
from .evidence_status import (
    CAPTURE_STOPPED_LOOK, CAPTURE_STOPPED_WHY, EARLIER_ATTEMPT, FRESHNESS_WHY, LISTED_RANKS, MISSING_JUDGE_PENDING,
    MISSING_NO_JUDGE, MISSING_SERVER_STOPPED, RANK_STATES, REPEATS_NOT_SEEN, REPORT_GRACE_SECONDS, RUN_STATES,
    STATUS_RECHECK_BUDGET_SECONDS, STATUS_RECHECK_POLL_SECONDS, STATUS_RECHECK_SECONDS, STATUS_STALE_FACTOR, _AHEAD_MS,
    _EARLIEST_MS, _JUDGE_PENDING_WORDS, _LookedStatus, _STATUS_HEALTHY, _STATUS_LOOKS, _STATUS_UNREAD,
    _STATUS_WAIT_LEFT, _StatusAgeTracker, _StatusLooks, _capture_stopped_ranks, _clock_reason, _clock_said, _detection,
    _dropped_rows_said, _ended_stop, _file_mark, _kinds_judged, _looked, _missing_reason, _not_current_by_status,
    _per_rank_run_state, _rank_dropped_rows_said, _reason, _recheck_seconds, _refresh_seconds, _report_evidence,
    _report_freshness, _rows_not_newer, _rows_not_newer_said, _same_place, _status_age, _status_clock,
    _status_clock_off, _status_old_words, _stop_reason, _stop_said, _watchdog_beside, _written, capture_stopped_in,
    capture_stopped_words, freshness_block, freshness_text, judged_to_stop_words, newest_attempt, read_server_report,
    read_status_once, read_watchdog, run_state, run_state_line, status_age_seconds, status_time_ms, status_wait_budget,
)
from .evidence_replica import (
    REPLICA_NOT_COMPARED_LISTED, REPLICA_SETTINGS_LISTED, _BENCHMARK_SETTING, _DETERMINISTIC_SETTING, _NO_JUDGE_WORDS,
    _ReplicaDrift, _ReplicaObservations, _SETTINGS_COMPARED, _SETTINGS_LAST, _SETTINGS_POOL, _SETTINGS_POOLED,
    _SETTINGS_POOL_CAP, _SPREAD_NAMES, _WARN_ONLY_SETTING, _attributed_by_fingerprints, _attributed_by_signatures,
    _attribution, _compare_one_group, _extra_json_not_read, _fingerprint, _fold_replica, _json_key, _note_unread_over,
    _observation, _observation_read, _over_names, _over_tolerance, _pooled_settings, _replica_drift,
    _replica_from_status, _replica_gap, _replica_incident, _replica_judged, _replica_object, _replica_place,
    _replica_reason, _replica_step_compared, _same_leaves, _settings_compared, _settings_of, _settings_said,
    _settings_table, _spread_scope, _status_says_no_judge, compare_replicas, detect_replica_drift, replica_across_ranks,
    replica_kind_check, replica_line, replica_not_checked,
)
from .evidence_rank import (
    RankJudge, START_OVER, _AFTER_CAPTURE_STOPPED, _BUILD_OPTIONS, _arrival_mark, _build_evidence, _records_file,
    _whole_run_fact, build_evidence, with_run_end, with_writers,
)
from .evidence_all_ranks import (
    ALL_RANKS_VIEW_VERSION, CHECKED_LINE_KINDS, RANK_BLOCKS, _CROSS_RANK_NEEDS, _DATA_KIND, _MEMORY_KIND, _RankMemory,
    _STATUS_INCIDENT_KINDS, _activation_line, _all_ranks_evidence, _all_ranks_freshness, _all_ranks_kind_checks,
    _all_ranks_reported, _all_ranks_run_state, _all_ranks_source, _all_ranks_status_file, _all_ranks_whole,
    _cross_rank_check, _discover_rank_folders, _earlier_attempt_looks, _fold_activation, _group_incidents,
    _head_trends_by_rank, _incident_identity, _look_at_ranks, _not_checked_by_rank, _on_ranks, _rank_blocks, _rank_look,
    _ranks_by_value, _ranks_compared, _ranks_without_folder, _run_below_precision, _run_check, _run_names_not_judged,
    _run_parameters_not_judged, _run_starting_state, _skipped_updates_by_rank, _some, _without_scalars, _worst_value,
    activation_across_ranks, all_ranks_checked_line, all_ranks_evidence, all_ranks_kinds, combine_rank_evidence,
    run_kind_checks, stated_kind_checks,
)
from .evidence_watch import (
    _INCREMENTAL_WATCH, _Incremental, _grace_alert_key, _omitted_stamp, _other_sources_stamp, _same_record, _stat_key,
    _status_stamp, check_interval, watch, watch_all_ranks,
)
from .evidence_summary import (
    SUMMARY_PARTIAL_LINES, TENSORS_NAMED, _NO_RANK_NAMED, _PLACED_FROM, _SampleLookup, _TABLE_LOOKUP, _TENSOR_WORDS,
    _all_ranks_summary, _attribution_words, _class_line, _classed_words, _describe, _describe_attention,
    _describe_stream, _describe_stuck, _expert_load_text, _finding_words, _group_line, _how_stopped, _leading_start,
    _legend, _lost_text, _missing_sample, _moe_lines, _moe_when, _num, _percent, _proven_lines, _routed_by_router,
    _scalar_lines, _settings_words, _source_lines, _starved_line, _tensor_words, _where, below_precision_line,
    expert_load_table, first_incident, incident_line, incident_summary, optimizer_words, rank_not_checked, run_end_line,
    stopped_stacks_line,
)


MISSING_COLOR = (48, 54, 64)
DEAD_COLOR = (236, 84, 99)
OVERLOADED_COLOR = (255, 190, 94)
STARVED_COLOR = (170, 120, 240)
# An expert with no tokens in this sample that no detector flagged, for example a
# transient gap in a healthy layer.
IDLE_COLOR = (150, 158, 170)


def routing_colors(sample: Mapping[str, Any], expert_count: int | None = None):
    """RGB colors per expert matching the bake-off status heatmap.

    Missing or skipped router samples (and padded columns when routers have mixed expert
    counts) render as neutral slate gray `MISSING_COLOR` instead of dead-expert red. Only
    experts the detector listed in `sample["dead"]` are red. Experts starved over the
    trailing window are `STARVED_COLOR`, and other zero-token experts are `IDLE_COLOR`.
    """
    counts = sample.get("counts", ())
    target = expert_count if expert_count is not None else len(counts)
    tokens = int(sample.get("routed_tokens") or 0)
    if sample.get("missing") or tokens <= 0:
        for _ in range(target):
            yield MISSING_COLOR
        return
    overloaded = set(sample.get("overloaded", ()))
    dead = set(sample.get("dead", ()))
    starved = set(sample.get("starved", ()))
    for expert, count in enumerate(counts, 1):
        if expert in dead:
            yield DEAD_COLOR
        elif expert in overloaded:
            yield OVERLOADED_COLOR
        elif expert in starved:
            yield STARVED_COLOR
        elif count == 0:
            yield IDLE_COLOR
        else:
            intensity = min(1.0, 100.0 * (count / tokens))
            yield (21 + int(15 * intensity), 44 + int(40 * intensity), 65 + int(54 * intensity))
    for _ in range(max(0, target - len(counts))):
        yield MISSING_COLOR


def export_rerun(
    evidence: Mapping[str, Any],
    path: str | Path,
    *,
    records: Iterable[Mapping[str, Any]] | None = None,
    attempt_order: Mapping[tuple[str, Any], Iterable[Any]] | None = None,
) -> Path:
    """Write `evidence` (and optional Tier 0 `records`) to a Rerun `.rrd` with blueprint.

    At one step, of two attempts' scalar-only points the later attempt's is logged
    (`scalar_points_in_order`): later as `attempt_order` gives each rank's attempts (oldest first,
    by `(run_id, rank)`; `attempts_first_seen` of every record read, before any was resolved away),
    else as the attempts first appear in `records`, training records among them.

    Raises `compact.SamplesOmitted` for compact evidence that left steps out: the recording
    would show the kept windows as if they were the run."""
    from .compact import require_all_samples

    require_all_samples(evidence, "a Rerun recording")
    import numpy as np
    import rerun as rr
    import rerun.blueprint as rrb

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hit = first_incident(evidence)
    incident_layer = hit["layer"] if hit is not None else 1
    run_id = str(evidence.get("run_id") or "tensorquill-run")

    rr.init("tensorquill", recording_id=run_id)
    # Let go of the recording however this ends: a failure part way must not leave the
    # process's recording open on a half-written file (DET-14, Nov 19, 2026).
    try:
        rr.save(out_path)
        rr.log("/incident/summary", rr.TextDocument(incident_summary(evidence)), static=True)

        all_samples = list(evidence.get("samples", ()))
        steps = sorted({int(sample["step"]) for sample in all_samples})
        layer_count = int(evidence.get("layer_count") or max((int(s["layer"]) for s in all_samples), default=0))
        expert_count = int(
            evidence.get("expert_count")
            or max((len(s.get("counts", ())) for s in all_samples), default=0)
        )
        by_key = {(int(sample["step"]), int(sample["layer"])): sample for sample in all_samples}

        tabs = []
        if steps and layer_count > 0 and expert_count > 0:
            tabs.append(
                rrb.Horizontal(
                    rrb.Tabs(
                        rrb.Spatial2DView(origin="/routing/status", name="Routing status by layer and expert"),
                        rrb.TensorView(origin="/routing/share", name="Raw routing share"),
                    ),
                    rrb.Vertical(
                        rrb.TextDocumentView(
                            origin="/incident/expert_load", name=f"Layer {incident_layer:02} expert load"
                        ),
                        rrb.TimeSeriesView(origin="/routing/layers", name="Router diversity by layer"),
                        row_shares=[3, 2],
                    ),
                    name="MoE routing",
                )
            )
            # Every step, the first among them: a one-step recording has its table too (DET-14).
            # The tables read one lookup of the samples, made here (lane AD11).
            looked_up = _TABLE_LOOKUP.set(_SampleLookup(evidence))
            try:
                for step in steps:
                    rr.set_time("training_step", sequence=step)
                    rr.log(
                        "/incident/expert_load",
                        rr.TextDocument(
                            expert_load_table(evidence, step, incident_layer),
                            media_type=rr.MediaType.MARKDOWN,
                        ),
                    )
            finally:
                _TABLE_LOOKUP.reset(looked_up)
            for layer in range(1, layer_count + 1):
                rr.log(
                    f"/routing/layers/layer-{layer:02}",
                    rr.SeriesPoints(names=[f"Layer {layer:02}"]),
                    static=True,
                )
            for step in steps:
                rr.set_time("training_step", sequence=step)
                step_samples = [
                    by_key.get((step, layer)) or _missing_sample(step, layer, expert_count)
                    for layer in range(1, layer_count + 1)
                ]
                shares = np.full((layer_count, expert_count), np.nan, dtype=np.float32)
                for row_idx, sample in enumerate(step_samples):
                    tokens = int(sample.get("routed_tokens") or 0)
                    if not sample.get("missing") and tokens > 0:
                        counts = np.asarray(sample["counts"], dtype=np.float64)
                        n = min(len(counts), expert_count)
                        shares[row_idx, :n] = (counts[:n] / tokens).astype(np.float32)
                rr.log(
                    "/routing/share",
                    rr.Tensor(shares, dim_names=("layer", "expert"), value_range=(0.0, 0.36)),
                )
                colors = np.array(
                    [list(routing_colors(sample, expert_count)) for sample in step_samples],
                    dtype=np.uint8,
                )
                rr.log(
                    "/routing/status",
                    rr.Image(
                        bytes=colors.tobytes(),
                        width=expert_count,
                        height=layer_count,
                        color_model="RGB",
                        datatype=np.uint8,
                        magnification_filter="Nearest",
                    ),
                )
                for sample in step_samples:
                    diversity = sample.get("diversity")
                    if not sample.get("missing") and sample.get("routed_tokens", 0) > 0 and diversity is not None:
                        rr.log(
                            f"/routing/layers/layer-{sample['layer']:02}",
                            rr.Scalars(float(diversity)),
                        )

        activation_paths: dict[str, set[str]] = {}
        training_paths: dict[str, str] = {}
        logged_paths: dict[str, str] = {}
        probe_hist: dict[str, str] = {}
        probe_maps: dict[str, str] = {}
        probe_series = False
        probe_invalid = [False]
        if records is not None:
            # Scalar-only records are set apart: none is a training step (WAVE_AL_CONTRACT.md section 4.6).
            # Each of their points is logged under `/logged/<name>` at its step, after the training
            # records', and stands over a training record's value at that step (Q6 a).
            records = list(records)
            order = attempt_order if attempt_order is not None else attempts_first_seen(records)
            records, scalar_only = set_apart_scalars(records)
            standing: dict[str, dict[int, Any]] = {}
            for point in scalar_points_in_order(scalar_only, order=order):
                for name, val in (point.get("scalars") or {}).items() if isinstance(point.get("scalars"), Mapping) else ():
                    if val is not None:
                        standing.setdefault(str(name), {})[int(point["step"])] = val
            overridden = {name: set(at) for name, at in standing.items()}
            for record in records:
                rr.set_time("training_step", sequence=int(record["step"]))
                grad_norm = _finite(record.get("grad_norm"))
                if grad_norm is not None:
                    rr.log("/training/grad_norm", rr.Scalars(grad_norm))
                    training_paths["/training/grad_norm"] = "Gradient norm"
                clip_norm = _finite(record.get("clip_grad_norm"))
                if clip_norm is not None:
                    rr.log("/training/clip_grad_norm", rr.Scalars(clip_norm))
                    training_paths["/training/clip_grad_norm"] = "Pre-clipping gradient norm"
                weights = [v for v in _object(record, "weight_norms").values() if _finite(v) is not None]
                if weights:
                    rr.log("/training/weight_norm", rr.Scalars(math.sqrt(sum(v * v for v in weights))))
                    training_paths["/training/weight_norm"] = "Weight norm"
                lr = record.get("lr")
                if isinstance(lr, list) and lr and _carried(lr[0]):
                    rr.log("/training/lr", rr.Scalars(float(_wire_float(lr[0]))))
                    training_paths["/training/lr"] = "Learning rate"
                scale = _finite(record.get("grad_scale"))
                if scale is not None:
                    rr.log("/training/grad_scale", rr.Scalars(scale))
                    training_paths["/training/grad_scale"] = "Loss scale"
                if "step_skipped" in record:
                    rr.log("/training/step_skipped", rr.Scalars(float(bool(record["step_skipped"]))))
                    training_paths["/training/step_skipped"] = "Update skipped (by the loss scaler or the caller)"
                for name, val in _object(record, "scalars").items():
                    if int(record["step"]) in overridden.get(name, ()):
                        continue  # a scalar-only record's point stands at this step (Q6 a)
                    value = _finite(val)
                    if value is not None:
                        entity = _logged_entity(rr, str(name))
                        rr.log(entity, rr.Scalars(value))
                        logged_paths[entity] = name
                probe = record.get("probe")
                if probe and isinstance(probe, Mapping):
                    probe_series |= _log_probe(rr, probe, probe_hist, probe_maps, probe_invalid)
                for layer_name, stats in layer_entries(record):
                    for key, val in stats.items():
                        val = _finite(val)  # a bool is no value, as the column refuses one (DET-16)
                        if val is not None:
                            entity = (f"/layers/{rr.escape_entity_path_part(str(layer_name))}"
                                      f"/{rr.escape_entity_path_part(str(key))}")
                            rr.log(entity, rr.Scalars(val))
                            activation_paths.setdefault(key, set()).add(entity)
            for name, at in standing.items():
                entity = _logged_entity(rr, name)
                for step, val in sorted(at.items()):
                    value = _finite(val)
                    if value is not None:
                        rr.set_time("training_step", sequence=step)
                        rr.log(entity, rr.Scalars(value))
                        logged_paths[entity] = name

        if activation_paths:
            labels = {
                "abs_max": "Peak magnitude", "mean": "Mean", "std": "Standard deviation",
                "zero_frac": "Zero fraction",
            }
            activation_views = [
                rrb.TimeSeriesView(origin="/layers", contents=sorted(paths), name=labels.get(key, key))
                for key, paths in sorted(activation_paths.items(), key=lambda item: item[0] != "abs_max")
            ]
            tabs.append(rrb.Tabs(*activation_views, name="Activations"))
        if training_paths:
            tabs.append(rrb.Tabs(*(
                rrb.TimeSeriesView(origin=entity, name=name)
                for entity, name in sorted(training_paths.items())
            ), name="Optimizer"))
        if probe_series or probe_hist or probe_maps:
            probe_views = []
            if probe_series:
                probe_views += [
                    rrb.TimeSeriesView(origin="/probe/max_logit", name="Largest attention logit"),
                    rrb.TimeSeriesView(origin="/probe/entropy", name="Attention entropy (share of maximum)"),
                ]
            if probe_invalid[0]:
                probe_views.append(rrb.TimeSeriesView(origin="/probe/invalid_rows", name="Attention rows with NaN or Inf"))
            probe_views += [rrb.BarChartView(origin=e, name=f"Histogram {n}") for e, n in probe_hist.items()]
            probe_views += [rrb.TensorView(origin=e, name=f"Attention {n}") for e, n in probe_maps.items()]
            tabs.append(rrb.Tabs(*probe_views, name="Probe"))
        if logged_paths:
            tabs.append(rrb.Tabs(*(
                rrb.TimeSeriesView(origin=entity, name=name)
                for entity, name in sorted(logged_paths.items(), key=lambda item: item[1])
            ), name="Logged"))

        summary = rrb.TextDocumentView(origin="/incident/summary", name="Training incidents")
        layout = rrb.Vertical(summary, rrb.Tabs(*tabs), row_shares=[1, 4]) if tabs else summary
        rr.send_blueprint(rrb.Blueprint(layout, collapse_panels=True))
    finally:
        rr.disconnect()
    return out_path


def _log_probe(
    rr: Any, probe: Mapping[str, Any], hist_paths: dict, map_paths: dict, invalid_series: list[bool]
) -> bool:
    """Log one probe pass: per-block histograms, attention maps, and per-layer attention
    logit and entropy series. Returns whether any series was logged."""
    import numpy as np

    # A part of the probe that is not what it should be is not logged, and never raised on (BUG-12).
    for layer, hist in _object(probe, "histograms").items():
        if not isinstance(hist, Mapping):
            continue
        counts = hist.get("counts")
        lo, hi = _finite(hist.get("lo")), _finite(hist.get("hi"))
        if not isinstance(counts, list) or not counts or lo is None or hi is None:
            continue
        if any(_finite(count) is None for count in counts):
            continue
        width = (hi - lo) / len(counts)
        entity = f"/probe/histograms/{rr.escape_entity_path_part(layer)}"
        rr.log(entity, rr.BarChart(
            np.asarray(counts, dtype=np.float64),
            abscissa=lo + width * (np.arange(len(counts)) + 0.5),
            widths=np.full(len(counts), width, dtype=np.float32),
        ))
        hist_paths[entity] = layer
    series = False
    for layer, att in _object(probe, "attention").items():
        if not isinstance(att, Mapping):
            continue
        part = rr.escape_entity_path_part(str(layer))
        logits = [v for v in (_finite(x) for x in _listed(att.get("max_logit"))) if v is not None]
        if logits:
            rr.log(f"/probe/max_logit/{part}", rr.Scalars(max(logits)))
            series = True
        shares = [v for v in (_finite(x) for x in _listed(att.get("entropy_share"))) if v is not None]
        if not shares and _finite(att.get("max_entropy")):
            # Probe records from before `entropy_share`: entropy over the log of all keys.
            top = float(att["max_entropy"])
            shares = [v / top for v in (_finite(x) for x in _listed(att.get("entropy"))) if v is not None]
        if shares:
            rr.log(f"/probe/entropy/{part}", rr.Scalars(sum(shares) / len(shares)))
            series = True
        invalid_rows = _finite(att.get("invalid_rows"))
        if invalid_rows:
            # NaN or Inf attention scores: a numerical failure, kept apart from entropy.
            rr.log(f"/probe/invalid_rows/{part}", rr.Scalars(invalid_rows))
            invalid_series[0] = True
        if att.get("map"):
            try:
                values = np.asarray(att["map"], dtype=np.float32)
            except (TypeError, ValueError):
                continue  # not a table of numbers
            if values.ndim != 2:
                continue
            entity = f"/probe/attention/{part}"
            rr.log(entity, rr.Tensor(values, dim_names=("query", "key")))
            map_paths[entity] = layer
    return series


def _logged_entity(rr: Any, name: str) -> str:
    """The `/logged/...` entity of a logged scalar's name: one entity for each name (BUG-28). A name
    whose `/`-separated parts are all non-empty is that path, each part escaped, as before
    (`train/loss` is `/logged/train/loss`). A name with an empty part (`/loss`, `a//b`, `loss/`) is
    one escaped part, its `/` kept inside it, so it never meets another name's path: before, the
    empty parts were dropped and `/loss` was `loss`'s entity."""
    parts = name.split("/")
    if all(parts):
        return "/logged/" + "/".join(rr.escape_entity_path_part(part) for part in parts)
    return "/logged/" + rr.escape_entity_path_part(name)


def _listed(value: Any) -> list[Any]:
    """`value` when it is a list, else an empty one."""
    return value if isinstance(value, list) else []


def _rank_argument(value: str) -> int | str:
    if value == ALL_RANKS:
        return ALL_RANKS
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is neither a rank number nor 'all'") from None


def _main_all_ranks(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """`--rank all`: the all-ranks view, kept up to date with `--watch` and written once without."""
    if args.rerun is not None:
        parser.error("--rank all cannot be combined with --rerun: a Rerun recording is one rank's steps; "
                     "use --rank N (a rank number) with --rerun")
    if args.recompute:
        parser.error("--rank all cannot be combined with --recompute: it would run the detectors here for every rank, "
                     "one after another, on every change; recompute one rank with --rank N --watch --recompute")
    shown: list[str] = []

    def report(evidence: dict[str, Any], path: Path) -> None:
        summary, state = incident_summary(evidence), run_state_line(evidence)
        if [summary, state] != shown:
            shown[:] = [summary, state]
            print(summary)
            if state:
                print(state)
        print(f"updated {path}" if args.watch else f"wrote evidence -> {path}", flush=True)

    if args.watch:
        print(f"watching every rank of {args.input} every {args.interval:g} s; Ctrl-C to stop", flush=True)
    try:
        written = watch(
            args.input, args.output, interval=args.interval, rank=ALL_RANKS, polls=None if args.watch else 1,
            on_update=report, report_grace=args.report_grace, **args.thresholds,
            flight_recorder=args.flight_recorder, flight_recorder_prefix=args.flight_recorder_prefix,
            traincheck=args.traincheck, compact_window=args.compact_window, trigger=args.trigger,
        )
    except MalformedRecordError:
        raise  # said by `main`, never as a usage error (this view reads no step record today)
    except ValueError as error:
        parser.error(str(error))
    if written is None and not args.watch:
        raise SystemExit(f"no rank=<n> folder under {args.input} and no watchdog.json: nothing to show")


def _records_folder_file(source: Path, rank: int | None, parser: argparse.ArgumentParser) -> Path:
    """For a folder of records files as `tensorquill.init` writes them (`tensorquill-out`, `runs.records_folder_runs`):
    the records file of its run written to last that the command reads, said in one line on standard output with
    the run, the rank and the other runs and ranks there. The rank is `rank` when given (a usage error
    when the run has no file of it), else rank 0, else the lowest the run has. Any other input, a store's
    folders among them, is returned as given."""
    from .runs import records_folder_runs

    runs = records_folder_runs(source)
    if not runs:
        return source
    run, files = runs[0], runs[0]["files"]
    ranks = sorted(files)
    held = f"rank{'s' if len(ranks) > 1 else ''} {_rank_ranges(ranks, 8)}"
    if rank is not None and rank not in files:
        parser.error(f"the run written to last in {source}, {run['run_id']}, has records of {held}, not of "
                     f"rank {rank}: choose a rank it has with --rank N, or pass a records file")
    chosen = rank if rank is not None else 0 if 0 in files else ranks[0]
    among = (f"of {len(runs)} runs in {source}, the one written to last; python -m tensorquill runs {source} lists them"
             if len(runs) > 1 else f"the only run in {source}")
    other = (f"; it has records of {held}: choose another with --rank N"
             if rank is None and len(ranks) > 1 else "")
    print(f"reading run {run['run_id']}, rank {chosen}: {files[chosen]} ({among}{other})", flush=True)
    return Path(files[chosen])


def _say_nothing_read(source: Path) -> None:
    """On standard error, for a folder the command read nothing from that is none of the folders it reads:
    what was found there and what to pass. A store's folders (one that holds `runs/`, a run folder, a
    `rank=<n>` folder, or a `runs/` folder of run folders) are not said of: a store before its first part
    is read as it was. Never raises."""
    try:
        from .runs import _is_run_folder

        if not source.is_dir() or (source / "runs").is_dir() or _is_run_folder(source) or _own_rank(source) is not None:
            return
        if any(entry.is_dir() and _is_run_folder(entry) for entry in source.iterdir()):
            return
        print(f"tensorquill: nothing was read from {source}: it holds no records file (<run_id>.rank<N>.jsonl, which "
              "tensorquill.init writes under tensorquill-out/), no Parquet part and no run of a server's store. Pass a "
              "records file, the folder that holds them, or a store's runs/<run_id> folder; python -m tensorquill runs "
              "<folder> lists the runs a folder or a store holds.", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001  a hint never changes what the command does
        pass


def main() -> None:
    """`python -m tensorquill` and the `tensorquill` console script. An input holding a record whose
    identity field is not valid (`MalformedRecordError`, WAVE_AF_CONTRACT.md, section 1) ends the
    command with status 2 and one line, `tensorquill: error: <what, and where>`, and no traceback,
    for every verb: nothing was judged and no evidence file was written, except by `--watch` after its first
    write, which first replaces its evidence file with one that says nothing from that record on is judged
    (`watch`)."""
    try:
        _main()
    except MalformedRecordError as error:
        print(f"tensorquill: error: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None


def _main() -> None:
    # Two verbs come before the path: `runs` (list the runs of a folder or store) and `compare`.
    # The first argument alone decides, whatever is on disk, so the same command means the same
    # thing everywhere; a file or folder with one of those names is read as `./runs` or
    # `./compare`. Both `python -m tensorquill` and the `tensorquill` console script come here.
    if len(sys.argv) > 1 and sys.argv[1] in ("runs", "compare"):
        from . import runs as _runs

        _runs.main(sys.argv[1], sys.argv[2:])
        return
    # `serve`: the server as a child and the Python detectors judging its store (since Nov 30, 2026).
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        from .judge import serve_main

        raise SystemExit(serve_main(sys.argv[2:]))
    # `send`: a run's records files sent to a server after the run (`send.py`, since Dec 4, 2026).
    if len(sys.argv) > 1 and sys.argv[1] == "send":
        from .runs import _note_shadowed
        from .send import main as send_main

        _note_shadowed("send")
        raise SystemExit(send_main(sys.argv[2:]))
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Four verbs take the place of the path: `python -m tensorquill runs <folder or store>` lists the "
        "runs there by project, `python -m tensorquill compare A B` compares runs given by ID or name, "
        "`python -m tensorquill serve <server flags>` starts tensorquill-server with the Python detectors judging "
        "its store, and `python -m tensorquill send [<records file or folder> ...] --endpoint URL` sends a run's "
        "records files to a server after the run (each has its own --help). A file or folder named `runs`, "
        "`compare`, `serve` or `send` is read as ./runs, ./compare, ./serve or ./send.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="captured .jsonl (or .jsonl.gz) file from tensorquill.init, or the folder that holds them "
        "(tensorquill-out: the run written to last is read, rank 0 unless --rank N), or a directory of Parquet parts "
        "written by tensorquill-server (runs/<run_id>, or a rank=<rank> directory in it; "
        "the run directory with --rank all)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="path to write viewer-neutral evidence JSON (default: <input>.evidence.json, "
        "or <run_id>.evidence.json for a directory, <run_id>.all-ranks.evidence.json with --rank all)",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="keep running: re-read the input when it grows and replace the evidence file "
        "(with --rank all: every rank's report and the run's status)",
    )
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between looks with --watch")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="with --watch on a server's store: do not use the incidents.json the server keeps for the rank; "
        "read the parts and run the detectors here (slower; gives per-step samples). One rank at a time: not with "
        "--rank all",
    )
    parser.add_argument(
        "--report-grace",
        type=float,
        default=REPORT_GRACE_SECONDS,
        help="with --watch on a server's store: seconds the server's report may stay behind the stored parts "
        "before it is called stale and the detectors run here (default: 30; a judge started on a store it has not "
        "judged reads each rank from its first part first: 10.7 s for one rank of 6,500 Granite records, measured on an "
        "M1 Pro on Nov 30, 2026). With --rank all it is kept for each "
        "rank, and a stale rank is listed as unknown instead",
    )
    parser.add_argument(
        "--rank",
        type=_rank_argument,
        help="the rank to read (default: rank 0 for a directory holding several ranks), or 'all' for the all-ranks "
        "view of a run folder in a server's store (runs/<run_id>): one evidence file for every rank, taken from "
        "each rank's incidents.json and the run's watchdog.json, with identical incidents grouped across ranks and "
        "ranks whose report is not current listed as unknown. It reads no part and runs no detector, so it works "
        "with or without --watch (one look without) and cannot be combined with --recompute or --rerun; a "
        "threshold option given with it must be the one each rank's server applied; "
        "its default output is <run_id>.all-ranks.evidence.json",
    )
    parser.add_argument("--rerun", type=Path, help="optional path to write a Rerun .rrd file "
                        "(one rank's steps: not with --rank all)")
    parser.add_argument(
        "--flight-recorder",
        type=Path,
        help="directory of PyTorch Flight Recorder dumps (one pickle per rank): the first stuck or "
        "mismatched collective becomes an incident (PyTorch 2.10 or later)",
    )
    parser.add_argument(
        "--traincheck",
        type=Path,
        help="TrainCheck's violations_summary.json, or the results directory traincheck-check wrote: "
        "its violated invariants become one incident",
    )
    parser.add_argument("--flight-recorder-prefix", help="common start of the dump file names, if PyTorch cannot infer it")
    # The five detector thresholds. None of them has a value until it is typed: the detectors
    # run here with the defaults named below, and a server's report is taken with the values the
    # server applied (`tensorquill-server --thresholds`), which the evidence lists.
    parser.add_argument(
        "--overload-threshold",
        type=float,
        help="base assignment-share threshold for top-1 and top-2 routers (default: 0.35). Reading a server's "
        "report, this and the threshold options below default to what the server applied; one given here that differs "
        "from it makes the report `other_thresholds`",
    )
    parser.add_argument(
        "--drift-tolerance",
        type=float,
        help="largest spread of a replicated parameter's fingerprints across GPUs that is not replica drift "
        "(default: 1e-6)",
    )
    parser.add_argument(
        "--starve-window",
        type=int,
        help="samples of a router over which each expert's assignments are summed for starved experts (default: 50)",
    )
    parser.add_argument(
        "--starve-ratio",
        type=float,
        help="an expert is starved when its share over that window is below this fraction of an even share "
        "(default: 0.1)",
    )
    parser.add_argument(
        "--update-window",
        type=int,
        help="how many of the last step-to-step changes of the update size make the baseline of update_spike (default: 100)",
    )
    parser.add_argument(
        "--below-precision",
        choices=BELOW_PRECISION_VALUES,
        help="what a stall of a weight held as a 16-bit float (BF16 or float16) is: shown (the default) lists it under "
        "kind_checks.stalled_weights.below_precision with its reason, an update below the weight's precision, and it "
        "neither marks the run unhealthy nor fires --on-incident or --webhook; incident makes it a stalled_weights "
        "incident, as every other stall is. Reading a server's report, it defaults to what the judge applied",
    )
    from . import compact as _compact, trigger as _trigger

    _compact.add_arguments(parser)
    _trigger.add_arguments(parser)
    args = parser.parse_args()
    args.compact_window = _compact.window_from_args(args)  # None: the full file
    args.trigger = _trigger.from_args(args, parser)  # None without --on-incident or --webhook
    args.thresholds = _given_thresholds(vars(args))  # only the ones typed
    try:
        check_thresholds(**args.thresholds)  # a usage error, never a traceback
        if args.watch:
            check_interval(args.interval)
    except ValueError as error:
        parser.error(str(error))

    if args.rank != ALL_RANKS:
        args.input = _records_folder_file(args.input, args.rank, parser)
    if args.output is not None and (is_records_path(args.output) or (
            args.output.exists() and args.input.exists() and args.output.samefile(args.input))):
        parser.error(f"-o {args.output} names a records file or the input: the evidence is never written over records")
    if args.rank == ALL_RANKS:
        _main_all_ranks(args, parser)
        return
    rank = args.rank
    announced_rank = False
    if rank is None and args.input.is_dir() and len(list(args.input.glob("rank=*"))) > 1:
        rank = 0  # the detectors read one rank's steps
        announced_rank = True
        print("several ranks here; reading rank 0 (choose another with --rank N, or every rank with --rank all)")
    if args.watch:
        if args.rerun is not None:
            parser.error("--rerun cannot be combined with --watch")
        shown: list[str] = []

        def report(evidence: dict[str, Any], path: Path) -> None:
            nonlocal announced_rank
            if args.rank is None and not announced_rank and len(_rank_dirs(args.input)) > 1:
                announced_rank = True
                print("several ranks here; reading rank 0 (choose another with --rank N, or every rank with --rank all)")
            summary, state = incident_summary(evidence), run_state_line(evidence)
            if [summary, state] != shown:
                shown[:] = [summary, state]
                print(summary)
                if state:
                    print(state)
            print(f"updated {path}", flush=True)

        print(f"watching {args.input} every {args.interval:g} s; Ctrl-C to stop", flush=True)
        watch(
            args.input, args.output, interval=args.interval, rank=rank,
            default_rank=0 if rank is None else None, on_update=report,
            server_reports=not args.recompute, report_grace=args.report_grace, **args.thresholds,
            flight_recorder=args.flight_recorder, flight_recorder_prefix=args.flight_recorder_prefix,
            traincheck=args.traincheck, compact_window=args.compact_window, trigger=args.trigger,
        )
        return

    # A file is read whole and its rank picked by `build_evidence`, which then says which ranks the
    # file held (L21); a directory is read a rank at a time, as before.
    whole_file = not args.input.is_dir()
    # The scalar-only records are read for the Rerun export's series (section 4.6) and, in a file,
    # for the check that the rank's records are of one run, theirs included (BUG-29).
    every, left_out = _load_counted(args.input, None if whole_file else rank, scalars=whole_file or args.rerun is not None)
    if not every and not left_out and not whole_file:
        _say_nothing_read(args.input)
    records, scalar_only = set_apart_scalars(every)
    held = sorted({int(r.get("rank", 0)) for r in records})
    if whole_file and rank is None and len(held) > 1:
        parser.error(f"{args.input} holds ranks {_rank_ranges(held, 8)}: choose one with --rank N (the evidence is one "
                     "rank's), or compare every rank with python -m tensorquill compare")
    judged = rank if rank is not None else held[0] if len(held) == 1 else None
    own = records if rank is None else [r for r in records if r.get("rank", 0) == rank]
    try:
        # A usage error, never a traceback.
        check_one_run([*own, *(r for r in scalar_only if judged is None or r.get("rank", 0) == judged)])
    except ValueError as error:
        parser.error(str(error))
    # One look: a status whose time disagrees with this reader's clock is watched a moment (`read_status_once`).
    beside = _watchdog_beside(args.input)
    looked = read_status_once(beside)
    evidence = build_evidence(
        records, rank=rank, **args.thresholds, watchdog=looked if looked is not None else beside,
        flight_recorder=args.flight_recorder, flight_recorder_prefix=args.flight_recorder_prefix,
        traincheck=args.traincheck, run_manifest=args.input, records_file=args.input,
    )
    if left_out:
        evidence["lines_left_out"] = left_out
    out_json = _write_output(
        evidence, args.output or default_evidence_path(args.input, records), args.output is not None,
        args.compact_window,
    )
    print(incident_summary(evidence))
    print(run_state_line(evidence))
    print(f"wrote {'evidence' if args.compact_window is None else 'compact evidence'} -> {out_json}")
    if args.rerun is not None:
        # The judged rank's records: another rank's scalar-only points are not this recording's.
        exported = [r for r in every if judged is None or r.get("rank", 0) == judged]
        export_rerun(evidence, args.rerun, records=resolve_attempts(exported), attempt_order=attempts_first_seen(exported))
        print(f"wrote Rerun recording -> {args.rerun}")


if __name__ == "__main__":
    main()
