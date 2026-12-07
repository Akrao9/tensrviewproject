"""The Rerun recording of the evidence (`export_rerun`, `routing_colors`, `_log_probe`). Rerun and NumPy
are imported inside the functions that use them, never at the top of this module.

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_records`, `evidence_summary`. It must not import `evidence`, nor a module after it in the order
`evidence.py`'s docstring gives.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from .evidence_system import _number as _finite
from .evidence_common import _carried, _object, _wire_float, layer_entries
from .evidence_records import attempts_first_seen, scalar_points_in_order, set_apart_scalars
from .evidence_summary import (
    _SampleLookup, _TABLE_LOOKUP, _missing_sample, expert_load_table, first_incident, incident_summary,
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
