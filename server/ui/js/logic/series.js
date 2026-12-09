// The series that carries an incident's evidence: which series to read, the records' own fields among them, its query,
// the chart's tick labels and whether the band is drawn.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js, kinds.js and incidents.js, and must import no module listed after it in logic.js.

import { finite, formatNumber, formatStep } from "./words.js";
import { kindWords } from "./kinds.js";
import { locate } from "./incidents.js";

// --- the series that carries an incident's evidence -----------------------------------------------------------

const NOT_A_SERIES = {
  attention: "The report names no attention module, so no module's series can be read.",
  liveness: "Liveness is judged from what the server receives, not from a stored series.",
  data: "This kind compares the batches' identities and the resume's state, not a series of numbers.",
  collective: "This kind is read from PyTorch's Flight Recorder dumps or TrainCheck's results, which the server does not store.",
  probe: "This kind compares the ranks' probe outputs, which are not a series.",
  token_entropy: "The report names no router, so no router's token entropy can be read.",
};

function param(incident) {
  const where = locate({ parameters: incident.parameters });
  return where ? where.name : null;
}

function moduleStat(incident, fallbackStat) {
  const first = Array.isArray(incident.modules) ? incident.modules[0] : null;
  if (!first || typeof first.module !== "string") return null;
  const stat = typeof first.stat === "string" ? first.stat : fallbackStat;
  return { module: first.module, stat, baseline: first.baseline };
}

// The whole-model gradient spike is judged on the pre-clipping total (`clip_grad_norm`) once the run
// records one, and on `grad_norm` otherwise. `grad_norm` is read after clipping, so it can stay flat
// while the pre-clipping norm is the spike the report names. `stepRow` is that step's record; without
// one, the post-clipping series is named and the view reads the row before it draws.
function totalGradientSeries(incident, stepRow) {
  const rule = finite(incident.baseline) ? { value: incident.baseline, label: "baseline" } : null;
  const before = { kind: "clip_grad_norm", label: "Total gradient norm before clipping", rule };
  const after = { kind: "grad_norm", label: "Total gradient norm", rule };
  const pre = stepRow && finite(stepRow.clip_grad_norm) ? stepRow.clip_grad_norm : null;
  if (pre === null) return after;
  const post = finite(stepRow.grad_norm) ? stepRow.grad_norm : null;
  if (post === null || pre === post) return before;
  const reported = finite(incident.grad_norm) ? incident.grad_norm : null;
  if (reported !== null && reported === post) return after;
  return before;
}

// The one series that shows an incident, as the read API's `series` takes it ({kind, name}), with a label and a
// rule to draw (a baseline or threshold the report gives); or {none} with why no series can be shown.
export function seriesFor(incident, stepRow) {
  const kind = incident.kind;
  if (kind === "grad_spike") {
    const first = Array.isArray(incident.parameters) ? incident.parameters.find((p) => p && typeof p.name === "string") : null;
    if (first && (!finite(incident.ratio) || !finite(first.ratio) || first.ratio > incident.ratio)) {
      return { kind: "param_grad", name: first.name, label: "Gradient norm of " + first.name,
        rule: finite(first.baseline) ? { value: first.baseline, label: "baseline" } : null };
    }
    return totalGradientSeries(incident, stepRow);
  }
  if (kind === "update_spike") {
    const name = param(incident);
    if (name) {
      return { kind: "param_update", name, label: "Update size (RMS) of " + name,
        rule: finite(incident.threshold) ? { value: incident.threshold, label: "threshold" } : null };
    }
    return { kind: "grad_norm", label: "Total gradient norm", rule: null };
  }
  if (kind === "stalled_weights" || kind === "replica_drift") {
    const name = param(incident);
    if (name) return { kind: "param_weight", name, label: "Weight norm of " + name, rule: null };
    return { kind: "weight_norm", label: "Total weight norm", rule: null };
  }
  if (kind === "moe_imbalance" || kind === "starved_experts") {
    const where = locate(incident);
    const router = typeof incident.router === "string" ? incident.router : where && where.name;
    if (router) {
      return { kind: "moe", name: router + ".diversity", label: "Expert diversity of " + router,
        rule: kind === "moe_imbalance" && finite(incident.diversity) ? { value: incident.diversity, label: "diversity at the incident" } : null };
    }
  }
  if (kind === "activation_spike" || kind === "activation_drift") {
    const found = moduleStat(incident, "abs_max");
    if (found) {
      return { kind: "layer", name: found.module + "." + found.stat, label: kindWords(found.stat) + " of " + found.module,
        rule: finite(found.baseline) ? { value: found.baseline, label: "baseline" } : null };
    }
  }
  if (kind === "dead_activations") {
    const found = moduleStat(incident, "zero_frac");
    if (found) return { kind: "layer", name: found.module + ".zero_frac", label: "Share of zero activations of " + found.module, rule: null };
  }
  if (kind === "non_finite") {
    const gradient = Array.isArray(incident.gradients) && typeof incident.gradients[0] === "string" ? incident.gradients[0] : null;
    if (gradient) return { kind: "param_grad", name: gradient, label: "Gradient norm of " + gradient, rule: null };
    const layer = Array.isArray(incident.layers) && typeof incident.layers[0] === "string" ? incident.layers[0] : null;
    if (layer) return { kind: "layer", name: layer + ".abs_max", label: "Largest activation of " + layer, rule: null };
    return { kind: "grad_norm", label: "Total gradient norm", rule: null };
  }
  if (kind === "loss_scale_trouble") return { kind: "grad_scale", label: "Loss scale", rule: null };
  if (kind === "data_stalled" || kind === "input_starvation") return { kind: "data_wait", label: "Time waiting for data (s)", rule: null };
  if (kind === "resume_lr_change") return { kind: "lr", label: "Learning rate", rule: null };
  if (kind === "routing_entropy_collapse" || (kind && kind.startsWith("attention_")) || SYSTEM_SERIES[kind]) {
    const read = readingSeries(incident);
    if (read) return read;
  }
  if (kind === "routing_entropy_collapse") return { none: NOT_A_SERIES.token_entropy };
  if (kind && kind.startsWith("attention_")) return { none: NOT_A_SERIES.attention };
  if (["job_stalled", "rank_silent"].includes(kind)) return { none: NOT_A_SERIES.liveness };
  if (["repeated_steps", "epoch_order_repeated", "loss_mask_empty", "duplicate_batches", "resume_data_mismatch", "resume_incomplete"].includes(kind)) {
    return { none: NOT_A_SERIES.data };
  }
  if (["collective_hang", "collective_desync", "traincheck_violation"].includes(kind)) return { none: NOT_A_SERIES.collective };
  if (kind === "replica_activation_mismatch") return { none: NOT_A_SERIES.probe };
  return { none: "No series is stored for this kind." };
}

// Labels for a chart's value ticks: as many decimals as the ticks' spacing needs to tell them apart, the same for all.
export function tickLabels(splits) {
  const finiteSplits = splits.filter((value) => finite(value));
  if (finiteSplits.length < 2) return splits.map((value) => formatNumber(value));
  const spacing = Math.abs(finiteSplits[1] - finiteSplits[0]);
  const largest = Math.max(...finiteSplits.map((value) => Math.abs(value)));
  if (largest >= 1e5 || (largest > 0 && largest < 1e-3)) return splits.map((value) => formatNumber(value));
  const decimals = spacing > 0 ? Math.min(8, Math.max(0, Math.ceil(-Math.log10(spacing) - 1e-9))) : 0;
  return splits.map((value) => (finite(value) ? (decimals === 0 && Math.abs(value) >= 1000 ? formatStep(value) : value.toFixed(decimals)) : ""));
}

// The query string of a series read: its kind and name, the step range (to_step is exclusive) and the points.
export function seriesQuery(spec, range) {
  const pairs = [["kind", spec.kind]];
  if (spec.name) pairs.push(["name", spec.name]);
  if (range && finite(range.from)) pairs.push(["from_step", String(Math.floor(range.from))]);
  if (range && finite(range.to)) pairs.push(["to_step", String(Math.ceil(range.to))]);
  pairs.push(["points", String(range && range.points ? range.points : 1000)]);
  return pairs.map(([key, value]) => encodeURIComponent(key) + "=" + encodeURIComponent(value)).join("&");
}

// Whether the incident's band is drawn: not when it would cover more than 90% of the run.
export function bandDrawn(span, extent) {
  const run = extent.last - extent.first + 1;
  if (!(run > 0)) return false;
  return (span.last - span.first + 1) / run <= 0.9;
}

// --- the series read from the records' own fields: attention, memory, GPU counters, token entropy -------------------

// The memory and GPU kinds' series: the read API's kind, the reading's field and its label.
const SYSTEM_SERIES = {
  memory_growth: { kind: "memory", name: "allocated", label: "Allocated CUDA memory (bytes)" },
  memory_imbalance: { kind: "memory", name: "allocated", label: "Allocated CUDA memory (bytes)" },
  memory_pressure: { kind: "memory", name: "reserved", label: "Reserved CUDA memory (bytes)" },
  allocator_retries: { kind: "memory", name: "alloc_retries", label: "Allocator retries since the start" },
  gpu_throttled: { kind: "gpu", name: "sm_clock_mhz", label: "SM clock (MHz)" },
  hardware_errors: { kind: "gpu", name: "ecc_uncorrected", label: "Uncorrected ECC errors" },
};

// The series of an attention, memory, GPU or token entropy kind, or null when the report names nothing to read. A
// rule is drawn only in the series' own unit: routing_entropy_collapse's baseline is a share of the largest entropy
// (the mean over ln of the number of experts), drawn as that mean when the report gives the number of experts.
function readingSeries(incident) {
  const kind = incident.kind;
  if (kind === "routing_entropy_collapse") {
    if (typeof incident.router !== "string" || !incident.router) return null;
    const experts = incident.n_experts;
    const rule = finite(incident.baseline) && finite(experts) && experts >= 2
      ? { value: incident.baseline * Math.log(experts), label: "baseline" } : null;
    return { kind: "token_entropy", name: incident.router, label: "Mean token entropy of " + incident.router + " (nats)", rule };
  }
  if (kind.startsWith("attention_")) {
    const first = Array.isArray(incident.modules) ? incident.modules.find((m) => m && typeof m.module === "string") : null;
    if (!first) return null;
    const stat = kind === "attention_logit_growth" ? "max_logit" : "entropy_share";
    const label = (stat === "max_logit" ? "Largest attention logit of " : "Attention entropy share (mean over heads) of ") + first.module;
    return { kind: "attention", name: first.module + "." + stat, label,
      rule: finite(first.baseline) ? { value: first.baseline, label: "baseline" } : null };
  }
  if (kind === "hardware_errors" && !(finite(incident.ecc_uncorrected) && finite(incident.ecc_uncorrected_at_start) &&
    incident.ecc_uncorrected > incident.ecc_uncorrected_at_start)) {
    return { none: "It fired on Xid events, a list at each reading and not a series; the record below lists them." };
  }
  if (kind === "allocator_retries" && !(incident.alloc_retries > 0) && incident.ooms > 0) {
    return { kind: "memory", name: "ooms", label: "Out-of-memory errors since the start", rule: null };
  }
  const found = SYSTEM_SERIES[kind];
  if (!found) return null;
  const rule = kind === "memory_pressure" && finite(incident.total) ? { value: incident.total, label: "device memory" } : null;
  return { kind: found.kind, name: found.name, label: found.label, rule };
}
