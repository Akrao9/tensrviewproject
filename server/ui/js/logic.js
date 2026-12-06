// The page's logic that can be wrong, as pure functions: no DOM, no fetch, no clock read here (the time is passed in).
// server/tests/page/logic.test.mjs holds them; the views only draw what these return.

export const CLASSES = ["invariant", "anomaly", "observation"];

// Each incident kind's class, as the SDK's evidence.INCIDENT_CLASSES gives it (a pytest holds the two equal). Used
// only where an incident carries no class of its own: the cross-rank and liveness incidents of a run's status.
export const KIND_CLASS = {
  moe_imbalance: "anomaly",
  starved_experts: "anomaly",
  grad_spike: "anomaly",
  update_spike: "anomaly",
  stalled_weights: "invariant",
  repeated_steps: "invariant",
  loss_scale_trouble: "invariant",
  resume_lr_change: "observation",
  resume_data_mismatch: "observation",
  resume_incomplete: "observation",
  data_stalled: "invariant",
  epoch_order_repeated: "invariant",
  duplicate_batches: "invariant",
  activation_spike: "anomaly",
  activation_drift: "anomaly",
  dead_activations: "anomaly",
  attention_collapse: "anomaly",
  attention_uniform: "anomaly",
  attention_logit_growth: "anomaly",
  non_finite: "invariant",
  replica_drift: "invariant",
  memory_growth: "anomaly",
  memory_pressure: "observation",
  allocator_retries: "observation",
  hardware_errors: "invariant",
  gpu_throttled: "observation",
  input_starvation: "anomaly",
  memory_imbalance: "observation",
  job_stalled: "observation",
  rank_silent: "observation",
  collective_hang: "invariant",
  collective_desync: "invariant",
  traincheck_violation: "invariant",
  routing_entropy_collapse: "anomaly",
  replica_activation_mismatch: "invariant",
};

export function classOf(incident) {
  const given = incident && incident.class;
  if (CLASSES.includes(given)) return given;
  return KIND_CLASS[incident && incident.kind] || "unknown";
}

// How the rule of an incident's kind has been proven, as the judge's report gives it on the incident (`proven`, from
// the SDK's kind_support.KIND_PROVEN; a pytest holds the values equal), in words for a small label beside its class.
// Only the incident's own key is read: an incident without it (a report from an older judge, the status's liveness
// and cross-rank incidents) or with a value this page does not know gets no label, never one guessed from its kind.
export const PROVEN_LABELS = {
  gpu: "caught on a GPU run",
  cpu: "caught on CPU only",
  untested: "rule not yet tried on a planted failure",
};

export function provenLabel(incident) {
  const value = incident && incident.proven;
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(PROVEN_LABELS, value) ? PROVEN_LABELS[value] : null;
}

// --- routes ---------------------------------------------------------------------------------------------------

// The view a location hash names: #/runs, #/runs/<id>, #/runs/<id>/incidents/<n> (1-based), #/runs/<id>/ranks.
export function parseRoute(hash) {
  const path = String(hash || "").replace(/^#/, "");
  const parts = path.split("/").filter((part) => part !== "");
  let names;
  try {
    names = parts.map((part) => decodeURIComponent(part));
  } catch (error) {
    return { view: "missing", path };
  }
  if (names.length === 0 || (names.length === 1 && names[0] === "runs")) return { view: "runs" };
  if (names[0] !== "runs") return { view: "missing", path };
  const run = names[1];
  if (names.length === 2) return { view: "run", run };
  if (names.length === 3 && names[2] === "ranks") return { view: "ranks", run };
  if (names.length === 4 && names[2] === "incidents" && names[3]) {
    return { view: "incident", run, key: names[3] };
  }
  return { view: "missing", path };
}

export function routeHash(route) {
  const run = route.run === undefined ? "" : encodeURIComponent(route.run);
  if (route.view === "run") return ["#", "runs", run].join("/");
  if (route.view === "ranks") return ["#", "runs", run, "ranks"].join("/");
  if (route.view === "incident") return ["#", "runs", run, "incidents", encodeURIComponent(route.key)].join("/");
  return "#/runs";
}

// --- the top bar ---------------------------------------------------------------------------------------------

// The theme button's words for the theme shown ("dark" or "light"): the button names that theme, its label adds what
// a press does, and it reads pressed while dark is shown.
export function themeButton(theme) {
  const dark = theme === "dark";
  const shown = "Theme: " + (dark ? "dark" : "light");
  return { text: shown, label: shown + ". Use the " + (dark ? "light" : "dark") + " theme", pressed: dark ? "true" : "false" };
}

// The store's ID in the bar: its first 8 characters, the whole ID as the title; nothing when the status gave none.
export function storeLabel(id) {
  if (typeof id !== "string" || !id) return { text: "", title: null };
  return { text: "store " + id.slice(0, 8), title: "Store " + id };
}

// How long the page waits before reading again after `failures` failed reads in a row: the poll's own wait, twice as
// long after each next failure, at most 30 s.
export function retryDelay(failures, poll) {
  return Math.min(30000, poll * Math.pow(2, Math.max(0, failures - 1)));
}

// --- words and numbers ----------------------------------------------------------------------------------------

export function formatStep(step) {
  if (typeof step !== "number" || !Number.isFinite(step)) return "unknown";
  const whole = Math.round(step);
  const sign = whole < 0 ? "-" : "";
  return sign + String(Math.abs(whole)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

export function stepText(first, last) {
  if (last === undefined || last === null || last === first) return "step " + formatStep(first);
  return "steps " + formatStep(first) + " to " + formatStep(last);
}

// A measured value in at most four significant digits; very large and very small ones in exponent form.
export function formatNumber(value) {
  if (typeof value !== "number") return String(value);
  if (Number.isNaN(value)) return "NaN";
  if (!Number.isFinite(value)) return value > 0 ? "inf" : "-inf";
  if (value === 0) return "0";
  if (Number.isInteger(value) && Math.abs(value) < 1e9) return formatStep(value);
  const size = Math.abs(value);
  if (size >= 1000 && size < 1e5) return formatStep(Math.round(value));
  if (size >= 1e5 || size < 1e-3) {
    const [mantissa, exponent] = value.toExponential(2).split("e");
    return trimZeros(mantissa) + "e" + Number(exponent);
  }
  return trimZeros(value.toPrecision(4));
}

function trimZeros(text) {
  return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
}

export function plural(count, one, many) {
  return formatStep(count) + " " + (count === 1 ? one : many);
}

// How long ago a time in milliseconds was, from now (both since the epoch).
export function ago(ms, now) {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "";
  const seconds = Math.max(0, Math.round((now - ms) / 1000));
  if (seconds < 60) return seconds + " s ago";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + " min ago";
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return hours + " h ago";
  const days = Math.floor(hours / 24);
  return days + " days ago";
}

// Each kind's name in words, acronyms kept (a test holds it to KIND_CLASS, so a new kind cannot go unworded).
export const KIND_WORDS = {
  moe_imbalance: "MoE imbalance",
  starved_experts: "Starved experts",
  grad_spike: "Gradient spike",
  update_spike: "Update spike",
  stalled_weights: "Stalled weights",
  repeated_steps: "Repeated steps",
  loss_scale_trouble: "Loss scale trouble",
  resume_lr_change: "Resume LR change",
  resume_data_mismatch: "Resume data mismatch",
  resume_incomplete: "Resume incomplete",
  data_stalled: "Data stalled",
  epoch_order_repeated: "Epoch order repeated",
  duplicate_batches: "Duplicate batches",
  activation_spike: "Activation spike",
  activation_drift: "Activation drift",
  dead_activations: "Dead activations",
  attention_collapse: "Attention collapse",
  attention_uniform: "Attention uniform",
  attention_logit_growth: "Attention logit growth",
  non_finite: "Non-finite values",
  replica_drift: "Replica drift",
  memory_growth: "Memory growth",
  memory_pressure: "Memory pressure",
  allocator_retries: "Allocator retries",
  hardware_errors: "Hardware errors",
  gpu_throttled: "GPU throttled",
  input_starvation: "Input starvation",
  memory_imbalance: "Memory imbalance",
  job_stalled: "Job stalled",
  rank_silent: "Rank silent",
  collective_hang: "Collective hang",
  collective_desync: "Collective desync",
  traincheck_violation: "TrainCheck violation",
  routing_entropy_collapse: "Routing entropy collapse",
  replica_activation_mismatch: "Replica activation mismatch",
};

// Words of a name from the code that keep their capitals.
const ACRONYMS = { lr: "LR", gpu: "GPU", moe: "MoE", nan: "NaN", rms: "RMS", ecc: "ECC", ooms: "OOMs", oom: "OOM", id: "ID", sm: "SM", mhz: "MHz", cuda: "CUDA", nvml: "NVML" };

function words(name) {
  const parts = String(name || "").split("_").filter(Boolean).map((part) => ACRONYMS[part.toLowerCase()] || part);
  const text = parts.join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function kindWords(kind) {
  return KIND_WORDS[kind] || words(kind || "incident");
}

const FIELD_WORDS = { grad_norm: "Gradient norm", grad_norms: "Gradient norms", n_experts: "Experts", update_rms: "Update RMS" };

export function fieldLabel(key) {
  return FIELD_WORDS[key] || words(key);
}

// Where a record holds one measure twice (the whole model's and each parameter's), the whole model's is named so.
const RECORD_LABELS = {
  grad_spike: {
    grad_norm: "Gradient norm, whole model",
    baseline: "Baseline, whole model",
    ratio: "Ratio to its baseline, whole model",
    score: "Score, whole model",
    parameters: "Parameters, each against its own baseline",
  },
};

export function recordLabel(kind, key) {
  const own = RECORD_LABELS[kind];
  return (own && own[key]) || fieldLabel(key);
}

export const CLASS_WORDS = {
  invariant: ["invariant broken", "invariants broken"],
  anomaly: ["anomaly", "anomalies"],
  observation: ["observation", "observations"],
  unknown: ["incident of no known class", "incidents of no known class"],
};

export const CLASS_HEADINGS = {
  invariant: "An invariant broke",
  anomaly: "An anomaly",
  observation: "An observation",
  unknown: "An incident",
};

export function joinWords(words) {
  if (words.length <= 1) return words.join("");
  return words.slice(0, -1).join(", ") + " and " + words[words.length - 1];
}

export function countsByClass(incidents) {
  const counts = { invariant: 0, anomaly: 0, observation: 0, unknown: 0 };
  for (const incident of incidents) counts[classOf(incident)] += 1;
  return counts;
}

export function classWords(counts) {
  const words = [];
  for (const cls of [...CLASSES, "unknown"]) {
    const count = counts[cls] || 0;
    if (count > 0) words.push(plural(count, CLASS_WORDS[cls][0], CLASS_WORDS[cls][1]));
  }
  return joinWords(words);
}

// --- incidents ------------------------------------------------------------------------------------------------

function numbers(values) {
  return Array.isArray(values) ? values.filter((value) => typeof value === "number" && Number.isFinite(value)) : [];
}

// The steps an incident covers: from its step to the latest step any of its own fields names.
export function incidentSpan(incident) {
  const first = typeof incident.step === "number" ? incident.step : 0;
  let last = first;
  for (const key of ["last_step", "confirmed_step", "through_step", "end_step"]) {
    if (typeof incident[key] === "number" && Number.isFinite(incident[key])) last = Math.max(last, incident[key]);
  }
  for (const key of ["spike_steps", "steps", "affected_step_list"]) {
    const listed = numbers(incident[key]);
    if (listed.length) last = Math.max(last, ...listed);
  }
  return { first, last };
}

function firstName(value) {
  if (typeof value === "string" && value) return value;
  if (value && typeof value === "object" && !Array.isArray(value)) {
    for (const key of ["name", "module", "router", "parameter", "block"]) {
      if (typeof value[key] === "string" && value[key]) return value[key];
    }
  }
  return null;
}

// What an incident names (a router, a module, a parameter, a block), and how many more it names beside it.
export function locate(incident) {
  for (const key of ["router", "module", "parameter"]) {
    if (typeof incident[key] === "string" && incident[key]) return { name: incident[key], more: 0 };
  }
  for (const key of ["modules", "parameters", "experts", "routers", "layers", "gradients", "blocks"]) {
    const value = incident[key];
    if (Array.isArray(value) && value.length) {
      const names = [...new Set(value.map(firstName).filter(Boolean))];
      if (names.length) return { name: names[0], more: names.length - 1 };
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      const names = Object.keys(value);
      if (names.length) return { name: names[0], more: names.length - 1 };
    }
  }
  return null;
}

export function locationText(where) {
  if (!where) return "";
  return where.more > 0 ? where.name + " and " + plural(where.more, "more", "more") : where.name;
}

// The incident's sentence: the report's own when it has one (the same words the command line prints), else the
// kind's name and the fields that locate it: its steps, what it names and, for one of no single rank (the status's
// liveness and cross-rank incidents, which carry no sentence), its ranks. No kind's sentence is written here.
// A report's sentence is cut to this many characters on the page (the intake takes longer ones as they are).
export const SENTENCE_CAP = 1000;

export function capSentence(text) {
  const chars = Array.from(text);
  return chars.length > SENTENCE_CAP ? chars.slice(0, SENTENCE_CAP - 1).join("").trimEnd() + "…" : text;
}

export function incidentSentence(incident) {
  if (typeof incident.sentence === "string" && incident.sentence.trim()) return capSentence(incident.sentence.trim());
  if (LIVENESS_KINDS.includes(incident.kind)) {
    const stops = stoppedRanks(incident);
    if (stops) return kindWords(incident.kind) + " at step " + formatStep(incident.step) + ": " + stops + ".";
  }
  const span = incidentSpan(incident);
  const where = locate(incident);
  const ranks = typeof incident.rank === "number" ? "" : rankText(incident);
  return kindWords(incident.kind) + " at " + stepText(span.first, span.last) + (where ? " in " + locationText(where) : "") +
    (ranks ? " on " + ranks : "") + ".";
}

// The kinds the server's liveness judges (the run's status, not a rank's report).
export const LIVENESS_KINDS = ["job_stalled", "rank_silent"];

// Where each rank a liveness incident names stopped, from its structured `ranks` (objects with rank, last_step and
// state): "rank 3 stopped at step 17 (lost)", at most three named.
export function stoppedRanks(incident) {
  const ranks = Array.isArray(incident.ranks) ? incident.ranks.filter((rank) => rank && typeof rank === "object" && typeof rank.rank === "number") : [];
  if (!ranks.length) return "";
  const named = ranks.slice(0, 3).map((rank) => "rank " + rank.rank +
    (typeof rank.last_step === "number" ? " stopped at step " + formatStep(rank.last_step) : " has stored no step") +
    (rank.state ? " (" + stateWords(rank.state) + ")" : ""));
  if (ranks.length > 3) named.push(plural(ranks.length - 3, "more", "more"));
  return joinWords(named);
}

function rankOf(incident) {
  return typeof incident.rank === "number" ? incident.rank : Number.MAX_SAFE_INTEGER;
}

const CLASS_RANK = { invariant: 0, anomaly: 1, observation: 2, unknown: 3 };

// Every incident of a run, earliest first: the ranks' reports' (`/incidents`), and those only the run's status holds:
// its liveness incidents and the judge's cross-rank ones (`replica.replica_drift`, `replica.probe.incidents`). Each
// keeps its fields; a cross-rank one gets its kind where the list leaves it out.
export function mergeIncidents(rankIncidents, status) {
  const all = [];
  for (const incident of rankIncidents || []) if (incident && typeof incident === "object") all.push(incident);
  const more = (list, kind) => {
    if (!Array.isArray(list)) return;
    for (const entry of list) {
      if (!entry || typeof entry !== "object" || typeof entry.step !== "number") continue;
      all.push(entry.kind ? entry : Object.assign({ kind }, entry));
    }
  };
  if (status && typeof status === "object") {
    more(status.incidents, "incident");
    const replica = status.replica;
    if (replica && typeof replica === "object") {
      more(replica.replica_drift, "replica_drift");
      if (replica.probe && typeof replica.probe === "object") more(replica.probe.incidents, "replica_activation_mismatch");
    }
  }
  return all
    .map((incident, at) => ({ incident, at }))
    .sort((a, b) =>
      a.incident.step - b.incident.step ||
      CLASS_RANK[classOf(a.incident)] - CLASS_RANK[classOf(b.incident)] ||
      rankOf(a.incident) - rankOf(b.incident) ||
      a.at - b.at)
    .map((entry) => entry.incident);
}

function rankNumbers(list) {
  if (!Array.isArray(list)) return [];
  return list.map((item) => (item && typeof item === "object" ? item.rank : item)).filter((value) => typeof value === "number" && Number.isFinite(value));
}

// An incident's identity in its page's address, stable while the run's reports change: where it was raised (its
// rank, or "run" for the run's own incidents), its kind and what names it, after what the SDK's compare uses as an
// incident's identity (compare.incident_identity): the first step and everything the record names (parameters,
// modules with the statistic read, routers, each expert as router#expert, layers, blocks, a layer number, a reason, an
// epoch); for the run's liveness incidents how it stopped, not the step (which moves while the run stays stalled).
export function incidentKey(incident) {
  const where = typeof incident.rank === "number" ? "rank" + incident.rank : "run";
  if (LIVENESS_KINDS.includes(incident.kind)) {
    return [where, incident.kind, String(incident.assessment || "")].join(":");
  }
  const names = new Set();
  for (const key of ["router", "module", "parameter"]) if (typeof incident[key] === "string") names.add(incident[key]);
  for (const key of ["parameters", "modules", "routers", "layers", "gradients", "blocks"]) {
    const value = incident[key];
    if (Array.isArray(value)) {
      for (const item of value) {
        const name = firstName(item);
        if (name) names.add(item && typeof item.stat === "string" ? name + "#" + item.stat : name);
      }
    } else if (value && typeof value === "object") Object.keys(value).forEach((name) => names.add(name));
  }
  if (Array.isArray(incident.experts)) {
    for (const expert of incident.experts) {
      if (expert && typeof expert === "object") names.add(String(expert.router || expert.layer || "") + "#" + String(expert.expert));
    }
  }
  for (const key of ["layer", "reason", "epoch"]) {
    if (typeof incident[key] === "number" || typeof incident[key] === "string") names.add(key + "=" + incident[key]);
  }
  const sorted = [...names].sort();
  const shown = sorted.length > 32 ? sorted.slice(0, 32).concat(["+" + (sorted.length - 32)]) : sorted;
  return [where, incident.kind, String(incident.step), ...shown].join(":");
}

// Each incident's key in the run, in the list's order. Two incidents whose records name the same things at the same
// step get "~2", "~3" after the key in the list's order (earliest first, then class, then rank): that counter can
// change when an incident with the same key comes earlier in the list.
export function incidentKeys(incidents) {
  const seen = new Map();
  return incidents.map((incident) => {
    const key = incidentKey(incident);
    const count = (seen.get(key) || 0) + 1;
    seen.set(key, count);
    return count === 1 ? key : key + "~" + count;
  });
}

// The index of the incident a key names, or -1 when no incident of the run has it now.
export function findIncident(incidents, key) {
  return incidentKeys(incidents).indexOf(key);
}

export function rankText(incident) {
  if (typeof incident.rank === "number") return "rank " + incident.rank;
  const ranks = rankNumbers(incident.group).length ? rankNumbers(incident.group) : rankNumbers(incident.ranks);
  if (ranks.length) return (ranks.length === 1 ? "rank " : "ranks ") + ranks.join(", ");
  return "";
}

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

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

// The one series that shows an incident, as the read API's `series` takes it ({kind, name}), with a label and a
// rule to draw (a baseline or threshold the report gives); or {none} with why no series can be shown.
export function seriesFor(incident) {
  const kind = incident.kind;
  if (kind === "grad_spike") {
    const first = Array.isArray(incident.parameters) ? incident.parameters.find((p) => p && typeof p.name === "string") : null;
    if (first && (!finite(incident.ratio) || !finite(first.ratio) || first.ratio > incident.ratio)) {
      return { kind: "param_grad", name: first.name, label: "Gradient norm of " + first.name,
        rule: finite(first.baseline) ? { value: first.baseline, label: "baseline" } : null };
    }
    return { kind: "grad_norm", label: "Total gradient norm",
      rule: finite(incident.baseline) ? { value: incident.baseline, label: "baseline" } : null };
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
  if (["repeated_steps", "epoch_order_repeated", "duplicate_batches", "resume_data_mismatch", "resume_incomplete"].includes(kind)) {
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

// --- the ribbon -----------------------------------------------------------------------------------------------

// Up to about `count` evenly spaced steps inside [first, last].
export function niceTicks(first, last, count) {
  if (!(last > first) || count < 1) return [first];
  const raw = (last - first) / count;
  const power = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * power).find((size) => size >= raw) || 10 * power;
  const ticks = [];
  for (let at = Math.ceil(first / step) * step; at <= last; at += step) ticks.push(Math.round(at));
  return ticks;
}

// Where everything of a ribbon is drawn. A step takes [step, step + 1) of the width between x0 and x1, so the first
// step starts at x0 and the last ends at x1 (a chart below with the same x0 and x1 lines up with it). Each incident is
// a span in its class's row (rows only for the classes present, at most three, in the order invariant, anomaly,
// observation; an incident of no known class shares the last row), at least `minWidth` wide; one of a single step
// is a tick. Steps after `judged` are an open stretch at the right end.
export function ribbonLayout(options) {
  const { first, last, judged, incidents, x0, x1 } = options;
  const rowHeight = options.rowHeight || 12;
  const rowGap = options.rowGap === undefined ? 4 : options.rowGap;
  const pad = options.pad === undefined ? 6 : options.pad;
  const minWidth = options.minWidth || 2;
  const steps = Math.max(1, last - first + 1);
  const scale = (x1 - x0) / steps;
  const x = (step) => x0 + (Math.min(Math.max(step, first), last + 1) - first) * scale;
  const classes = incidents.map((incident) => classOf(incident));
  const present = CLASSES.filter((cls) => classes.includes(cls));
  if (classes.includes("unknown") && present.length < 3) present.push("unknown");
  const rows = present.length ? present : [null];
  const rowOf = (cls) => {
    const at = rows.indexOf(cls);
    return at >= 0 ? at : rows.length - 1;
  };
  const height = pad * 2 + rows.length * rowHeight + (rows.length - 1) * rowGap;
  const spans = incidents.map((incident, index) => {
    const span = incidentSpan(incident);
    const row = rowOf(classes[index]);
    const left = x(span.first);
    const right = x(span.last + 1);
    const tick = span.last === span.first;
    const width = Math.max(minWidth, right - left);
    return {
      index,
      cls: classes[index],
      row,
      tick,
      first: span.first,
      last: span.last,
      x: Math.min(left, x1 - width),
      w: width,
      y: pad + row * (rowHeight + rowGap),
      h: rowHeight,
    };
  });
  let open = null;
  if (typeof judged === "number" && judged < last) {
    const from = Math.max(first, judged + 1);
    open = { first: from, last, x: x(from), w: x1 - x(from) };
  }
  return { rows, spans, open, height, x0, x1, scale, rowHeight, rowGap, pad };
}

// --- runs and ranks -------------------------------------------------------------------------------------------

export const LIVE_STATES = ["active", "starting", "paused"];
const ATTENTION_STATES = ["silent", "unresponsive", "reconnecting", "lost", "capture_stopped"];

export const STATE_WORDS = {
  active: "live",
  starting: "starting",
  paused: "paused",
  silent: "silent",
  unresponsive: "unresponsive",
  reconnecting: "reconnecting",
  lost: "lost",
  finished: "finished",
  capture_stopped: "capture stopped",
  abandoned: "abandoned",
};

export function stateWords(state) {
  if (typeof state !== "string" || !state) return "unknown";
  return STATE_WORDS[state] || state.replace(/_/g, " ");
}

export function isLive(state) {
  return LIVE_STATES.includes(state) || ["silent", "unresponsive", "reconnecting"].includes(state);
}

// The runs in the order the list shows them: those that need a look first, then live ones, then the newest.
export function sortRuns(rows) {
  return rows
    .map((row, at) => ({ row, at }))
    .sort((a, b) =>
      Number(Boolean(b.row.look)) - Number(Boolean(a.row.look)) ||
      Number(Boolean(b.row.live)) - Number(Boolean(a.row.live)) ||
      (b.row.written || 0) - (a.row.written || 0) ||
      a.at - b.at)
    .map((entry) => entry.row);
}

// --- judging: one rule for every view ------------------------------------------------------------------------
//
// The page's lead is built from the ranks' reports and the run's status together (runStanding, verdictLines). A line of
// the server's own (a run-state reason) is shown under it only when it adds something the lead does not say and does
// not contradict what the page has just read (serverLines): "no_steps" and "ranks_unknown" are either said by the lead
// (no judge, a rank with no report) or older than a report the page has read, and then the page says that the server
// has not yet taken the report into its state, in those words, instead of printing the server's line. No sentence is
// printed twice.

// The run summary's ranks, each with its entry in the run's status (`entry`, or null): what hasCurrentReport reads.
export function joinRanks(ranks, status) {
  const entries = new Map();
  for (const entry of status && Array.isArray(status.ranks) ? status.ranks : []) {
    if (entry && typeof entry.rank === "number" && !entries.has(entry.rank)) entries.set(entry.rank, entry);
  }
  return (ranks || []).map((rank) => Object.assign({}, rank, { entry: entries.get(rank && rank.rank) || null }));
}

// A rank has a current report as the server decides it (watchdog.rs, run_state): a report with a step, of the attempt
// the status names for the rank (an entry with no attempt is attempt 0; no entry, or no status, is no current report),
// and not of a rank whose new attempt has stored nothing yet (attempt_without_steps) or whose capture stopped. A report
// of an older attempt (after a resume) judges nothing of the rank now. Every view's ranks are joined first
// (run-data.js, rowView); a rank not joined (only in this module's tests) compares the summary's own attempt.
export function hasCurrentReport(rank) {
  if (!(rank && rank.report && typeof rank.report.last_step === "number" && Number.isFinite(rank.report.last_step))) return false;
  // Joined with the status (joinRanks) and no entry for the rank, or no status: the server calls it not current.
  if (rank.entry === null) return false;
  const entry = rank.entry || null;
  if (entry && (entry.attempt_without_steps === true || (entry.capture_stopped !== undefined && entry.capture_stopped !== null))) return false;
  const expected = entry ? (typeof entry.attempt === "number" ? entry.attempt : 0) : rank.attempt;
  const attempt = rank.report.attempt;
  if (typeof expected === "number" || typeof attempt === "number") return expected === attempt;
  return true;
}

// The ranks with no current report, a rank that has stored no step among them.
export function unreportedRanks(ranks) {
  return (ranks || []).filter((rank) => rank && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

// The ranks whose report has a step and is not current: of an earlier attempt, or of a rank whose new attempt has
// stored nothing yet or whose capture stopped.
export function earlierReports(ranks) {
  return (ranks || []).filter((rank) => rank && rank.report && typeof rank.report.last_step === "number" && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

// A current report that is not behind its rank's stored steps.
function upToDate(rank) {
  return hasCurrentReport(rank) && !(typeof rank.last_step === "number" && rank.report.last_step < rank.last_step);
}

// The rank whose first stored row gives the run's first step: its lowest rank (the runs list and the run view alike).
export function firstStepRank(ranks) {
  const numbers = (ranks || []).map((rank) => rank && rank.rank).filter((rank) => typeof rank === "number" && Number.isFinite(rank));
  return numbers.length ? Math.min(...numbers) : null;
}

export const NOT_YET_TAKEN = "The server has not yet taken the report into its state.";

const JUDGING_CODES = ["no_steps", "ranks_unknown"];

// Whether a server reason is older than a report the page has read: "no_steps", or "ranks_unknown" naming a rank,
// where the page read a report that is current (of the rank's latest attempt) and at or past the rank's stored steps,
// which is what the server's line speaks of. A report of an older attempt, or behind the store, makes the line true.
function olderThanReports(reason, ranks) {
  if (!reason || !JUDGING_CODES.includes(reason.code)) return false;
  const fresh = new Set((ranks || []).filter(upToDate).map((rank) => rank.rank));
  if (reason.code === "no_steps") return fresh.size > 0;
  return Array.isArray(reason.ranks) && reason.ranks.length > 0 && reason.ranks.every((rank) => fresh.has(rank));
}

function reasonsOf(status) {
  return status && status.run_state && Array.isArray(status.run_state.reasons) ? status.run_state.reasons.filter((entry) => entry && typeof entry === "object") : [];
}

function stateOf(status) {
  return status && status.run_state && typeof status.run_state.state === "string" ? status.run_state.state : null;
}

// How far a run can be trusted, from its incidents, its ranks' reports and the server's run state together, for the
// run view's verdict and the runs list's mark alike. `ranks` are the run's (each with its report or none), `status`
// its status (run_state, liveness) or null, `first` and `last` its stored steps.
//   look: something needs a look (an incident, the server's "unhealthy", or a stalled job or stopped rank);
//   partial: nothing needs a look, but the run is not judged whole (no current report, a rank with none, the judge
//     behind, or a run state other than "healthy", which the page never contradicts);
//   mark and words: the class's shape when it needs a look, a hatch when partial, the check only when judged whole
//     and the server says "healthy".
export function runStanding(options) {
  const incidents = options.incidents || [];
  const ranks = options.ranks || [];
  const status = options.status || null;
  const first = typeof options.first === "number" ? options.first : 0;
  const last = typeof options.last === "number" ? options.last : first;
  const runState = stateOf(status);
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const reported = ranks.filter(hasCurrentReport).length;
  const unreported = unreportedRanks(ranks);
  const judged = judgedThrough(ranks, last, first);
  const stopped = livenessLead(status, status && Array.isArray(status.ranks) && status.ranks.length ? status.ranks : ranks);
  const counts = countsByClass(incidents);
  const worst = CLASSES.find((cls) => counts[cls] > 0) || (counts.unknown > 0 ? "unknown" : null);
  const look = incidents.length > 0 || runState === "unhealthy" || stopped !== null;
  const behind = reported > 0 && !unreported.length && judged !== null && judged < last;
  let why = "";
  if (!reported) why = "no judge has reported";
  else if (unreported.length) why = plural(unreported.length, "rank has", "ranks have") + " no current report";
  else if (omitted) why = plural(omitted, "rank was", "ranks were") + " not read (the summary lists the first " + formatStep(ranks.length) + ")";
  else if (readingWhy(options.reading)) why = readingWhy(options.reading);
  else if (behind) why = "steps " + formatStep(judged + 1) + " to " + formatStep(last) + " not judged yet";
  else if (runState !== "healthy") {
    const own = reasonsOf(status).find((entry) => entry.state === runState && typeof entry.detail === "string" && entry.detail &&
      !JUDGING_CODES.includes(entry.code));
    const older = reasonsOf(status).some((entry) => olderThanReports(entry, ranks));
    why = own ? "the server says " + runState + ": " + own.detail.replace(/[.]$/, "")
      : older ? "the server has not yet taken the report into its state"
      : "the server says " + (runState || "nothing of its state");
  }
  const partial = !look && why !== "";
  let mark = "clear";
  let words = "Judged, nothing fired";
  if (look) {
    mark = worst || "unknown";
    words = worst ? "Needs a look" : "Needs a look: " + (stopped ? "the job stalled or a rank stopped" : "the server says unhealthy");
  } else if (partial) {
    mark = "not_checked";
    words = "Not judged whole: " + why;
  }
  return { look, partial, why, judged, behind, reported, unreported, omitted, runState, stopped, mark, words };
}

// The run view's verdict: the lead sentence and the one under it. Liveness leads when the job stalled or a rank
// stopped; the detectors' sentence covers only the steps every rank's report reached and, in every form, says when
// the judge is behind; a rank with no report, or a run state that is not "healthy", is said, never passed over.
export function verdictLines(options) {
  const { incidents, parts, first, last } = options;
  const standing = runStanding(options);
  const detected = incidents.filter((incident) => !LIVENESS_KINDS.includes(incident.kind));
  const clause = standing.behind ? "; steps " + formatStep(standing.judged + 1) + " to " + formatStep(last) + " not judged yet." : null;
  const withClause = (sentence) => (clause ? sentence.replace(/[.]$/, "") + clause : sentence);
  const stored = earlierReports(options.ranks);
  // Reports there are, of no rank's latest attempt (a resume after them): none of them judges the run now.
  const noJudge = stored.length
    ? "No rank has a current report from the judge (" + rankList(stored) + " " + (stored.length === 1 ? "has a report" : "have reports") +
      " of an earlier attempt), so nothing here says whether the run is healthy."
    : "No judge has reported on this run, so nothing here says whether it is healthy.";
  let detector;
  if (!standing.reported) detector = noJudge;
  else if (detected.length) {
    detector = withClause(verdictSentence({ incidents: detected, parts, first, last }));
    if (standing.unreported.length) detector += " " + capital(plural(standing.unreported.length, "rank has", "ranks have")) +
      " no current report (" + rankList(standing.unreported) + "), so there may be more.";
  } else if (standing.unreported.length) {
    detector = formatStep(standing.unreported.length) + " of " + plural(options.ranks.length, "rank", "ranks") +
      (standing.unreported.length === 1 ? " has" : " have") + " no current report from the judge (" + rankList(standing.unreported) +
      "), so nothing here says whether the run is healthy.";
  } else if (standing.omitted) {
    detector = "The page read " + plural(options.ranks.length, "rank", "ranks") + " of the run and not the other " + formatStep(standing.omitted) +
      ", so nothing here says whether the run is healthy.";
  } else if (readingWhy(options.reading)) {
    detector = withClause(readingSentence({ first, last: standing.behind ? standing.judged : last, reading: options.reading }));
  } else {
    detector = withClause(verdictSentence({ incidents: [], parts, first, last: standing.behind ? standing.judged : last }));
  }
  const server = standing.runState !== "healthy" && !detected.length && standing.reported && !standing.unreported.length
    ? serverStateSentence(options.status, options.ranks) : null;
  if (standing.stopped) return { lead: standing.stopped, second: detector, standing };
  // The judge behind leads with the steps it reached; the server's own word on the run follows.
  if (server && standing.behind) return { lead: detector, second: server, standing };
  if (server) return { lead: server, second: detector, standing };
  return { lead: detector, second: null, standing };
}

function rankList(ranks) {
  const shown = ranks.slice(0, 5).map((rank) => String(rank));
  return (ranks.length === 1 ? "rank " : "ranks ") + shown.join(", ") + (ranks.length > 5 ? " and " + plural(ranks.length - 5, "more", "more") : "");
}

// The server's own words when its run state is not "healthy": its first reason of that state that the page has not
// read past ("The server does not call this run healthy (degraded): ..."); when its only reasons are older than the
// reports the page read, that the server has not yet taken the report into its state.
export function serverStateSentence(status, ranks) {
  const state = stateOf(status);
  if (state === "healthy") return null;
  const reasons = reasonsOf(status);
  const own = reasons.find((entry) => entry.state === state && typeof entry.detail === "string" && entry.detail && !JUDGING_CODES.includes(entry.code));
  if (own) return "The server does not call this run healthy (" + state + "): " + own.detail.replace(/[.]$/, "") + ".";
  if (reasons.some((entry) => olderThanReports(entry, ranks))) return NOT_YET_TAKEN;
  // Its only reasons are about judging, which the lead says from the reports themselves.
  if (reasons.some((entry) => entry.state === state && JUDGING_CODES.includes(entry.code))) return null;
  return "The server does not call this run healthy (" + (state || "no state") + "): " + (status ? "it gives no reason" : "the run has no status yet") + ".";
}

// The server's reason lines shown under the verdict: only those that add something the lead does not say and do not
// contradict what the page has read (the rule above). `shown` are the verdict's own sentences.
export function serverLines(options) {
  const { status, ranks, shown, stopped } = options;
  const said = (shown || []).filter(Boolean).join(" ");
  const lines = [];
  let older = false;
  for (const entry of reasonsOf(status)) {
    if (entry.code === "incidents" || typeof entry.detail !== "string" || !entry.detail) continue;
    if (stopped && (entry.code === "status_summary" || entry.code === "observations")) continue;
    if (JUDGING_CODES.includes(entry.code)) {
      older = older || olderThanReports(entry, ranks);
      continue;
    }
    const detail = entry.detail.replace(/[.]$/, "");
    if (said.includes(detail)) continue;
    const line = capital(detail) + ".";
    if (!lines.includes(line)) lines.push(line);
  }
  if (older && !said.includes(NOT_YET_TAKEN)) lines.push(NOT_YET_TAKEN);
  return lines;
}

// The step through which the ribbon draws the run as judged: one before the first step when no step is judged.
export function ribbonJudged(options) {
  return options.judged === null || options.judged === undefined ? options.first - 1 : options.judged;
}

// The line above a view when its latest read failed: which read, what the server answered, when it is tried again and
// when the last good read was.
export function troubleText(options) {
  const { path, status, wait, lastGoodClock } = options;
  const what = path ? path + (status ? " answered " + status : " had no answer") : "a read failed";
  const last = lastGoodClock ? "the last good read was at " + lastGoodClock : "no read has succeeded yet";
  return "The server did not answer (" + what + "); trying again in " + Math.round(wait / 1000) + " s. What is shown is from before: " + last + ".";
}

// A view drawn again after its latest read failed shows what was last known as last known: its lead says so with its
// age, no live dot shows and no check mark (a mark that was the check becomes the outline of no judgement now).
// Every standing a view draws passes through it (views/common.js markShape and liveDot draw the only marks and dots):
// a sentence that leads (lead), a fact or a note (fact), a mark (mark), a live dot (live).
export function lastKnown(stale, now) {
  if (!stale) return { stale: false, lead: (text) => text, fact: (text) => text, mark: (mark) => mark, live: (live) => live };
  const age = typeof stale.lastGood === "number" ? ", " + lastKnownAge(stale.lastGood, now) : "";
  return {
    stale: true,
    info: stale,
    now,
    lead: (text) => "Last known" + age + ": " + text,
    fact: (text) => (text ? text + " (last known" + age + ")" : text),
    mark: (mark) => (mark === "clear" || mark === "live" ? "unknown" : mark),
    live: () => false,
  };
}

// The age words of a last-known text ("read 15 s ago"), and the same text with its age brought up to now: the
// shell rewrites these each second inside the elements that hold them, never rebuilding the view.
export function lastKnownAge(lastGood, now) {
  return "read " + ago(lastGood, now);
}

// A caption that is an aria-live region while last known: the caption says "Last known:" with no age (so it is not
// announced again as the age moves), and the age is given apart, for an element outside the region.
export function captionLastKnown(text, known) {
  if (!known.stale) return { caption: text, age: "" };
  const info = known.info || {};
  return { caption: "Last known: " + text, age: typeof info.lastGood === "number" ? "Last known, " + lastKnownAge(info.lastGood, known.now) + "." : "" };
}

export function isLastKnownText(text) {
  return /last known, read/i.test(String(text));
}

export function retimeLastKnown(text, lastGood, now) {
  return String(text).replace(/(last known, )read (\d+ (s|min|h)|\d+ days) ago/gi, (all, lead) => lead + lastKnownAge(lastGood, now));
}

// What the run view says of starting a judge: the command when no rank has a report of any attempt; when reports
// there are of earlier attempts only, that the judge has not yet reported on the new attempt; nothing otherwise.
export function judgeHint(ranks) {
  if ((ranks || []).some(hasCurrentReport)) return null;
  if (earlierReports(ranks).length) return { command: false, text: "The judge has not yet reported on the ranks' latest attempts." };
  return { command: true, text: "Start the server with its judge, with the flags this one was given" };
}

function omittedWords(omitted) {
  return plural(omitted, "rank", "ranks") + " of the run not read";
}

// The ribbon's caption until a span is pointed at or focused.
export function ribbonCaptionText(options) {
  const { ranks, judged, last, incidents } = options;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const unreported = unreportedRanks(ranks);
  let text;
  if (!(ranks || []).some(hasCurrentReport)) text = earlierReports(ranks).length
    ? "No step judged for the ranks' latest attempts (the dashed outline)." : "No step judged yet (the dashed outline).";
  else if (unreported.length) text = "No step is judged for every rank: " + rankList(unreported) + " " + (unreported.length === 1 ? "has" : "have") +
    " no current report (the dashed outline).";
  else if (judged !== null && judged < last) text = "Judged through step " + formatStep(judged) + "; the dashed outline is not judged yet.";
  else if (omitted) text = "Judged through step " + formatStep(judged === null ? last : judged) + " on the ranks read; " + omittedWords(omitted) + ".";
  else text = "Every stored step judged.";
  const resumes = options.resumes ? resumeCaption(options.resumes.notches, options.resumes.reading) : "";
  if (resumes) text += " " + resumes;
  const notched = Boolean(options.resumes && options.resumes.notches && options.resumes.notches.length);
  if (incidents && incidents.length) return text + (notched ? " Point at or tab to a span or a notch to read it." : " Point at or tab to a span to read it.");
  return notched ? text + " Point at or tab to a notch to read it." : text;
}

// The run's "Judged through" fact.
export function judgedFact(options) {
  const { ranks, judged, last } = options;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  if (!(ranks || []).some(hasCurrentReport)) {
    return earlierReports(ranks).length ? "not judged: no rank has a current report" : "not judged: no judge has reported";
  }
  const unreported = unreportedRanks(ranks);
  if (unreported.length) return "no step for every rank: " + rankList(unreported) + " " + (unreported.length === 1 ? "has" : "have") + " no current report";
  if (judged === null) return "unknown";
  const behind = last - judged;
  if (omitted) return "step " + formatStep(judged) + " on the ranks read; " + omittedWords(omitted);
  return "step " + formatStep(judged) + (behind > 0 ? ", " + plural(behind, "step", "steps") + " behind the last stored" : ", up to date");
}

// The line above every view: when the page last read, and whether it is read again. While reads fail it says the
// server is not answering and when the last good read was, with no live dot.
export function freshnessWords(options) {
  const { state, live, readMs, now, failing, lastGood, lastGoodClock, note } = options;
  const lead = state ? capital(stateWords(state)) + ", " : "";
  if (failing) {
    const when = typeof lastGood === "number" ? "the last good read was at " + (lastGoodClock || "") + " (" + ago(lastGood, now) + ")" : "no read has succeeded yet";
    const known = state ? "; the run was " + stateWords(state) + " then" : "";
    return { dot: false, text: "The server is not answering; " + when + known + (note ? "; " + note : "") };
  }
  const text = (lead ? lead + "read " : "Read ") + ago(readMs, now) + (live ? ", read again every 5 s while this tab shows" : "") + (note ? "; " + note : "");
  return { dot: Boolean(live), text };
}

// What a row of the runs list shows, from what was read of its run (kept: {summary, status, incidents, first, at,
// failed}) or nothing yet. A row whose latest read failed shows what was last known as last known, with its age, and
// never the check: it is not judged whole now. A row not read yet shows no judgement.
export function rowView(options) {
  const { run, now } = options;
  const listed = run && run.incidents && typeof run.incidents === "object" ? Object.values(run.incidents).reduce((a, b) => a + (Number(b) || 0), 0) : 0;
  // A row kept from an earlier read that does not reach the listing's last step, or that holds no incident where the
  // listing counts some (a report taken since), is drawn as not read yet.
  const covers = !options.kept || ((typeof options.kept.last !== "number" || !(run && typeof run.last_step === "number") ||
    options.kept.last >= run.last_step) && !(listed > 0 && options.kept.summary && !(options.kept.incidents || []).length));
  const kept = covers ? options.kept : undefined;
  const known = lastKnown(options.stale, now);
  const last = run && typeof run.last_step === "number" ? run.last_step : 0;
  const read = kept && kept.summary;
  const incidents = kept && kept.incidents ? kept.incidents : [];
  const first = kept && typeof kept.first === "number" ? Math.min(kept.first, last) : 0;
  const standing = read ? runStanding({ incidents, ranks: joinRanks(Array.isArray(kept.summary.ranks) ? kept.summary.ranks : [], kept.status),
    status: kept.status, first, last, omitted: kept.summary.ranks_omitted }) : null;
  const failed = Boolean(kept && kept.failed);
  const look = listed > 0 || Boolean(standing && standing.look);
  let category = "fine";
  if (look) category = "look";
  else if (failed) category = "failed";
  else if (!standing) category = "unread";
  else if (standing.partial) category = "partial";
  let mark = standing ? standing.mark : "unknown";
  let words = standing ? standing.words : failed ? "Could not be read" : "Not read yet";
  let counts = !standing ? (failed ? "not read" : "reading") : standing.partial ? standing.why : "none";
  let note = "";
  if (failed) {
    const error = kept.failed.error || {};
    note = "The latest read failed (" + (error.path || "a read") + (error.status ? " answered " + error.status : " had no answer") + ")" +
      (kept.at ? "; shown as last known, read " + ago(kept.at, now) : "") + ".";
    if (!look) {
      mark = "unknown";
      words = "Last known" + (kept.at ? ", read " + ago(kept.at, now) : "") + ": " + (standing ? standing.words : "nothing") + "; the latest read failed";
      if (standing && !standing.partial) counts = "none, as last known";
    }
  }
  if (known.stale) {
    mark = known.mark(mark);
    words = known.lead(words);
  }
  return { category, look, mark, words, counts, note, standing, judged: standing && standing.judged !== null ? standing.judged : first - 1, first, last, incidents,
    live: known.live(Boolean(options.live)) };
}

// The runs list's counts, each run in one: needs a look, its latest read failed, not read yet, not judged whole, or
// judged whole with nothing fired. The headline and the read line both take them from here.
export function runsCounts(rows) {
  const counts = { total: rows.length, look: 0, failed: 0, unread: 0, partial: 0, fine: 0, live: 0 };
  for (const row of rows) {
    const category = row.category || (row.look ? "look" : row.failed ? "failed" : row.unread ? "unread" : row.partial ? "partial" : "fine");
    counts[category] += 1;
    if (row.live) counts.live += 1;
  }
  return counts;
}

export function runsReadNote(counts) {
  return [counts.failed ? plural(counts.failed, "run's latest read failed", "runs' latest reads failed") : "",
    counts.unread ? plural(counts.unread, "run", "runs") + " not read yet" : ""].filter(Boolean).join("; ");
}

export function runsSentence(rows) {
  const counts = runsCounts(rows);
  const runs = plural(counts.total, "run", "runs");
  const rest = [];
  if (counts.partial) rest.push(formatStep(counts.partial) + (counts.partial === 1 ? " is" : " are") + " not judged whole");
  if (counts.failed) rest.push(formatStep(counts.failed) + " could not be read now");
  if (counts.unread) rest.push(formatStep(counts.unread) + (counts.unread === 1 ? " is" : " are") + " not read yet");
  if (counts.look > 0) return formatStep(counts.look) + " of " + runs + (counts.look === 1 ? " needs a look" : " need a look") + (rest.length ? "; " + joinWords(rest) : "") + ".";
  if (rest.length) return "No run is known to need a look, but of " + runs + " " + joinWords(rest) + ".";
  return "No run needs a look. " + runs + ", " + formatStep(counts.live) + " live.";
}

// The mark a rank's state takes in the ranks view: a live dot, a check when finished, a square when lost, a triangle
// when silent, unresponsive or reconnecting, a hatch when its capture stopped, an outline otherwise.
export function rankMark(state) {
  if (LIVE_STATES.includes(state)) return "live";
  if (state === "finished") return "clear";
  if (state === "lost") return "invariant";
  if (["silent", "unresponsive", "reconnecting"].includes(state)) return "anomaly";
  if (state === "capture_stopped") return "not_checked";
  return "unknown";
}

// The line under the run's Incidents heading: why there are none, or that those listed are the server's own when no
// judge has reported; none otherwise.
export function incidentsNote(options) {
  const judged = (options.ranks || []).some(hasCurrentReport);
  if (!options.count && !judged && earlierReports(options.ranks).length) return "None reported for the ranks' latest attempts.";
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  if (!options.count && judged && omitted) return "None in the steps judged on the ranks read; " + omittedWords(omitted) + ".";
  if (!options.count) return judged ? "None in the steps judged." : "None reported: no judge has looked at this run.";
  return judged ? "" : "These are the server's own, from what it receives; no judge has looked at the records.";
}

// The shapes of "What was checked": fired takes the worst class fired (an outline with none), clear the check, not
// checked the hatch.
export function checkedShapes(fired) {
  return { fired: CLASSES.find((cls) => fired.some((entry) => entry.cls === cls)) || "unknown", clear: "clear", off: "not_checked" };
}

// The "checked and clear" part of the run view: a filled bar part and the check only when every rank has a current
// report that reaches every stored step, no rank is left out of the summary, every report was read and the view is
// not last known. Otherwise the part is an outline (fill "fill-none", mark "unknown") and its legend and heading say
// over which steps, or on how many ranks' reports, the kinds were found clear.
export function clearStanding(options) {
  const ranks = options.ranks || [];
  const first = typeof options.first === "number" ? options.first : 0;
  const last = typeof options.last === "number" ? options.last : first;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const reading = options.reading || null;
  const reported = ranks.filter(hasCurrentReport).length;
  const unreported = unreportedRanks(ranks);
  const judged = judgedThrough(ranks, last, first);
  const failed = reading && Array.isArray(reading.failed) ? reading.failed : [];
  let qualifier = "";
  if (!reported) qualifier = ", but no rank has a current report";
  else if (unreported.length) {
    qualifier = " on " + formatStep(reported) + " of " + plural(ranks.length, "rank's report", "ranks' reports") + "; " + rankList(unreported) + " " +
      (unreported.length === 1 ? "has" : "have") + " no current report";
  } else if (omitted) qualifier = " on the " + plural(ranks.length, "rank", "ranks") + " read; " + omittedWords(omitted);
  else if (reading && reading.total > 0 && (reading.pending > 0 || failed.length)) {
    qualifier = " on " + formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") +
      (reading.pending > 0 ? " read so far" : " read; " + (failed.length === 1 ? "the report of " : "the reports of ") + rankList(failed) + " could not be read");
  } else if (judged === null) qualifier = " over no known step";
  else if (judged < last) qualifier = " through step " + formatStep(judged) + "; steps " + formatStep(judged + 1) + " to " + formatStep(last) + " not judged yet";
  const whole = qualifier === "" && !options.stale;
  const count = typeof options.count === "number" ? options.count : 0;
  return {
    whole,
    fill: whole ? "fill-clear" : "fill-none",
    mark: whole ? "clear" : "unknown",
    legend: count + " checked and clear" + qualifier,
    heading: "Checked and clear" + qualifier,
  };
}

// What a rank's row adds to its state, from the status's entry: liveness not judged, an end that was not a clean close.
export function rankNotes(watched) {
  const notes = [];
  if (watched && watched.liveness === "not_checked") notes.push("liveness not checked");
  if (watched && watched.ended && watched.ended.state && watched.ended.state !== "closed") notes.push(String(watched.ended.state).replace(/_/g, " "));
  return notes;
}

// The ranks view's columns: Host only when at least one rank gives a host.
export function rankColumns(ranks) {
  const hosts = (ranks || []).some((rank) => rank && typeof rank.host === "string" && rank.host);
  return ["Rank", "State", "Last step", "Attempt", ...(hosts ? ["Host"] : []), "Last heard"];
}

const STOPPED_STATES = ["lost", "silent", "unresponsive"];

// The ranks a run's liveness names: "rank 3 was lost at step 17", "rank 5 is silent at step 300".
function troubleWords(ranks, states) {
  const troubled = ranks.filter((rank) => states.includes(rank.state));
  const named = troubled.slice(0, 3).map((rank) => {
    const at = typeof rank.last_step === "number" ? " at step " + formatStep(rank.last_step) : "";
    const verb = rank.state === "lost" ? " was lost" : rank.state === "capture_stopped" ? "'s capture stopped" : " is " + stateWords(rank.state);
    return "rank " + rank.rank + verb + at;
  });
  if (troubled.length > 3) named.push(plural(troubled.length - 3, "more", "more"));
  return named;
}

// How many ranks are live and how many finished: "7 of 8 ranks finished", "All 2 ranks are live".
function countWords(ranks) {
  const total = ranks.length;
  const live = ranks.filter((rank) => LIVE_STATES.includes(rank.state)).length;
  const finished = ranks.filter((rank) => rank.state === "finished").length;
  const parts = [];
  if (finished === total) parts.push(total === 1 ? "Its one rank finished" : "All " + formatStep(total) + " ranks finished");
  else if (live === total) parts.push(total === 1 ? "Its one rank is live" : "All " + formatStep(total) + " ranks are live");
  else {
    if (live > 0) parts.push(formatStep(live) + " of " + plural(total, "rank", "ranks") + (live === 1 ? " is live" : " are live"));
    if (finished > 0) parts.push(live > 0 ? formatStep(finished) + " finished" : formatStep(finished) + " of " + plural(total, "rank", "ranks") + " finished");
  }
  return parts.join(", ");
}

// The verdict's lead when the server's liveness says something went wrong (the job stalled, or a rank is lost, silent
// or unresponsive), in the ranks view's words: "Stalled at step 29: rank 3 was lost at step 17; 7 of 8 ranks
// finished." Null when it says nothing is wrong.
export function livenessLead(status, ranks) {
  const incidents = status && Array.isArray(status.incidents) ? status.incidents : [];
  const stall = incidents.find((incident) => incident && incident.kind === "job_stalled");
  const stalled = Boolean(stall) || (status && status.summary === "stalled");
  const named = troubleWords(ranks || [], STOPPED_STATES);
  if (!stalled && !named.length) return null;
  const steps = (ranks || []).map((rank) => rank.last_step).filter((step) => typeof step === "number");
  const step = stall && typeof stall.step === "number" ? stall.step : steps.length ? Math.max(...steps) : null;
  const body = [joinWords(named), countWords(ranks || [])].filter(Boolean).join("; ");
  if (!stalled) return capital(body) + ".";
  return "Stalled" + (step === null ? "" : " at step " + formatStep(step)) + (body ? ": " + lowerFirst(body) : "") + ".";
}

function lowerFirst(text) {
  return /^(All|Its) /.test(text) ? text.charAt(0).toLowerCase() + text.slice(1) : text;
}

// The sentence at the top of the ranks view, from the status's ranks (or the run's, which carry the same states).
export function ranksSentence(ranks) {
  const total = ranks.length;
  if (total === 0) return "No rank of this run has been seen yet.";
  const count = (states) => ranks.filter((rank) => states.includes(rank.state)).length;
  const live = count(LIVE_STATES);
  const finished = count(["finished"]);
  const parts = [];
  if (finished === total) parts.push(total === 1 ? "Its one rank finished" : "All " + formatStep(total) + " ranks finished");
  else if (live === total) parts.push(total === 1 ? "Its one rank is live" : "All " + formatStep(total) + " ranks are live");
  else {
    if (live > 0) parts.push(formatStep(live) + " of " + plural(total, "rank", "ranks") + (live === 1 ? " is live" : " are live"));
    if (finished > 0) parts.push((live > 0 ? "" : formatStep(finished) + " of " + plural(total, "rank", "ranks") + " ") +
      (live > 0 ? formatStep(finished) + " finished" : "finished"));
  }
  const troubled = ranks.filter((rank) => ATTENTION_STATES.includes(rank.state));
  const named = troubled.slice(0, 3).map((rank) => {
    const at = typeof rank.last_step === "number" ? " at step " + formatStep(rank.last_step) : "";
    const verb = rank.state === "lost" ? " was lost" : rank.state === "capture_stopped" ? "'s capture stopped" : " is " + stateWords(rank.state);
    return "rank " + rank.rank + verb + at;
  });
  if (troubled.length > 3) named.push(plural(troubled.length - 3, "more", "more"));
  const others = total - live - finished - troubled.length;
  if (others > 0 && parts.length === 0 && named.length === 0) parts.push(plural(others, "rank is", "ranks are") + " in no state the server names");
  let sentence = parts.join(", ");
  if (named.length) sentence = sentence ? sentence + "; " + joinWords(named) : capital(joinWords(named));
  return sentence + ".";
}

// A sentence's first letter in capital, unless its first word is a name from the code (it holds an underscore or a dot).
function capital(text) {
  const word = String(text).split(/\s/)[0];
  if (word.includes("_") || word.includes(".")) return text;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// --- what was checked -----------------------------------------------------------------------------------------

const VALUE_WORDS = {
  not_configured: "not configured",
  unavailable: "unavailable",
  insufficient: "not enough records yet",
};

function reasonOf(entry) {
  if (!entry || typeof entry !== "object") return "";
  for (const key of ["reason", "why", "detail"]) if (typeof entry[key] === "string" && entry[key]) return entry[key];
  if (typeof entry.needs === "string" && entry.needs) return "needs " + entry.needs;
  return "";
}

// The run's kinds in three parts, from each rank's report: fired (a kind with an incident), checked and clear (a kind
// every report checked and none fired), and not checked (any other kind a report names), each with why in the
// report's words and the ranks it holds for when not all of them.
export function checkedParts(reports, incidents) {
  const firedKinds = new Map();
  for (const incident of incidents) if (!firedKinds.has(incident.kind)) firedKinds.set(incident.kind, classOf(incident));
  const kinds = new Map();
  const note = (kind, rank, value, reason) => {
    if (!kinds.has(kind)) kinds.set(kind, { kind, values: new Map() });
    const entry = kinds.get(kind);
    if (!entry.values.has(rank) || value !== "checked") entry.values.set(rank, { value, reason });
  };
  reports.forEach((report, at) => {
    if (!report || typeof report !== "object") return;
    const rank = typeof report.rank === "number" ? report.rank : at;
    const checks = report.kind_checks && typeof report.kind_checks === "object" ? report.kind_checks : {};
    for (const [kind, check] of Object.entries(checks)) {
      const value = check && typeof check.value === "string" ? check.value : "unknown";
      note(kind, rank, value, value === "checked" ? "" : reasonOf(check));
    }
    for (const entry of Array.isArray(report.not_checked) ? report.not_checked : []) {
      for (const kind of Array.isArray(entry && entry.kinds) ? entry.kinds : []) note(kind, rank, "not_checked", reasonOf(entry));
    }
  });
  for (const kind of firedKinds.keys()) if (!kinds.has(kind)) kinds.set(kind, { kind, values: new Map() });
  const fired = [];
  const clear = [];
  const notChecked = [];
  const ranksSeen = reports.filter(Boolean).length;
  for (const { kind, values } of kinds.values()) {
    if (firedKinds.has(kind)) {
      fired.push({ kind, cls: firedKinds.get(kind) });
      continue;
    }
    const off = [...values.entries()].filter(([, entry]) => entry.value !== "checked");
    if (off.length === 0) {
      clear.push(kind);
      continue;
    }
    const reasons = [...new Set(off.map(([, entry]) => entry.reason || VALUE_WORDS[entry.value] || entry.value.replace(/_/g, " ")))];
    const ranks = off.map(([rank]) => rank).sort((a, b) => a - b);
    notChecked.push({ kind, reason: reasons.join("; "), value: off[0][1].value, ranks: ranks.length < ranksSeen ? ranks : null });
  }
  const byName = (a, b) => (a.kind || a).localeCompare(b.kind || b);
  return { fired: fired.sort(byName), clear: clear.sort(byName), notChecked: notChecked.sort(byName) };
}

// The kinds not checked, one group a reason, the largest group first (then by reason): each group's reason and its
// kinds, each kind with the ranks it holds for when not all of them.
export function groupNotChecked(notChecked) {
  const groups = new Map();
  for (const entry of notChecked) {
    const reason = entry.reason || "not checked";
    if (!groups.has(reason)) groups.set(reason, { reason, kinds: [] });
    groups.get(reason).kinds.push({ kind: entry.kind, ranks: entry.ranks || null });
  }
  return [...groups.values()]
    .map((group) => Object.assign(group, { kinds: group.kinds.sort((a, b) => a.kind.localeCompare(b.kind)) }))
    .sort((a, b) => b.kinds.length - a.kinds.length || a.reason.localeCompare(b.reason));
}

// The verdict at the top of a run: never "healthy" alone. With incidents, their classes and the first step; with
// none, how many kinds were checked over which steps and how many were not.
export function verdictSentence(options) {
  const { incidents, parts, first, last } = options;
  if (incidents.length) {
    const counts = countsByClass(incidents);
    const firstStep = Math.min(...incidents.map((incident) => incident.step));
    const lead = counts.invariant + counts.anomaly + counts.unknown > 0 ? "Unhealthy" : "Observations only";
    return lead + ": " + classWords(counts) + ", the first at step " + formatStep(firstStep) + ".";
  }
  const checked = parts.clear.length;
  const off = parts.notChecked.length;
  let sentence = "Nothing fired in " + plural(checked, "kind", "kinds") + " checked over " + stepText(first, last);
  sentence += off ? "; " + plural(off, "kind was", "kinds were") + " not checked." : ".";
  return sentence;
}

// The run's step through which every rank's current report is up to date with that rank's own stored steps: the lowest
// report step of a rank whose report is behind its stored steps, else `last`; null with no current report; one step
// before `first` when a rank with stored steps has no current report (none of the run's steps is judged for every
// rank). A rank that stopped early (its report as far as its own last step) holds nothing back.
export function judgedThrough(ranks, last, first) {
  const judged = (ranks || []).filter(hasCurrentReport);
  if (!judged.length) return null;
  if (unreportedRanks(ranks).length) return (typeof first === "number" ? first : 0) - 1;
  const behind = judged
    .filter((rank) => typeof rank.last_step === "number" && rank.report.last_step < rank.last_step)
    .map((rank) => rank.report.last_step);
  return behind.length ? Math.min(...behind) : last;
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

// --- a router's tokens per expert, drawn as a heatmap ---------------------------------------------------------

// A cell's colour runs from an even share (the neutral middle) to 8 times less or more on a log scale; past that it
// keeps the end colour.
export const HEATMAP_CLIP = 3;
const HEATMAP_STEPS = 6;

function expertNumbers(list) {
  return Array.isArray(list) ? list.filter((n) => Number.isInteger(n) && n >= 1) : [];
}

function sortedUnique(numbers) {
  return [...new Set(numbers)].sort((a, b) => a - b);
}

// The router whose counts show an incident, with the experts it names (numbered from 1, as the report numbers them),
// a note, or {none} with why no router can be read; null for a kind that has no router.
export function routerFor(incident) {
  const kind = incident && incident.kind;
  if (kind === "moe_imbalance") {
    if (typeof incident.router !== "string" || !incident.router) return { none: "The report names no router, so no router's counts can be read." };
    const overloaded = expertNumbers(incident.overloaded);
    const dead = sortedUnique(expertNumbers(incident.dead)).filter((e) => !overloaded.includes(e));
    return { router: incident.router, named: sortedUnique([...overloaded, ...dead]), note: null,
      ranked: [...overloaded.map((expert) => ({ expert, why: "overloaded" })), ...dead.map((expert) => ({ expert, why: "dead" }))] };
  }
  if (kind === "starved_experts") {
    const entries = Array.isArray(incident.experts) ? incident.experts.filter((e) => e && typeof e === "object") : [];
    const first = entries.find((e) => typeof e.router === "string" && e.router);
    if (!first) return { none: "The report names no router for its starved experts, so no router's counts can be read." };
    const here = entries.filter((e) => e.router === first.router);
    const elsewhere = entries.length - here.length;
    // The farthest from an even share first: the lowest share over the window.
    const byShare = here.filter((e) => Number.isInteger(e.expert) && e.expert >= 1)
      .sort((a, b) => (finite(a.window_share) ? a.window_share : 1) - (finite(b.window_share) ? b.window_share : 1) || a.expert - b.expert);
    const seen = new Set();
    const ranked = byShare.filter((e) => !seen.has(e.expert) && seen.add(e.expert)).map((e) => ({ expert: e.expert, why: "starved" }));
    return { router: first.router, named: sortedUnique(expertNumbers(here.map((e) => e.expert))), ranked,
      note: elsewhere ? plural(elsewhere, "starved expert", "starved experts") + " of other routers or of no named router are not drawn here; the record below lists them." : null };
  }
  if (kind === "routing_entropy_collapse") {
    if (typeof incident.router !== "string" || !incident.router) return { none: "The report names no router, so no router's counts can be read." };
    return { router: incident.router, named: [], ranked: [],
      note: "The heatmap shows how the router spread its tokens over its experts; the rule reads each token's routing entropy, the series below." };
  }
  return null;
}

// The heatmap's heading, its label for screen readers, and the line under it before the pointer is on a cell.
export function heatmapTitle(router) {
  return "Tokens per expert of " + router;
}

// The label says what a row is as the legend and the summary say it: `layout` is heatmapRows' (or heatmapGeometry's);
// without one it says nothing of the rows.
export function heatmapLabel(router, range, layout) {
  let rows = "";
  if (layout && layout.banded && layout.band > 1) {
    const featured = Array.isArray(layout.featured) ? layout.featured : [];
    rows = ", with more experts than rows: " + heatmapBandWords(layout.band) + "; " + (!featured.length ? "no expert has a row of its own"
      : featured.length === 1 ? "expert " + formatStep(featured[0]) + " has a row of its own"
        : "experts " + joinWords(featured.map(formatStep)) + " have rows of their own");
  } else if (layout) {
    rows = ", one row an expert";
  }
  return "Heatmap of the tokens each expert of router " + router + " took over " + stepText(range.first, range.last) + rows +
    "; the text below it says what it shows.";
}

// What a row is when rows are bands of `band` experts, in the same words in the legend, the summary and the label.
export function heatmapBandWords(band) {
  return "a row is a band of up to " + plural(band, "expert", "experts");
}

export const HEATMAP_HINT = "Point at a cell to read its shares.";

// The query string of a router read: the router, the step range (to_step exclusive) and the most columns.
export function routerQuery(router, range) {
  const pairs = [["name", router]];
  if (range && finite(range.from)) pairs.push(["from_step", String(Math.floor(range.from))]);
  if (range && finite(range.to)) pairs.push(["to_step", String(Math.ceil(range.to))]);
  pairs.push(["points", String(Math.max(5, Math.min(2000, Math.round(range && range.points ? range.points : 500))))]);
  return pairs.map(([key, value]) => encodeURIComponent(key) + "=" + encodeURIComponent(value)).join("&");
}

// What a cell shows. A column holds each expert's lowest and highest share of one step's tokens: the cell shows the
// one farther from an even share (1 / experts) on a log scale, so one starved or dominant step of a wide column is not
// averaged away; a share of 0 is the farthest of all (a step on which the expert took no token). `value` is that
// distance as -1 (8 times less or none) to 1 (8 times more). A row that is a band of experts (`expert` to `last`)
// keeps the band's lowest and highest share, as a column keeps its steps'. Where the lowest is at most half an even
// share and the highest at least twice one, both are drawn (`split`: the upper half fewer, the lower half more). A
// column with no step of the router is "absent", one whose steps routed no token "idle".
export function heatmapCell(column, expert, experts, last) {
  if (!column) return { state: "absent" };
  if (!Array.isArray(column.low) || !Array.isArray(column.high)) return { state: "idle" };
  let low = null;
  let high = null;
  for (let at = expert; at <= (last === undefined ? expert : last); at += 1) {
    const a = column.low[at];
    const b = column.high[at];
    if (!finite(a) || !finite(b)) continue;
    low = low === null ? a : Math.min(low, a);
    high = high === null ? b : Math.max(high, b);
  }
  if (low === null || !(experts > 0)) return { state: "absent" };
  const even = 1 / experts;
  const down = low > 0 ? Math.log2(low / even) : -Infinity;
  const up = high > 0 ? Math.log2(high / even) : -Infinity;
  const far = Math.abs(down) >= Math.abs(up) ? down : up;
  const scale = (distance) => Math.max(-1, Math.min(1, distance / HEATMAP_CLIP));
  const split = down <= -1 && up >= 1 ? { fewer: scale(down), more: scale(up) } : null;
  return { state: "read", value: scale(far), zero: far === -Infinity, low, high, split };
}

// sRGB hex and OKLab, for colours mixed as the eye sees them.
function toLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function fromLinear(c) {
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

function hexToOklab(hex) {
  const [r, g, b] = [1, 3, 5].map((at) => toLinear(parseInt(hex.slice(at, at + 2), 16) / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

function oklabToHex([L, a, b]) {
  const l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3);
  const m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3);
  const s = Math.pow(L - 0.0894841775 * a - 1.291485548 * b, 3);
  const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
  return "#" + rgb.map((c) => Math.round(Math.max(0, Math.min(1, fromLinear(c))) * 255).toString(16).padStart(2, "0")).join("");
}

// The diverging scale: blue for fewer tokens than an even share, orange for more, a neutral grey between; blue and
// orange stay apart for readers with red-green colour blindness. Each theme has its own ends, darker on the light
// ground and lighter on the dark one.
export const HEATMAP_SCALE = {
  light: { fewer: "#0f4a96", even: "#e9ecf1", more: "#a8400c" },
  dark: { fewer: "#8cc4ff", even: "#333333", more: "#ffad66" },
};

// A cell's colour for `value` (-1 to 1) in a theme, in HEATMAP_STEPS steps each way from the middle.
export function heatmapColour(value, dark) {
  const scale = dark ? HEATMAP_SCALE.dark : HEATMAP_SCALE.light;
  const v = finite(value) ? Math.max(-1, Math.min(1, value)) : 0;
  const step = Math.round(Math.abs(v) * HEATMAP_STEPS);
  if (step === 0) return scale.even;
  const end = hexToOklab(v < 0 ? scale.fewer : scale.more);
  const middle = hexToOklab(scale.even);
  const t = step / HEATMAP_STEPS;
  return oklabToHex(middle.map((m, at) => m + (end[at] - m) * t));
}

// How a cell with no share is drawn, so that neither reads as a colour of the scale: a column that routed no token
// hatched, one with no counts stored dotted.
export const HEATMAP_EMPTY = { idle: "hatch", absent: "dots" };

// The legend's swatches, fewest tokens first: each a colour (or a kind of empty cell) and its words; then a split
// cell, and when rows are bands (`band` experts or more a row, heatmapGeometry), what a row is.
export function heatmapLegend(dark, band, marked) {
  const at = (value) => heatmapColour(value, dark);
  const rows = band > 1 ? [{ band, label: heatmapBandWords(band) + ", its cell the band's lowest and highest share; " +
    "an expert shown on its own row is labelled" }] : [];
  if (marked) rows.push({ tick: true, label: "a mark at the left: the row holds an expert the report names that has no row of its own" });
  return [
    { colour: at(-1), label: "none on a step, or 8 times less than an even share" },
    { colour: at(-2 / 3), label: "4 times less" },
    { colour: at(-1 / 3), label: "2 times less" },
    { colour: at(0), label: "an even share" },
    { colour: at(1 / 3), label: "2 times more" },
    { colour: at(2 / 3), label: "4 times more" },
    { colour: at(1), label: "8 times more or above" },
    { empty: "idle", label: "no token routed in the column" },
    { empty: "absent", label: "no counts stored" },
    { split: { fewer: at(-1), more: at(1) }, label: "half an even share or less on one step and twice or more on another: upper half fewer, lower half more" },
    ...rows,
  ];
}

// A share of tokens in words, never rounded to 0 when it is not 0.
export function shareText(share) {
  if (!finite(share)) return "unknown";
  if (share === 0) return "0%";
  const percent = share * 100;
  if (percent < 0.1) return "under 0.1%";
  return trimZeros(percent.toPrecision(percent >= 10 ? 3 : 2)) + "%";
}

function columnSteps(matrix, at) {
  const first = matrix.from_step + at * matrix.width;
  return { first, last: Math.min(first + matrix.width, matrix.to_step) - 1 };
}

// Each expert's lowest and highest share over the columns read, with the column where it was found (the first).
function expertExtremes(matrix, expert) {
  let low = null;
  let high = null;
  const columns = Array.isArray(matrix.columns) ? matrix.columns : [];
  columns.forEach((column, at) => {
    if (!column || !Array.isArray(column.low) || !Array.isArray(column.high)) return;
    const a = column.low[expert];
    const b = column.high[expert];
    if (finite(a) && (low === null || a < low.share)) low = { share: a, at };
    if (finite(b) && (high === null || b > high.share)) high = { share: b, at };
  });
  return { low, high };
}

// The text beside the heatmap, for every reader and for screen readers: what it covers, how a cell is chosen, the
// named experts' lowest and highest shares, the most starved and most loaded expert, and what is not drawn.
export function heatmapSummary(matrix, spec, layout) {
  const router = spec.router;
  if (!matrix || !finite(matrix.experts) || !Array.isArray(matrix.columns)) {
    const byLayer = /^layer-\d+$/.test(router);
    return ["The store holds no counts of router " + router + " in these steps on this rank" +
      (byLayer ? "; the report names it by its layer's place, which is not a name the capture stores." : ".")];
  }
  const experts = matrix.experts;
  const shape = layout && typeof layout === "object" ? layout : { band: finite(layout) ? layout : 1, banded: finite(layout) && layout > 1 };
  const featured = Array.isArray(shape.featured) ? shape.featured : heatmapFeatured(spec, experts);
  const lines = [];
  const columns = matrix.columns.length;
  lines.push("Router " + router + ": " + plural(experts, "expert", "experts") + " over " + stepText(matrix.from_step, matrix.to_step - 1) + ", in " +
    (matrix.width > 1 ? plural(columns, "column", "columns") + " of " + plural(matrix.width, "step", "steps") +
      " each. A cell shows the step farthest from an even share in its column, so one starved or dominant step is not averaged away."
      : plural(columns, "column", "columns") + ", one a step."));
  lines.push("An even share is " + shareText(1 / experts) + " of a step's tokens.");
  if (shape.banded && shape.band > 1) {
    lines.push("There are more experts than rows: " + heatmapBandWords(shape.band) +
      ", whose cell keeps the band's lowest and highest share; each expert shown on its own row is labelled.");
  }
  const say = (expert, why) => {
    const { low, high } = expertExtremes(matrix, expert - 1);
    if (!low || !high) return "Expert " + expert + (why ? " (" + why + ")" : "") + " has no share in these steps.";
    const lowAt = columnSteps(matrix, low.at);
    const highAt = columnSteps(matrix, high.at);
    return "Expert " + expert + (why ? " (" + why + ")" : "") + ": " + (low.share === 0 ? "no token on a step" : "lowest " + shareText(low.share)) +
      ", first in " + stepText(lowAt.first, lowAt.last) + "; highest " + shareText(high.share) + ", first in " + stepText(highAt.first, highAt.last) + ".";
  };
  // The experts the report names, by what it says of them: how many are on rows of their own, and how many only
  // inside the rows marked at the left; the featured ones by name, in the report's order.
  const ranked = rankedOf(spec).filter((e) => e.expert >= 1 && e.expert <= experts);
  const roles = [];
  for (const entry of ranked) if (!roles.includes(entry.why)) roles.push(entry.why);
  const ROLE = { overloaded: ["overloaded expert", "overloaded experts"], dead: ["dead expert", "dead experts"],
    starved: ["starved expert", "starved experts"], named: ["expert named by the report", "experts named by the report"] };
  const where = shape.banded ? "inside the bands marked at the left" : "on rows marked at the left, unlabelled";
  for (const role of roles) {
    const of = ranked.filter((e) => e.why === role);
    const shown = of.filter((e) => featured.includes(e.expert)).length;
    const words = ROLE[role] || ROLE.named;
    const parts = [];
    if (shown) parts.push(formatStep(shown) + " shown on " + (shown === 1 ? "its own row" : "their own rows"));
    if (of.length - shown) parts.push(formatStep(of.length - shown) + " " + where);
    lines.push(plural(of.length, words[0], words[1]) + ": " + parts.join(", ") + ".");
  }
  const whyOf = new Map(ranked.map((e) => [e.expert, e.why]));
  for (const expert of featured) lines.push(say(expert, whyOf.get(expert) === "named" || !whyOf.has(expert) ? "named by the report" : whyOf.get(expert)));
  const outside = (spec.named || []).filter((n) => n > experts);
  if (outside.length) lines.push("The report names " + plural(outside.length, "expert", "experts") + " past the " + formatStep(experts) + " these counts hold: " + outside.slice(0, 8).join(", ") + (outside.length > 8 ? " and more" : "") + ".");
  const named = ranked.map((e) => e.expert);
  let fewest = null;
  let most = null;
  for (let expert = 1; expert <= experts; expert += 1) {
    const { low, high } = expertExtremes(matrix, expert - 1);
    if (low && (fewest === null || low.share < fewest.share)) fewest = { expert, share: low.share };
    if (high && (most === null || high.share > most.share)) most = { expert, share: high.share };
  }
  if (fewest && !named.includes(fewest.expert)) lines.push("Fewest tokens: " + say(fewest.expert, null));
  if (most && most.expert !== (fewest && fewest.expert) && !named.includes(most.expert)) lines.push("Most tokens: " + say(most.expert, null));
  let none = 0;
  let over = 0;
  let both = 0;
  for (let expert = 1; expert <= experts; expert += 1) {
    const { low, high } = expertExtremes(matrix, expert - 1);
    if (low && low.share === 0) none += 1;
    if (high && high.share > 4 / experts) over += 1;
    if (matrix.columns.some((column) => { const cell = heatmapCell(column, expert - 1, experts); return cell.state === "read" && cell.split; })) both += 1;
  }
  lines.push(plural(none, "expert", "experts") + " took no token on some step; " + plural(over, "expert", "experts") +
    " took more than 4 times an even share on some step.");
  if (both) {
    lines.push(plural(both, "expert", "experts") + " took half an even share or less on one step and twice or more on another of the same column" +
      " (drawn split: the upper half fewer, the lower half more).");
  }
  const absent = matrix.columns.filter((c) => !c).length;
  const idle = matrix.columns.filter((c) => c && (!Array.isArray(c.low) || !Array.isArray(c.high))).length;
  if (absent) lines.push(plural(absent, "column holds", "columns hold") + " no step of this router.");
  if (idle) lines.push(plural(idle, "column", "columns") + " routed no token.");
  if (matrix.left_out > 0) {
    lines.push(plural(matrix.left_out, "step's counts", "steps' counts") + " could not be drawn (another number of experts, or a count that is null or negative), the first at step " +
      formatStep(matrix.first_left_out) + ".");
  }
  if (spec.note) lines.push(spec.note);
  return lines;
}

// The words for the cell under the pointer: an expert's, or a band's (experts `expert` to `last`, from 0).
export function heatmapCellText(matrix, at, expert, last, holds) {
  const through = last === undefined ? expert : last;
  const held = holds > 0 ? " It holds " + plural(holds, "expert", "experts") + " the report names." : "";
  const column = matrix.columns[at];
  const steps = columnSteps(matrix, at);
  const who = through > expert ? "Experts " + (expert + 1) + " to " + (through + 1) : "Expert " + (expert + 1);
  const head = who + ", " + stepText(steps.first, steps.last) + ": ";
  const cell = heatmapCell(column, expert, matrix.experts, through);
  if (cell.state === "absent") return head + "no counts stored.";
  if (cell.state === "idle") return head + "no token routed.";
  const both = cell.split ? "; half an even share or less on one step and twice or more on another" : "";
  if (through > expert) {
    return head + "the lowest share of one of them " + shareText(cell.low) + " and the highest " + shareText(cell.high) + " of a step's tokens" + both +
      " (an even share is " + shareText(1 / matrix.experts) + ")." + held;
  }
  const total = column.tokens.reduce((sum, value) => sum + value, 0);
  const over = total > 0 ? "; " + shareText(column.tokens[expert] / total) + " over the column" : "";
  return head + (column.steps > 1 ? "lowest " + shareText(cell.low) + " and highest " + shareText(cell.high) + " of a step's tokens" + over + both
    : shareText(cell.low) + " of the step's tokens") + " (an even share is " + shareText(1 / matrix.experts) + ")." + held;
}

// The least height a row is drawn at, in screen pixels; the height of a featured expert's row, and how many experts the
// report names have one (HEATMAP_FEATURED, chosen in the report's order: the overloaded first, then the farthest from an
// even share); and the least height, in CSS pixels, at which a row is drawn one expert a row when the report names some.
export const HEATMAP_ROW_PIXELS = 2;
export const HEATMAP_FEATURED = 8;
const FEATURED_ROW = 12;
const LEGIBLE_ROW = 6;

// The experts the report names, ranked: [{expert, why}], from routerFor's `ranked`, or from a plain list of numbers.
function rankedOf(named) {
  if (!named) return [];
  if (Array.isArray(named)) return named.filter((e) => Number.isInteger(e)).map((expert) => ({ expert, why: "named" }));
  return Array.isArray(named.ranked) ? named.ranked : rankedOf(named.named);
}

// The experts with a labelled row of their own: the first HEATMAP_FEATURED the report ranks, within the router.
export function heatmapFeatured(named, experts) {
  const out = [];
  for (const entry of rankedOf(named)) {
    if (entry.expert >= 1 && entry.expert <= experts && !out.includes(entry.expert)) out.push(entry.expert);
    if (out.length === HEATMAP_FEATURED) break;
  }
  return out;
}

// The heatmap's rows, top to bottom, never more than `tallest` CSS pixels in all, on a screen of `ratio` pixels a CSS
// pixel. `named` is routerFor's spec (or a list of expert numbers). One row an expert while each is at least
// HEATMAP_ROW_PIXELS screen pixels tall and, when the report names experts, LEGIBLE_ROW CSS pixels. Otherwise each
// featured expert (heatmapFeatured) has a row of its own FEATURED_ROW tall, and every other expert is in a band of up
// to `band` experts in order (a band's cell keeps its lowest and highest share), each band at least HEATMAP_ROW_PIXELS
// screen pixels. Each row: {first, last} (experts from 0), y and height (CSS pixels), `own` (a featured expert's), and
// `holds`, the experts in it the report names that have no row of their own (marked at the left).
export function heatmapRows(experts, named, tallest, ratio) {
  const n = Math.max(1, experts);
  const room = tallest || 360;
  const pixels = Math.max(1, ratio || 1);
  const all = new Set(rankedOf(named).map((e) => e.expert).filter((e) => e >= 1 && e <= n));
  const featured = heatmapFeatured(named, n);
  const natural = Math.min(14, room / n);
  const holdsOf = (first, last) => {
    let count = 0;
    for (let at = first; at <= last; at += 1) if (all.has(at + 1) && !featured.includes(at + 1)) count += 1;
    return count;
  };
  if (natural * pixels >= HEATMAP_ROW_PIXELS && (!all.size || natural >= LEGIBLE_ROW)) {
    const height = natural >= 2 ? Math.floor(natural) : natural;
    const rows = [];
    for (let at = 0; at < n; at += 1) {
      rows.push({ first: at, last: at, y: at * height, height, own: featured.includes(at + 1), holds: holdsOf(at, at) });
    }
    return { rows, band: 1, banded: false, featured, height: height * n };
  }
  const least = HEATMAP_ROW_PIXELS / pixels;
  const own = Math.min(FEATURED_ROW, Math.floor((room * 0.3) / Math.max(1, featured.length)));
  const rest = room - own * featured.length;
  // The runs of experts between the featured ones, and the fewest experts a band holds so that they fit in the rest.
  const marks = featured.slice().sort((a, b) => a - b);
  const runs = [];
  let start = 0;
  for (const expert of marks) {
    if (expert - 1 > start) runs.push([start, expert - 2]);
    start = expert;
  }
  if (start < n) runs.push([start, n - 1]);
  let band = 1;
  const count = (size) => runs.reduce((sum, [first, last]) => sum + Math.ceil((last - first + 1) / size), 0);
  while (count(band) * least > rest && band < n) band += 1;
  const bands = Math.max(1, count(band));
  // Rounded down a little, so that the rows' sum never passes the height for want of a float's last digit.
  const tall = Math.min(14, Math.floor((rest / bands) * 1e6) / 1e6);
  const rows = [];
  let y = 0;
  const push = (first, last, isOwn) => {
    const height = isOwn ? own : tall;
    rows.push({ first, last, y, height, own: isOwn, holds: isOwn ? 0 : holdsOf(first, last) });
    y += height;
  };
  start = 0;
  const flush = (end) => {
    for (let at = start; at < end; at += band) push(at, Math.min(end, at + band) - 1, false);
  };
  for (const expert of marks) {
    flush(expert - 1);
    push(expert - 1, expert - 1, true);
    start = expert;
  }
  flush(n);
  return { rows, band, banded: true, featured, height: y };
}

// Where a heatmap's cells go: each column's x from its steps on the same extent as the ribbon (a step takes
// [step, step + 1) of the width between x0 and x1), and its rows (heatmapRows) and where they are painted
// (heatmapPaintRows, `top` CSS pixels down the canvas). Columns outside the range are left out.
export function heatmapGeometry(matrix, range, x0, x1, tallest, named, ratio, top) {
  const span = Math.max(1, range.last + 1 - range.first);
  const x = (step) => x0 + ((step - range.first) / span) * (x1 - x0);
  const columns = [];
  (matrix.columns || []).forEach((column, at) => {
    const first = Math.max(range.first, matrix.from_step + at * matrix.width);
    const end = Math.min(range.last + 1, matrix.from_step + (at + 1) * matrix.width, matrix.to_step);
    if (end <= first) return;
    columns.push({ at, x: x(first), width: Math.max(1, x(end) - x(first)) });
  });
  const laid = heatmapRows(matrix.experts, named, tallest, ratio);
  return { columns, ...laid, painted: heatmapPaintRows(laid.rows, top || 0, ratio), paintedColumns: heatmapPaintColumns(columns, ratio), ratio: ratio || 1, x };
}

// Where each row is painted, `top` CSS pixels down the canvas on a screen of `ratio`: its edges on whole screen
// pixels (no seam between rows, none painted over another), in CSS pixels. The paint and the pointer read the same.
export function heatmapPaintRows(rows, top, ratio) {
  const pixels = ratio || 1;
  const snap = (value) => Math.round(value * pixels) / pixels;
  return (rows || []).map((row) => {
    const from = snap(top + row.y);
    return { row, top: from, bottom: Math.max(from + 1 / pixels, snap(top + row.y + row.height)) };
  });
}

// Where each column is painted on a screen of `ratio`: its left and right edges on whole screen pixels and at least one
// screen pixel wide, in CSS pixels, so that columns side by side leave no seam. The paint and the pointer read the same.
export function heatmapPaintColumns(columns, ratio) {
  const pixels = ratio || 1;
  const snap = (value) => Math.round(value * pixels) / pixels;
  return (columns || []).map((place) => {
    const left = snap(place.x);
    return { at: place.at, left, right: left + Math.max(1 / pixels, snap(place.x + place.width) - left) };
  });
}

// Where the incident's steps are marked on the heatmap: a bracket from its first step to the end of its last, drawn
// above the rows and below them, never over a cell, and the firing step's tip above; each null when outside the range.
// `above` and `below` are the brackets' tops, 2 pixels thick, from the rows' top; `height` is the rows'.
export function heatmapMarks(span, step, range, x, height) {
  const first = Math.max(span.first, range.first);
  const end = Math.min(span.last + 1, range.last + 1);
  return {
    bracket: end > first ? { from: x(first), to: Math.max(x(first) + 1, x(end)), above: -4, below: height + 2 } : null,
    tip: finite(step) && step >= range.first && step <= range.last ? x(step + 0.5) : null,
  };
}

// The row under the pointer, `y` CSS pixels down the canvas, from heatmapPaintRows: the row painted there, or null.
export function heatmapRowAt(painted, y) {
  const found = (painted || []).find((place) => y >= place.top && y < place.bottom);
  return found ? found.row : null;
}

// The pointer's place on a canvas, in the CSS pixels the canvas is drawn in (`drawn`: its width, height and screen
// pixels a CSS pixel there), from its client position and the canvas's box (getBoundingClientRect). A pointer event's
// client position keeps fractions of a CSS pixel, which a mouse event's offsetX and offsetY do not: at 2 screen pixels a
// CSS pixel a row's edge can lie at 100.5, which they report as 100 or 101. The place is the middle of the screen pixel
// the pointer is on, counted from the screen pixel the canvas begins on: a box can begin part way into a screen pixel
// (40.39 CSS pixels down is 80.78 screen pixels at 2), and Chrome paints the canvas from the nearest whole one (81), as
// it did at screen ratios 1, 1.5, 2 and 3 in headless Chrome on Dec 4, 2026. (Chrome's device emulation, which scales a
// page laid out at ratio 1, began the canvas at the nearest whole CSS pixel instead, 80 there.) The box's size and the
// drawn size differ only where the holder's width is not a whole CSS pixel.
export function canvasPoint(clientX, clientY, box, drawn) {
  const pixels = (drawn && drawn.ratio) || 1;
  const along = (client, start, size, full) => {
    const pixel = Math.floor(client * pixels + 1e-6) - Math.round(start * pixels);
    return ((pixel + 0.5) / pixels) * (size > 0 && full > 0 ? full / size : 1);
  };
  return { x: along(clientX, box ? box.left : 0, box && box.width, drawn && drawn.width),
    y: along(clientY, box ? box.top : 0, box && box.height, drawn && drawn.height) };
}

// The cell painted under the pointer, `x` and `y` CSS pixels on the canvas (canvasPoint), on the edges the paint uses
// (heatmapGeometry's paintedColumns and painted): {at, row}, the column's index in the read and the row, or null. It
// is read in whole screen pixels, as the paint fills them: the pointer is on the screen pixel its place falls in, give
// or take a millionth of one, which keeps a place computed as an edge less a box's top from falling a float's last
// digit short of the edge.
export function heatmapCellAt(geometry, x, y) {
  if (!geometry) return null;
  const pixels = geometry.ratio || 1;
  const on = (value) => Math.floor(value * pixels + 1e-6);
  const inside = (at, from, to) => at >= Math.round(from * pixels) && at < Math.round(to * pixels);
  const column = (geometry.paintedColumns || []).find((place) => inside(on(x), place.left, place.right));
  const row = (geometry.painted || []).find((place) => inside(on(y), place.top, place.bottom));
  return column && row ? { at: column.at, row: row.row } : null;
}

// The rows labelled: each featured expert's in the report's order, then the first expert's and the last's; a label
// that would come closer than `gap` pixels to one kept is left out (`unlabelled` names the featured ones, which the
// summary names in words). `rows` and `featured` are heatmapRows'. Two labels exactly `gap` apart are both kept:
// a row's y is a sum of fractional heights, so two adjacent rows 12 pixels tall can be 11.999999999 apart (512 experts
// at a ratio of 1.5 or more), and LABEL_SLACK, far under a screen pixel, keeps that from dropping a label.
const LABEL_SLACK = 1e-6;

export function heatmapRowLabels(rows, featured, gap) {
  const labels = [];
  const unlabelled = [];
  const all = rows || [];
  const experts = all.length ? all[all.length - 1].last + 1 : 0;
  const want = [...(featured || []).map((expert) => ({ expert, own: true })), { expert: 1, own: false }, { expert: experts, own: false }];
  for (const { expert, own } of want) {
    const row = all.find((r) => expert - 1 >= r.first && expert - 1 <= r.last);
    if (!row || labels.some((k) => k.expert === expert)) continue;
    const y = row.y + row.height / 2;
    if (labels.some((k) => Math.abs(k.y - y) < gap - LABEL_SLACK)) {
      if (own) unlabelled.push(expert);
      continue;
    }
    labels.push({ expert, y, named: own });
  }
  return { labels: labels.sort((a, b) => a.expert - b.expert), unlabelled };
}

// --- resumes on the ribbon --------------------------------------------------------------------------------------
//
// A rank's stored attempts come from run-data.js (rankAttempts): its segments in the order the server keeps its attempts,
// each {attempt, first, replaced}, where `first` is the step from which that attempt's steps are the ones the store
// serves and `replaced` ({first, last} or null) the steps an earlier attempt had stored there and this one replaced.

// The ribbon's notches: one for each step where a later attempt begins on some rank (a resume), the ranks with the same
// step and the same replaced steps together. The first segment makes a notch only when it replaced an earlier
// attempt's steps (the job started again from its first stored step). `ranks` are [{rank, segments}].
export function resumeNotches(ranks) {
  const found = new Map();
  for (const entry of ranks || []) {
    if (!entry || !Array.isArray(entry.segments)) continue;
    entry.segments.forEach((segment, at) => {
      if (!segment || typeof segment.first !== "number") return;
      if (at === 0 && !segment.replaced) return;
      const replaced = segment.replaced && typeof segment.replaced.first === "number" ? { first: segment.replaced.first, last: segment.replaced.last } : null;
      const key = segment.first + "|" + (replaced ? replaced.first + "-" + replaced.last : "");
      if (!found.has(key)) found.set(key, { step: segment.first, replaced, ranks: [] });
      found.get(key).ranks.push(entry.rank);
    });
  }
  return [...found.values()]
    .map((notch) => Object.assign(notch, { ranks: notch.ranks.slice().sort((a, b) => a - b) }))
    .sort((a, b) => a.step - b.step || (a.replaced ? a.replaced.last : -1) - (b.replaced ? b.replaced.last : -1));
}

// The words the ribbon's label adds for its notches.
export function notchLabel(count) {
  return count ? "; " + plural(count, "resume is", "resumes are") + " marked with a notch" : "";
}

// What a notch says on point and on tab: where the later attempt begins, on which ranks, and the steps it replaced.
export function notchWords(notch) {
  const who = rankList(notch.ranks);
  let text = "Step " + formatStep(notch.step) + ": a later attempt begins here on " + who + " (a resume)";
  if (notch.replaced) {
    const one = notch.replaced.first === notch.replaced.last;
    text += "; " + stepText(notch.replaced.first, notch.replaced.last) + " stored by an earlier attempt " + (one ? "was" : "were") +
      " replaced by this one, so the ribbon shows the later attempt's";
  }
  return text + ".";
}

// Where each notch is drawn on a ribbon laid out by ribbonLayout (the same scale: a step takes [step, step + 1)), with
// its words; a notch outside the ribbon's steps is left out.
export function notchMarks(notches, layout, first, last) {
  return (notches || []).filter((notch) => notch.step >= first && notch.step <= last)
    .map((notch) => ({ step: notch.step, x: layout.x0 + (notch.step - first) * layout.scale, words: notchWords(notch) }));
}

// The sentence the ribbon's caption adds for resumes: the notches there are, and how far the ranks' attempts were
// read. A rank whose attempts are not read yet, or could not be read, is said: no notch there is not "no resume".
// `reading` is {total, read, failed (ranks), pending}.
export function resumeCaption(notches, reading) {
  const parts = [];
  const steps = [...new Set((notches || []).map((notch) => notch.step))];
  if (steps.length === 1) parts.push("A later attempt begins at step " + formatStep(steps[0]) + " (the notch).");
  else if (steps.length > 1 && steps.length <= 3) parts.push("Later attempts begin at steps " + joinWords(steps.map(formatStep)) + " (the notches).");
  else if (steps.length > 3) parts.push("Later attempts begin at " + formatStep(steps.length) + " steps (the notches).");
  if (reading && reading.total > 0) {
    const failed = Array.isArray(reading.failed) ? reading.failed : [];
    if (reading.pending > 0) {
      parts.push("Attempts read for " + formatStep(reading.read) + " of " + plural(reading.total, "rank", "ranks") + " so far; a resume on the others is not shown yet.");
    }
    if (failed.length) {
      parts.push("The attempts of " + rankList(failed) + " could not be read, so a resume there is not shown.");
    }
  }
  if (reading && reading.omitted > 0) parts.push("The run's summary leaves out " + plural(reading.omitted, "rank", "ranks") + ", whose attempts were not read.");
  return parts.join(" ");
}

// --- the ranks' reports read ----------------------------------------------------------------------------------
//
// "What was checked" reads every rank's report, a page of ranks at a time (run-data.js). `reading` is {total, read,
// failed (ranks), pending, omitted}: the ranks with a current report, those whose report was read, those whose read
// failed, those not read yet, and the ranks the run's summary leaves out. Until every report is read, and when one
// could not be read, the run is not judged whole.

// Why the reports read do not make the run judged whole, or "" when they do.
export function readingWhy(reading) {
  if (!reading || !(reading.total > 0)) return "";
  const failed = Array.isArray(reading.failed) ? reading.failed : [];
  if (failed.length) return "the " + (failed.length === 1 ? "report of " : "reports of ") + rankList(failed) + " could not be read";
  if (reading.pending > 0) return formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") + " read so far";
  return "";
}

// The line above the checked bar: how many ranks' reports it is read from, while not all are, and which could not be.
export function reportsReadNote(reading) {
  if (!reading || !(reading.total > 0)) return "";
  const failed = Array.isArray(reading.failed) ? reading.failed : [];
  const parts = [];
  if (reading.pending > 0 || failed.length) {
    parts.push("Read from " + formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") +
      (reading.pending > 0 ? " so far; the others are being read." : "."));
  }
  if (failed.length) parts.push("The " + (failed.length === 1 ? "report of " : "reports of ") + rankList(failed) + " could not be read, so what " +
    (failed.length === 1 ? "it" : "they") + " checked is not known.");
  if (reading.omitted > 0) parts.push("The run's summary leaves out " + plural(reading.omitted, "rank", "ranks") + ", whose reports were not read.");
  return parts.join(" ");
}

// The verdict when nothing fired and the reports are not all read: no count of kinds checked, only why.
export function readingSentence(options) {
  const { first, last, reading } = options;
  return "No incident in " + stepText(first, last) + ", but what was checked is not known whole: " + readingWhy(reading) + ".";
}

// --- Rerun --------------------------------------------------------------------------------------------------------

// The command that writes a rank's steps of a run to a Rerun recording (python -m tensorquill <run folder> --rank N
// --rerun FILE; evidence.py's main), shown on an incident. The command has no option for a range of steps, so the
// recording holds every stored step of the rank and the incident's steps are said in words. The page does not know
// where the store is: "<store>" stands for its folder. A run ID that a shell would read as more than a word, or as a
// folder of its own ("." and ".."), gets no command. `ranks` are the incident's own ranks when it names several.
export function rerunCommand(options) {
  const { run, rank, span } = options;
  if (typeof run !== "string" || !/^[A-Za-z0-9._-]+$/.test(run) || run === "." || run === "..") {
    return { none: "No command is shown: this run's ID holds characters a shell would read as more than a name." };
  }
  if (typeof rank !== "number" || !Number.isInteger(rank) || rank < 0) return { none: "No command is shown: the incident names no rank." };
  const file = "./" + run + ".rank" + rank + ".rrd";
  const text = "python -m tensorquill <store>/runs/" + run + " --rank " + rank + " --rerun " + file;
  const ranks = Array.isArray(options.ranks) ? options.ranks.filter((value) => typeof value === "number") : [];
  const others = ranks.length > 1 ? " The incident names " + rankList(ranks) + "; a recording holds one rank's steps, so this one is rank " + rank + "'s." : "";
  const notes = [
    "Replace <store> with the store's folder on this machine: the command reads the run's stored parts from a folder, so a store in S3 or GCS is copied down first.",
    "The recording holds every stored step of rank " + rank + ": the command has no option for a range of steps. The incident is at " +
      stepText(span.first, span.last) + " on the recording's training_step timeline." + others,
    "It writes " + file + " and " + run + ".evidence.json in the folder it runs in, and needs the SDK's rerun extra.",
  ];
  return { caption: "Write rank " + rank + "'s steps to a Rerun recording", text, notes };
}
