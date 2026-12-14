import { joinWords, plural } from "./words.js";

export const CLASSES = ["invariant", "anomaly", "observation"];

export const KIND_CLASS = {
  moe_imbalance: "anomaly",
  starved_experts: "anomaly",
  grad_spike: "observation",
  update_spike: "anomaly",
  stalled_weights: "invariant",
  repeated_steps: "invariant",
  loss_scale_trouble: "invariant",
  resume_lr_change: "observation",
  resume_data_mismatch: "observation",
  resume_incomplete: "observation",
  data_stalled: "invariant",
  epoch_order_repeated: "invariant",
  loss_mask_empty: "invariant",
  resume_config_mismatch: "observation",
  frozen_weights_changed: "invariant",
  reply_terminator_masked: "invariant",
  duplicate_batches: "invariant",
  activation_spike: "anomaly",
  activation_drift: "anomaly",
  dead_activations: "anomaly",
  attention_collapse: "anomaly",
  attention_uniform: "anomaly",
  attention_logit_growth: "anomaly",
  non_finite: "invariant",
  replica_drift: "invariant",
  memory_growth: "observation",
  memory_pressure: "observation",
  allocator_retries: "observation",
  hardware_errors: "invariant",
  gpu_throttled: "observation",
  input_starvation: "observation",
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

export const PROVEN_LABELS = {
  gpu: "caught on a GPU run",
  cpu: "caught on CPU only",
  untested: "rule not yet tried on a planted failure",
};

export function provenLabel(incident) {
  const value = incident && incident.proven;
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(PROVEN_LABELS, value) ? PROVEN_LABELS[value] : null;
}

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
  loss_mask_empty: "Empty loss mask",
  resume_config_mismatch: "Resume configuration mismatch",
  frozen_weights_changed: "Frozen weights changed",
  reply_terminator_masked: "Reply terminator masked",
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
