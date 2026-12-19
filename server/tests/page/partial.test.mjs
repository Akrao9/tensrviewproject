import * as L from "../../ui/js/logic.js";

function equal(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + e);
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

const LAYERS = { check: "layers", coverage: "partial", modules: ["unused"], step: 0,
  reason: "layer not read: unused: no record carried its output: it was not called on any step recorded" };
const DATA_HASH = { check: "data_hash", coverage: "partial", step: 0,
  reason: "no record that drew a batch carries a batch hash, so data_stalled could not see the same batch drawn again (same_batch)" };
const STARVE_PARTIAL = { check: "starve_traffic", coverage: "partial", routers: ["low"], step: 49,
  reason: "router low: every window of 50 steps expected fewer than 100 tokens an expert, so starvation was not judged" };
const STARVE_NONE = { ...STARVE_PARTIAL, coverage: "none", kinds: ["starved_experts"] };
const GRADIENTS = { check: "gradients", parameters: ["w"], reason: "gradient not read: w" };
const IMBALANCE_PARTIAL = { check: "imbalance_traffic", coverage: "partial", routers: ["low"], step: 0,
  steps_not_judged: { low: 40 }, assignments: { low: [16, 16] },
  reason: "router low: 40 of 40 recorded steps routed too few assignments (16 assignments) for an expert's share to be told from uniform routing: uniform routing would cross the share threshold more often than the 0.135% its three standard deviations claim, so imbalance was not judged on them" };
const IMBALANCE_NONE = { ...IMBALANCE_PARTIAL, coverage: "none", kinds: ["moe_imbalance"] };
const ATTENTION_PARTIAL = { check: "attention_not_read", coverage: "partial", modules: ["blocks.1"], step: 1,
  reason: "the probe read no attention of blocks.1: switching it raised RuntimeError: this kernel takes no switch" };
const ATTENTION_KINDS = ["attention_collapse", "attention_uniform", "attention_logit_growth"];
const ATTENTION_NONE = { check: "attention_not_read", coverage: "none", kinds: ATTENTION_KINDS, modules: ["blocks.0", "blocks.1"], step: 1,
  reason: "the probe read no attention of blocks.0: switching it raised RuntimeError: this kernel takes no switch; the probe read no attention of blocks.1: switching it raised RuntimeError: this kernel takes no switch" };
const ATTENTION_READER = { check: "attention_not_read", coverage: "partial", kinds: ATTENTION_KINDS, readers: ["_BrokenModules"], step: 1,
  reason: "the attention reader _BrokenModules failed: its modules() raised RuntimeError: planted in modules()" };

function attentionUnavailable(entry) {
  const checks = { grad_spike: { value: "checked" } };
  for (const kind of ATTENTION_KINDS) checks[kind] = { value: "unavailable", check: entry.check, reason: entry.reason };
  return { rank: 0, kind_checks: checks, not_checked: [entry] };
}

const CASES = {
  modules_not_judged: { kind: "dead_activations", check: { value: "checked", modules_not_judged: ["unused"] }, entry: LAYERS, words: "modules unused not judged" },
  routers_not_judged: { kind: "starved_experts", check: { value: "checked", routers_not_judged: ["low"] }, entry: STARVE_PARTIAL, words: "routers low not judged" },
  reasons_not_judged: { kind: "data_stalled", check: { value: "checked", reasons_not_judged: ["same_batch"] }, entry: DATA_HASH, words: "same_batch not looked for" },
  parameters_not_judged: { kind: "stalled_weights", check: { value: "checked", parameters_not_judged: ["w"] }, entry: GRADIENTS, words: "parameters w not judged" },
  imbalance_routers_not_judged: { kind: "moe_imbalance", check: { value: "checked", routers_not_judged: ["low"] }, entry: IMBALANCE_PARTIAL, words: "routers low not judged" },
  attention_modules_not_judged: { kind: "attention_collapse", check: { value: "checked", modules_not_judged: ["blocks.1"] }, entry: ATTENTION_PARTIAL, words: "modules blocks.1 not read at one probe or more" },
};

function report(rank, kind, check, entry) {
  return { rank, kind_checks: { grad_spike: { value: "checked" }, [kind]: check }, not_checked: [entry] };
}

function degraded(checks) {
  return { run_state: { state: "degraded", reasons: [{ checks, code: "not_checked", detail: "not checked: " + checks.join(", "), state: "degraded" }] }, ranks: [] };
}

export const tests = {
  "a kind judged only in part is not checked and clear, and says what it rests on"() {
    for (const [key, item] of Object.entries(CASES)) {
      const parts = L.checkedParts([report(0, item.kind, item.check, item.entry)], []);
      equal(parts.clear, ["grad_spike"], key + ": only the whole kind is clear");
      equal(parts.notChecked, [{ kind: item.kind, reason: "not judged whole (" + item.words + "): " + item.entry.reason, value: "partial", ranks: null }], key);
    }
  },

  "a kind judged in part on one rank and whole on another is named for that rank"() {
    const item = CASES.routers_not_judged;
    const parts = L.checkedParts([report(0, item.kind, item.check, item.entry), report(1, item.kind, { value: "checked" }, { check: "other" })], []);
    equal(parts.clear, ["grad_spike"]);
    equal(parts.notChecked.map((entry) => [entry.kind, entry.value, entry.ranks]), [["starved_experts", "partial", [0]]]);
  },

  "a kind not judged at all keeps the reason of the entry that names it"() {
    const parts = L.checkedParts([report(0, "starved_experts", { value: "unavailable", reason: STARVE_NONE.reason }, STARVE_NONE)], []);
    equal(parts.notChecked, [{ kind: "starved_experts", reason: STARVE_NONE.reason, value: "not_checked", ranks: null }]);
  },

  "each kind that names routers not judged reads the reason of its own entry"() {
    const both = { rank: 0, kind_checks: { starved_experts: { value: "checked", routers_not_judged: ["low"] }, moe_imbalance: { value: "checked", routers_not_judged: ["low"] } },
      not_checked: [STARVE_PARTIAL, IMBALANCE_PARTIAL] };
    const parts = L.checkedParts([both], []);
    equal(parts.clear, []);
    equal(parts.notChecked.map((entry) => [entry.kind, entry.reason]), [
      ["moe_imbalance", "not judged whole (routers low not judged): " + IMBALANCE_PARTIAL.reason],
      ["starved_experts", "not judged whole (routers low not judged): " + STARVE_PARTIAL.reason],
    ]);
    equal(L.partialReason({ value: "checked", routers_not_judged: ["low"] }, [STARVE_PARTIAL], "moe_imbalance"), "not judged whole (routers low not judged)");
  },

  "an attention kind that names modules not read reads the reason of the attention entry, not a layers entry"() {
    const both = { rank: 0, kind_checks: { attention_collapse: { value: "checked", modules_not_judged: ["blocks.1"] },
      dead_activations: { value: "checked", modules_not_judged: ["unused"] } }, not_checked: [LAYERS, ATTENTION_PARTIAL] };
    equal(L.checkedParts([both], []).notChecked.map((entry) => [entry.kind, entry.reason]), [
      ["attention_collapse", "not judged whole (modules blocks.1 not read at one probe or more): " + ATTENTION_PARTIAL.reason],
      ["dead_activations", "not judged whole (modules unused not judged): " + LAYERS.reason],
    ]);
  },

  "each attention kind says its modules were not read at one probe or more, and a layers kind still says not judged"() {
    const check = { value: "checked", modules_not_judged: ["blocks.0", "<b>blocks.1</b>"] };
    for (const kind of ATTENTION_KINDS) {
      equal(L.partialReason(check, [LAYERS, ATTENTION_PARTIAL], kind),
        "not judged whole (modules blocks.0, <b>blocks.1</b> not read at one probe or more): " + ATTENTION_PARTIAL.reason, kind);
    }
    for (const kind of ["dead_activations", "activation_spike"]) {
      equal(L.partialReason(check, [LAYERS, ATTENTION_PARTIAL], kind), "not judged whole (modules blocks.0, <b>blocks.1</b> not judged): " + LAYERS.reason, kind);
    }
  },

  "the attention kinds with no module read, or beside a reader that could not list its modules, are not checked with the entry's reason"() {
    for (const [name, entry] of Object.entries({ none: ATTENTION_NONE, reader_failed: ATTENTION_READER })) {
      const parts = L.checkedParts([attentionUnavailable(entry)], []);
      equal(parts.clear, ["grad_spike"], name + ": no attention kind is clear");
      equal(parts.notChecked, ATTENTION_KINDS.slice().sort().map((kind) => ({ kind, reason: entry.reason, value: "not_checked", ranks: null })), name);
    }
  },

  "a partial key with no entry beside it still keeps the kind out of the clear list"() {
    const parts = L.checkedParts([{ rank: 0, kind_checks: { data_stalled: { value: "checked", reasons_not_judged: ["same_batch"] } } }], []);
    equal(parts.clear, []);
    equal(parts.notChecked[0].reason, "not judged whole (same_batch not looked for)");
    equal(L.partialReason({ value: "checked" }, []), "");
    equal(L.partialReason({ value: "checked", modules_not_judged: [] }, [LAYERS]), "");
  },

  "a degraded status from each new entry gives no check mark and no up to date in the verdict"() {
    const ranks = L.joinRanks([0].map((rank) => ({ rank, attempt: 1, last_step: 69, report: { attempt: 1, last_step: 69 } })),
      { ranks: [{ rank: 0, attempt: 1, state: "finished", last_step: 69 }] });
    const runs = {
      data_hash: [CASES.reasons_not_judged, ["data_hash"]],
      layers: [CASES.modules_not_judged, ["layers"]],
      starve_traffic_partial: [CASES.routers_not_judged, ["starve_traffic"]],
      starve_traffic_none: [{ kind: "starved_experts", check: { value: "unavailable", reason: STARVE_NONE.reason }, entry: STARVE_NONE }, ["starve_traffic"]],
      imbalance_traffic_partial: [CASES.imbalance_routers_not_judged, ["imbalance_traffic"]],
      imbalance_traffic_none: [{ kind: "moe_imbalance", check: { value: "unavailable", reason: IMBALANCE_NONE.reason }, entry: IMBALANCE_NONE }, ["imbalance_traffic"]],
      attention_not_read_partial: [CASES.attention_modules_not_judged, ["attention_not_read"]],
      attention_not_read_none: [{ kind: "attention_collapse", report: attentionUnavailable(ATTENTION_NONE) }, ["attention_not_read"], 3],
      attention_reader_failed: [{ kind: "attention_collapse", report: attentionUnavailable(ATTENTION_READER) }, ["attention_not_read"], 3],
    };
    for (const [name, [item, checks, off = 1]] of Object.entries(runs)) {
      const status = degraded(checks);
      const parts = L.checkedParts([item.report || report(0, item.kind, item.check, item.entry)], []);
      check(!parts.clear.includes(item.kind), name + ": the kind is not listed clear");
      const standing = L.runStanding({ incidents: [], ranks, status, first: 0, last: 69 });
      equal([standing.look, standing.partial, standing.mark], [false, true, "not_checked"], name + ": no check mark");
      equal(standing.words, "Not judged whole: the server says degraded: not checked: " + checks.join(", "), name);
      const verdict = L.verdictLines({ incidents: [], parts, first: 0, last: 69, ranks, status });
      equal(verdict.lead, "The server does not call this run healthy (degraded): not checked: " + checks.join(", ") + ".", name);
      equal(verdict.second, "Nothing fired in 1 kind checked over steps 0 to 69; " + (off === 1 ? "1 kind was" : off + " kinds were") + " not checked.", name);
      for (const text of [verdict.lead, verdict.second, standing.words]) check(!/up to date/.test(text), name + ": " + text);
    }
  },
};
