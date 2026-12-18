// The page's pure functions (server/ui/js/logic.js): routes, words and numbers, incidents, the series table, the
// ribbon's layout, the order of runs and the sentences. Run by run.mjs; each test is a function that throws on a
// failure.

import * as L from "../../ui/js/logic.js";

function equal(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + e);
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

function near(actual, expected, what) {
  if (Math.abs(actual - expected) > 1e-9) throw new Error((what || "") + ": got " + actual + ", wanted " + expected);
}

export const tests = {
  "the clear part is whole only when every rank's current report reaches every stored step, all read, none left out"() {
    const at = (rank, report, last) => ({ rank, attempt: 1, last_step: last === undefined ? 169 : last, report: report === null ? null : { attempt: 1, last_step: report } });
    const joined = (list) => L.joinRanks(list, { ranks: list.map((rank) => ({ rank: rank.rank, attempt: 1, state: "finished", last_step: rank.last_step })) });
    const read = { total: 2, read: 2, failed: [], pending: 0 };
    const whole = L.clearStanding({ ranks: joined([at(0, 169), at(1, 169)]), first: 0, last: 169, reading: read, count: 3 });
    equal([whole.whole, whole.fill, whole.mark, whole.legend, whole.heading], [true, "fill-clear", "clear", "3 checked and clear", "Checked and clear"]);
    const behind = L.clearStanding({ ranks: joined([at(0, 119), at(1, 169)]), first: 0, last: 169, reading: read, count: 3 });
    equal([behind.whole, behind.fill, behind.mark], [false, "fill-none", "unknown"], "behind");
    equal(behind.legend, "3 checked and clear through step 119; steps 120 to 169 not judged yet");
    equal(behind.heading, "Checked and clear through step 119; steps 120 to 169 not judged yet");
    const missing = L.clearStanding({ ranks: joined([at(0, 169), { rank: 1, attempt: 1, last_step: 169, report: null }]), first: 0, last: 169, reading: read, count: 3 });
    equal([missing.whole, missing.legend], [false, "3 checked and clear on 1 of 2 ranks' reports; rank 1 has no current report"], "a rank with no current report");
    const none = L.clearStanding({ ranks: joined([{ rank: 0, attempt: 1, last_step: 169, report: null }]), first: 0, last: 169, count: 3 });
    equal([none.whole, none.heading], [false, "Checked and clear, but no rank has a current report"], "no current report");
    const omitted = L.clearStanding({ ranks: joined([at(0, 169), at(1, 169)]), first: 0, last: 169, omitted: 3, reading: read, count: 3 });
    equal([omitted.whole, omitted.legend], [false, "3 checked and clear on the 2 ranks read; 3 ranks of the run not read"], "ranks left out");
    const pending = L.clearStanding({ ranks: joined([at(0, 169), at(1, 169)]), first: 0, last: 169, reading: { total: 2, read: 1, failed: [], pending: 1 }, count: 3 });
    equal([pending.whole, pending.legend], [false, "3 checked and clear on 1 of 2 ranks' reports read so far"], "reports being read");
    const failed = L.clearStanding({ ranks: joined([at(0, 169), at(1, 169)]), first: 0, last: 169, reading: { total: 2, read: 1, failed: [1], pending: 0 }, count: 3 });
    equal([failed.whole, failed.legend], [false, "3 checked and clear on 1 of 2 ranks' reports read; the report of rank 1 could not be read"], "a report not read");
    const stale = L.clearStanding({ ranks: joined([at(0, 169), at(1, 169)]), first: 0, last: 169, reading: read, stale: true, count: 3 });
    equal([stale.whole, stale.fill, stale.mark, stale.legend], [false, "fill-none", "unknown", "3 checked and clear"], "last known (the view adds its words)");
  },

  "a rank shown from its report read before is named with that report's own step and keeps every judgement qualified"() {
    const ranks = L.joinRanks([0, 1].map((rank) => ({ rank, attempt: 1, last_step: 200, report: { attempt: 1, last_step: 200 } })),
      { ranks: [0, 1].map((rank) => ({ rank, attempt: 1, state: "finished", last_step: 200 })) });
    const healthy = { run_state: { state: "healthy", reasons: [] } };
    const one = { total: 2, read: 1, failed: [], pending: 1, earlier: [{ rank: 1, step: 100 }] };
    const standing = L.clearStanding({ ranks, first: 0, last: 200, reading: one, count: 3 });
    equal([standing.whole, standing.fill, standing.mark], [false, "fill-none", "unknown"], "a rank refreshing is not clear");
    equal(standing.heading, "Checked and clear on 1 of 2 ranks' reports read so far; what rank 1 checked is shown from its report through step 100");
    equal(L.readingWhy(one), "1 of 2 ranks' reports read so far; what rank 1 checked is shown from its report through step 100");
    equal(L.reportsReadNote(one), "Read from 1 of 2 ranks' reports so far; the others are being read. " +
      "What rank 1 checked is shown from its report through step 100 until its current report is read.");
    const run = L.runStanding({ incidents: [], ranks, status: healthy, first: 0, last: 200, reading: one });
    equal([run.partial, run.mark], [true, "not_checked"], "the run is not judged whole");
    const two = { total: 2, read: 0, failed: [0, 1], pending: 0, earlier: [{ rank: 0, step: 90 }, { rank: 1, step: 100 }] };
    equal(L.clearStanding({ ranks, first: 0, last: 200, reading: two, count: 3 }).legend,
      "3 checked and clear on 0 of 2 ranks' reports read; the reports of ranks 0, 1 could not be read; what ranks 0, 1 checked is shown from their reports through steps 90 to 100");
    equal(L.reportsReadNote(two), "Read from 0 of 2 ranks' reports. The reports of ranks 0, 1 could not be read, so what they checked is not known. " +
      "What ranks 0, 1 checked is shown from their reports through steps 90 to 100 until their current reports are read.");
    const counted = { total: 2, read: 2, failed: [], pending: 0, earlier: [{ rank: 1, step: 100 }] };
    equal(L.clearStanding({ ranks, first: 0, last: 200, reading: counted, count: 3 }).whole, false, "a report shown from before never reads clear");
    equal(L.reportMatches({ attempt: 1, last_step: 200, steps: 201, rebuilds: 0 }, { attempt: 1, last_step: 200, steps: 201, rebuilds: 0, incidents: 2 }), true);
    equal(L.reportMatches({ attempt: 1, last_step: 100, steps: 101, rebuilds: 0 }, { attempt: 1, last_step: 200, steps: 201, rebuilds: 0 }), false, "older");
    equal(L.reportMatches({ attempt: 1, last_step: 300 }, { attempt: 1, last_step: 200 }), false, "newer than the summary");
    equal(L.reportMatches({ attempt: 2, last_step: 200 }, { attempt: 1, last_step: 200 }), false, "another attempt");
    equal(L.reportMatches({ attempt: 1, last_step: 200, rebuilds: 1 }, { attempt: 1, last_step: 200, rebuilds: 0 }), false, "judged again");
    equal(L.reportMatches({ attempt: 1, last_step: 200 }, { attempt: 1, last_step: 200, steps: null, rebuilds: null }), true, "a fact the summary does not give");
    equal([L.reportMatches(null, { attempt: 1, last_step: 200 }), L.reportMatches({ attempt: 1, last_step: 200 }, null)], [false, false]);
  },

  "routes parse and are written back, a run ID kept whole"() {
    equal(L.parseRoute(""), { view: "runs" });
    equal(L.parseRoute("#/runs"), { view: "runs" });
    equal(L.parseRoute("#/runs/abc"), { view: "run", run: "abc" });
    equal(L.parseRoute("#/runs/abc/ranks"), { view: "ranks", run: "abc" });
    equal(L.parseRoute("#/runs/abc/incidents/rank0%3Agrad_spike%3A250%3Aw"), { view: "incident", run: "abc", key: "rank0:grad_spike:250:w" });
    equal(L.parseRoute("#/runs/abc/incidents/").view, "missing");
    equal(L.parseRoute("#/elsewhere").view, "missing");
    equal(L.parseRoute("#/runs/%E0%A4%A").view, "missing");
    for (const run of ["a.b-c_d", "with/slash", "<img src=x onerror=alert(1)>", "run 1"]) {
      for (const route of [{ view: "run", run }, { view: "ranks", run }, { view: "incident", run, key: "rank0:grad_spike:12:a/b c" }]) {
        equal(L.parseRoute(L.routeHash(route)), route, run);
      }
    }
    equal(L.routeHash({ view: "runs" }), "#/runs");
  },

  "steps and numbers are written plainly"() {
    equal(L.formatStep(0), "0");
    equal(L.formatStep(1234567), "1,234,567");
    equal(L.formatStep(-1200), "-1,200");
    equal(L.formatStep(null), "unknown");
    equal(L.stepText(450), "step 450");
    equal(L.stepText(450, 450), "step 450");
    equal(L.stepText(450, 1469), "steps 450 to 1,469");
    equal(L.formatNumber(31.911172241777734), "31.91");
    equal(L.formatNumber(0.004280047956854105), "0.00428");
    equal(L.formatNumber(0.000734687087729494), "7.35e-4");
    equal(L.formatNumber(123456.7), "1.23e5");
    equal(L.formatNumber(61303.94744474739), "61,304");
    equal(L.formatNumber(7438.566961288422), "7,439");
    equal(L.formatNumber(999.44), "999.4");
    equal(L.formatNumber(2), "2");
    equal(L.formatNumber(0.25), "0.25");
    equal(L.formatNumber(NaN), "NaN");
    equal(L.formatNumber(-Infinity), "-inf");
    equal(L.plural(1, "run", "runs"), "1 run");
    equal(L.plural(1200, "run", "runs"), "1,200 runs");
  },

  "how long ago is said in seconds, minutes, hours or days"() {
    const now = 1_000_000_000;
    equal(L.ago(now - 3_000, now), "3 s ago");
    equal(L.ago(now + 5_000, now), "0 s ago");
    equal(L.ago(now - 4 * 60_000, now), "4 min ago");
    equal(L.ago(now - 5 * 3_600_000, now), "5 h ago");
    equal(L.ago(now - 72 * 3_600_000, now), "3 days ago");
    equal(L.ago(undefined, now), "");
  },

  "every kind has words, its acronyms kept"() {
    equal(Object.keys(L.KIND_WORDS).sort(), Object.keys(L.KIND_CLASS).sort());
    for (const [kind, text] of Object.entries(L.KIND_WORDS)) {
      if (text.charAt(0) !== text.charAt(0).toUpperCase()) throw new Error(kind + ": " + text);
      for (const [part, acronym] of [["moe", "MoE"], ["lr", "LR"], ["gpu", "GPU"], ["nan", "NaN"]]) {
        if (kind.split("_").includes(part) && !text.includes(acronym)) throw new Error(kind + " lost " + acronym + ": " + text);
      }
      equal(L.kindWords(kind), text);
    }
    equal(L.kindWords("moe_imbalance"), "MoE imbalance");
    equal(L.kindWords("resume_lr_change"), "Resume LR change");
    equal(L.kindWords("a_new_gpu_kind"), "A new GPU kind");
    equal(L.fieldLabel("median_before"), "Median before");
    equal(L.fieldLabel("grad_norm"), "Gradient norm");
    equal(L.fieldLabel("lr"), "LR");
  },

  "a record that holds a measure twice names the total, which on a sharded rank is not the whole model's"() {
    equal(L.recordLabel("grad_spike", "grad_norm"), "Total gradient norm");
    equal(L.recordLabel("grad_spike", "baseline"), "Baseline of the total");
    equal(L.recordLabel("grad_spike", "ratio"), "Ratio of the total to its baseline");
    equal(L.recordLabel("grad_spike", "score"), "Score of the total");
    equal(L.recordLabel("grad_spike", "parameters"), "Parameters, each against its own baseline");
    equal(L.recordLabel("grad_spike", "spike_steps"), "Spike steps");
    equal(L.recordLabel("moe_imbalance", "diversity"), "Diversity");
  },

  "each of the 39 kinds has its class"() {
    equal(Object.keys(L.KIND_CLASS).length, 39);
    equal(L.classOf({ kind: "resume_config_mismatch" }), "observation");
    equal(L.classOf({ kind: "frozen_weights_changed" }), "invariant");
    equal(L.classOf({ kind: "replica_drift" }), "invariant");
    equal(L.classOf({ kind: "grad_spike", class: "observation" }), "observation");
    equal(L.classOf({ kind: "something_new" }), "unknown");
  },

  "an incident's span runs to the latest step its fields name"() {
    equal(L.incidentSpan({ step: 250, spike_steps: [250, 251, 269] }), { first: 250, last: 269 });
    equal(L.incidentSpan({ step: 250, confirmed_step: 252 }), { first: 250, last: 252 });
    equal(L.incidentSpan({ step: 30, through_step: 32 }), { first: 30, last: 32 });
    equal(L.incidentSpan({ step: 999, last_step: 1010, steps: 1 }), { first: 999, last: 1010 });
    equal(L.incidentSpan({ step: 7 }), { first: 7, last: 7 });
  },

  "what an incident names is found in its fields"() {
    equal(L.locate({ router: "model.layers.11.router", layer: 12 }), { name: "model.layers.11.router", more: 0 });
    equal(L.locate({ parameters: [{ name: "a.w" }, { name: "b.w" }] }), { name: "a.w", more: 1 });
    equal(L.locate({ parameters: ["w1", "w2", "w1"] }), { name: "w1", more: 1 });
    equal(L.locate({ parameters: { w1: {}, w2: {} } }), { name: "w1", more: 1 });
    equal(L.locate({ modules: [{ module: "blk.0" }] }), { name: "blk.0", more: 0 });
    equal(L.locate({ experts: [{ router: "r1" }, { router: "r2" }, { router: "r1" }] }), { name: "r1", more: 1 });
    equal(L.locate({ step: 1 }), null);
    equal(L.locationText({ name: "w1", more: 2 }), "w1 and 2 more");
  },

  "the report's sentence is used as given, else the kind and what locates it"() {
    equal(L.incidentSentence({ kind: "grad_spike", step: 1, sentence: "  Said by the judge.  " }), "Said by the judge.");
    equal(L.incidentSentence({ kind: "grad_spike", step: 250, spike_steps: [250, 260], parameters: [{ name: "a.<b>" }] }),
      "Gradient spike at steps 250 to 260 in a.<b>.");
    equal(L.incidentSentence({ kind: "stalled_weights", step: 249, sentence: "" }), "Stalled weights at step 249.");
    equal(L.incidentSentence({ kind: "replica_drift", step: 3, parameters: ["0.weight"], group: [0, 1] }),
      "Replica drift at step 3 in 0.weight on ranks 0, 1.");
    equal(L.incidentSentence({ kind: "job_stalled", step: 976, ranks: [1] }), "Job stalled at step 976 on rank 1.");
    equal(L.incidentSentence({ kind: "grad_spike", step: 5, rank: 2 }), "Gradient spike at step 5.");
  },

  "a run's incidents are the ranks' and the status's, earliest first"() {
    const status = {
      incidents: [{ kind: "rank_silent", step: 90, ranks: [3] }],
      replica: { replica_drift: [{ step: 5, parameters: ["w"], group: [0, 1] }, { step: 1, parameters: ["w"], group: [0, 1] }],
        probe: { incidents: [{ step: 2, blocks: ["b"] }] } },
    };
    const merged = L.mergeIncidents([{ kind: "grad_spike", class: "observation", step: 5, rank: 0 }, null, "text"], status);
    equal(merged.length, 5, "the two that are not incidents are left out");
    const kinds = L.mergeIncidents([{ kind: "grad_spike", class: "observation", step: 5, rank: 0 }], status).map((i) => i.kind + "@" + i.step);
    equal(kinds, ["replica_drift@1", "replica_activation_mismatch@2", "replica_drift@5", "grad_spike@5", "rank_silent@90"]);
    equal(L.mergeIncidents([], null), []);
    equal(L.rankText({ group: [0, 1] }), "ranks 0, 1");
    equal(L.rankText({ rank: 4 }), "rank 4");
  },

  "each kind's series, or why there is none"() {
    const spike = { kind: "grad_spike", ratio: 13.8, baseline: 2.3, parameters: [{ name: "k.w", ratio: 7438, baseline: 0.0043 }] };
    equal(L.seriesFor(spike), { kind: "param_grad", name: "k.w", label: "Gradient norm of k.w", rule: { value: 0.0043, label: "baseline" } });
    equal(L.seriesFor({ kind: "grad_spike", ratio: 40, baseline: 1, parameters: [] }).kind, "grad_norm");
    // Step 15: the pre-clipping norm is 100 and the post-clipping norm stays 1. The chart is the pre-clipping series.
    const clippedSpike = { kind: "grad_spike", step: 15, ratio: 100, baseline: 1, grad_norm: 100, parameters: [] };
    equal(L.seriesFor(clippedSpike, { step: 15, grad_norm: 1, clip_grad_norm: 100 }),
      { kind: "clip_grad_norm", label: "Total gradient norm before clipping", rule: { value: 1, label: "baseline" } });
    equal(L.seriesFor(clippedSpike, { step: 15, grad_norm: 100, clip_grad_norm: null }).kind, "grad_norm");
    equal(L.seriesFor({ kind: "update_spike", threshold: 0.0007, parameters: [{ name: "w" }] }),
      { kind: "param_update", name: "w", label: "Update size (RMS) of w", rule: { value: 0.0007, label: "threshold" } });
    equal(L.seriesFor({ kind: "stalled_weights", parameters: ["a.w"] }).name, "a.w");
    equal(L.seriesFor({ kind: "replica_drift", parameters: { "0.weight": {} } }).name, "0.weight");
    equal(L.seriesFor({ kind: "moe_imbalance", router: "r", diversity: 0.25 }).name, "r.diversity");
    equal(L.seriesFor({ kind: "starved_experts", experts: [{ router: "r9" }] }).name, "r9.diversity");
    equal(L.seriesFor({ kind: "activation_spike", modules: [{ module: "blk", stat: "abs_max", baseline: 1 }] }).name, "blk.abs_max");
    equal(L.seriesFor({ kind: "dead_activations", modules: [{ module: "blk" }] }).name, "blk.zero_frac");
    equal(L.seriesFor({ kind: "non_finite", layers: ["blk"], gradients: [] }).name, "blk.abs_max");
    equal(L.seriesFor({ kind: "loss_scale_trouble" }).kind, "grad_scale");
    equal(L.seriesFor({ kind: "input_starvation" }).kind, "data_wait");
    equal(L.seriesFor({ kind: "resume_lr_change" }).kind, "lr");
    for (const kind of ["routing_entropy_collapse", "attention_collapse", "job_stalled", "repeated_steps",
      "collective_hang", "replica_activation_mismatch", "unheard_of"]) {
      const spec = L.seriesFor({ kind, step: 1 });
      if (!spec.none || spec.kind) throw new Error(kind + " should have no series: " + JSON.stringify(spec));
    }
    for (const kind of Object.keys(L.KIND_CLASS)) {
      const spec = L.seriesFor({ kind, step: 1 });
      if (!spec.none && !spec.kind) throw new Error(kind + ": neither a series nor why not");
    }
    equal(L.seriesFor({ kind: "reply_terminator_masked", step: 1 }), L.seriesFor({ kind: "loss_mask_empty", step: 1 }));
  },

"the series of the readings in the records' own fields, each in its own unit"() {
    const collapse = L.seriesFor({ kind: "routing_entropy_collapse", router: "blk.3.gate", baseline: 0.8, n_experts: 8, share: 0.2 });
    equal([collapse.kind, collapse.name, collapse.rule.label], ["token_entropy", "blk.3.gate", "baseline"]);
    if (Math.abs(collapse.rule.value - 0.8 * Math.log(8)) > 1e-12) throw new Error("the baseline is a share of ln 8: " + collapse.rule.value);
    equal(L.seriesFor({ kind: "routing_entropy_collapse", router: "r", baseline: 0.8 }).rule, null);
    equal(L.seriesFor({ kind: "attention_collapse", modules: [{ module: "blk.0.attn", baseline: 0.7 }] }),
      { kind: "attention", name: "blk.0.attn.entropy_share", label: "Attention entropy share (mean over heads) of blk.0.attn", rule: { value: 0.7, label: "baseline" } });
    equal(L.seriesFor({ kind: "attention_logit_growth", modules: [{ module: "a" }] }).name, "a.max_logit");
    equal([L.seriesFor({ kind: "memory_growth" }).kind, L.seriesFor({ kind: "memory_growth" }).name], ["memory", "allocated"]);
    equal(L.seriesFor({ kind: "memory_pressure", total: 80 }).rule, { value: 80, label: "device memory" });
    equal(L.seriesFor({ kind: "allocator_retries" }).name, "alloc_retries");
    equal([L.seriesFor({ kind: "gpu_throttled" }).kind, L.seriesFor({ kind: "gpu_throttled" }).name], ["gpu", "sm_clock_mhz"]);
    equal(L.seriesFor({ kind: "hardware_errors", ecc_uncorrected: 3, ecc_uncorrected_at_start: 1 }).name, "ecc_uncorrected");
    if (!/Xid events/.test(L.seriesFor({ kind: "hardware_errors", xid: [79], ecc_uncorrected: 1, ecc_uncorrected_at_start: 1 }).none || "")) throw new Error("Xid alone is no series, and says why");
    equal(L.seriesFor({ kind: "allocator_retries", alloc_retries: 0, ooms: 2 }).name, "ooms");
    equal(L.seriesFor({ kind: "allocator_retries", alloc_retries: 4, ooms: 2 }).name, "alloc_retries");
    if (!L.seriesFor({ kind: "routing_entropy_collapse" }).none) throw new Error("no router, no series");
    if (!L.seriesFor({ kind: "attention_uniform", modules: [] }).none) throw new Error("no module, no series");
  },

  "the router an incident names, and its experts numbered from 1"() {
    equal(L.routerFor({ kind: "moe_imbalance", router: "r", overloaded: [5, 2], dead: [7, 2] }), { router: "r", named: [2, 5, 7], note: null,
      ranked: [{ expert: 5, why: "overloaded" }, { expert: 2, why: "overloaded" }, { expert: 7, why: "dead" }] });
    if (!L.routerFor({ kind: "moe_imbalance", overloaded: [1] }).none) throw new Error("no router named");
    const starved = L.routerFor({ kind: "starved_experts", experts: [{ router: "a", expert: 3 }, { router: "b", expert: 1 }, { router: "a", expert: 1 }, { router: null, expert: 2 }] });
    equal([starved.router, starved.named], ["a", [1, 3]]);
    if (!starved.note.startsWith("2 starved experts of other routers")) throw new Error(starved.note);
    if (!L.routerFor({ kind: "starved_experts", experts: [{ router: null, expert: 2 }] }).none) throw new Error("no router of the experts");
    const entropy = L.routerFor({ kind: "routing_entropy_collapse", router: "g" });
    equal([entropy.router, entropy.named], ["g", []]);
    if (!/token's routing entropy/.test(entropy.note)) throw new Error(entropy.note);
    equal(L.routerFor({ kind: "grad_spike" }), null);
    equal(L.routerQuery("a b&c", { from: 10.5, to: 99.2, points: 9000 }), "name=a%20b%26c&from_step=10&to_step=100&points=2000");
    equal(L.routerQuery("r", { points: 1 }), "name=r&points=5");
  },

  "a cell shows the step farthest from an even share, and none of a step's tokens as the far end"() {
    const column = { steps: 100, tokens: [100, 100, 100, 100], low: [0.25, 0, 0.2, 0.05], high: [0.9, 0.3, 0.3, 0.26] };
    const dominant = L.heatmapCell(column, 0, 4);
    if (!(dominant.value > 0.6 && !dominant.zero)) throw new Error("the dominant step: " + JSON.stringify(dominant));
    const starved = L.heatmapCell(column, 1, 4);
    equal([starved.value, starved.zero], [-1, true]);
    const near = L.heatmapCell(column, 2, 4);
    if (!(near.value < 0 && near.value > -0.2)) throw new Error("0.2 is farther from 0.25 than 0.3 on a log scale: " + near.value);
    if (!(L.heatmapCell(column, 3, 4).value < -0.7)) throw new Error("one step of a fifth of an even share is not averaged away");
    equal(L.heatmapCell(null, 0, 4), { state: "absent" });
    equal(L.heatmapCell({ steps: 3, tokens: [0, 0], low: null, high: null }, 0, 2), { state: "idle" });
  },

  "the colours run from blue through grey to orange, in each theme its own"() {
    for (const dark of [false, true]) {
      const scale = dark ? L.HEATMAP_SCALE.dark : L.HEATMAP_SCALE.light;
      equal([L.heatmapColour(-1, dark), L.heatmapColour(0, dark), L.heatmapColour(1, dark), L.heatmapColour(0.04, dark)],
        [scale.fewer, scale.even, scale.more, scale.even]);
      const steps = [-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1].map((v) => L.heatmapColour(v, dark));
      if (new Set(steps).size !== 7) throw new Error("seven distinct steps: " + steps);
      if (!/^#[0-9a-f]{6}$/.test(L.heatmapColour(-0.5, dark))) throw new Error("a hex colour");
      const legend = L.heatmapLegend(dark);
      equal(legend.map((item) => item.colour || item.empty || (item.split && "split")).slice(-3), ["idle", "absent", "split"]);
      equal(legend[legend.length - 1].split, { fewer: scale.fewer, more: scale.more });
      const banded = L.heatmapLegend(dark, 4);
      if (!banded[banded.length - 1].label.startsWith("a row is a band of up to 4 experts")) throw new Error("the band in the legend");
      equal(L.heatmapLegend(dark, 1).length, legend.length);
      equal(legend[0].colour, scale.fewer);
      equal(L.HEATMAP_EMPTY, { idle: "hatch", absent: "dots" });
    }
    if (L.heatmapColour(-1, true) === L.heatmapColour(-1, false)) throw new Error("the dark theme has its own ends");
    // The dark middle is a grey with no tint, apart from the black ground (#000000), the surface (#111111) and the rule
    // (#2B2B2B) of the dark theme, and far from both ends.
    const even = L.HEATMAP_SCALE.dark.even;
    check(/^#([0-9a-f]{2})\1\1$/.test(even), "the dark middle is a neutral grey: " + even);
    check(!["#000000", "#111111", "#2b2b2b"].includes(even), "the dark middle is none of the ground, the surface and the rule");
    const lum = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255)
      .map((c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4))).reduce((sum, c, at) => sum + c * [0.2126, 0.7152, 0.0722][at], 0);
    const ratio = (a, b) => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05);
    check(ratio(even, "#111111") >= 1.4 && ratio(even, "#2b2b2b") >= 1.1, "the dark middle stands apart from the surface and the rule");
    check(ratio(even, L.HEATMAP_SCALE.dark.fewer) >= 4.5 && ratio(even, L.HEATMAP_SCALE.dark.more) >= 4.5, "the dark middle stands apart from both ends");
  },

  "a share in words is never rounded to nothing"() {
    equal([L.shareText(0), L.shareText(1e-6), L.shareText(1 / 64), L.shareText(0.9), L.shareText(1)], ["0%", "under 0.1%", "1.6%", "90%", "100%"]);
  },

  "the heatmap's columns sit on the ribbon's extent and its rows fit"() {
    const matrix = { experts: 64, from_step: 0, to_step: 100, width: 10, columns: new Array(10).fill(null) };
    const whole = L.heatmapGeometry(matrix, { first: 0, last: 99 }, 64, 1064, 360);
    equal([whole.columns.length, whole.columns[0].x, whole.columns[0].width, whole.columns[9].x + whole.columns[9].width], [10, 64, 100, 1064]);
    equal([whole.rows[0].height, whole.height, whole.band], [5, 320, 1]);
    const zoomed = L.heatmapGeometry(matrix, { first: 25, last: 44 }, 0, 200, 360);
    equal(zoomed.columns.map((c) => [c.at, c.x, c.width]), [[2, 0, 50], [3, 50, 100], [4, 150, 50]]);
    equal(L.heatmapGeometry({ ...matrix, experts: 4 }, { first: 0, last: 99 }, 0, 100, 360).rows[0].height, 14);
    const sixtyFour = L.heatmapRows(64, [18, 19, 40], 360, 1);
    equal(L.heatmapRowLabels(sixtyFour.rows, sixtyFour.featured, 12).labels.map((k) => k.expert), [1, 18, 19, 40, 64]);
    const marks = L.heatmapMarks({ first: 20, last: 29 }, 25, { first: 0, last: 99 }, whole.x, whole.height);
    equal([marks.bracket.from, marks.bracket.to, marks.tip], [264, 364, 319]);
    if (!(marks.bracket.above + 2 <= 0 && marks.bracket.below >= whole.height)) throw new Error("the incident's marks lie on the cells");
    equal(L.heatmapMarks({ first: 200, last: 210 }, 205, { first: 0, last: 99 }, whole.x, 10), { bracket: null, tip: null });
  },

  "every expert the report names keeps a row of its own, whatever the number of experts and the screen's pixels"() {
    for (const experts of [8, 64, 384, 2048]) {
      for (const ratio of [1, 2]) {
        const named = experts > 1000 ? [9, 1500] : [experts > 8 ? 9 : 3];
        const { rows, height, featured } = L.heatmapRows(experts, named, 360, ratio);
        const what = experts + " experts at ratio " + ratio;
        if (height > 360) throw new Error(what + ": " + height + " pixels tall");
        for (const expert of named) {
          const own = rows.find((row) => row.first === expert - 1);
          if (!own || own.last !== expert - 1 || !own.own || !featured.includes(expert)) throw new Error(what + ": expert " + expert + " has no row of its own");
        }
      }
    }
    equal(L.heatmapRows(8, [3], 360, 1).rows.map((row) => row.height), [14, 14, 14, 14, 14, 14, 14, 14]);
  },

  "a realistic incident: hundreds of experts named, the one singled out labelled, the height within its limit"() {
    const cases = [
      [384, L.routerFor({ kind: "moe_imbalance", router: "r", overloaded: [9], dead: Array.from({ length: 284 }, (_, at) => at + 10) })],
      [2048, L.routerFor({ kind: "moe_imbalance", router: "r", overloaded: [9], dead: Array.from({ length: 1499 }, (_, at) => at + 10) })],
      [64, L.routerFor({ kind: "moe_imbalance", router: "r", overloaded: [9], dead: Array.from({ length: 40 }, (_, at) => at + 20) })],
      [8, L.routerFor({ kind: "starved_experts", experts: [{ router: "r", expert: 3, window_share: 0.01 }] })],
    ];
    for (const [experts, spec] of cases) {
      for (const ratio of [1, 1.5, 2, 3]) {
        const what = experts + " experts, " + spec.named.length + " named, at ratio " + ratio;
        const layout = L.heatmapRows(experts, spec, 360, ratio);
        const { rows, featured, height } = layout;
        if (height > 360) throw new Error(what + ": " + height + " pixels tall, past 360");
        let next = 0;
        for (const row of rows) {
          if (row.first !== next || row.last < row.first) throw new Error(what + ": the rows skip or repeat an expert at " + row.first);
          next = row.last + 1;
        }
        if (next !== experts) throw new Error(what + ": the rows end at " + next);
        const painted = L.heatmapPaintRows(rows, 16, ratio);
        const tops = painted.map((place) => Math.round(place.top * ratio));
        if (tops.some((top, at) => at > 0 && top <= tops[at - 1])) throw new Error(what + ": two rows on one screen pixel row");
        if (painted.some((place) => Math.round(place.bottom * ratio) - Math.round(place.top * ratio) < (layout.banded ? L.HEATMAP_ROW_PIXELS : 1))) {
          throw new Error(what + ": a row under " + L.HEATMAP_ROW_PIXELS + " screen pixels");
        }
        const first = spec.ranked[0].expert;
        if (featured[0] !== first || featured.length > L.HEATMAP_FEATURED) throw new Error(what + ": featured " + featured);
        const own = rows.find((row) => row.first === first - 1);
        if (!own || own.last !== first - 1 || !own.own) throw new Error(what + ": expert " + first + " has no row of its own");
        const { labels } = L.heatmapRowLabels(rows, featured, 12);
        if (!labels.some((label) => label.expert === first && label.named)) throw new Error(what + ": expert " + first + " is not labelled");
        labels.forEach((a, i) => labels.forEach((b, j) => {
          if (i < j && Math.abs(a.y - b.y) < 12 - 1e-6) throw new Error(what + ": labels " + a.expert + " and " + b.expert + " overlap");
        }));
        const at = painted.find((place) => place.row === own);
        equal(L.heatmapRowAt(painted, (at.top + at.bottom) / 2).first, first - 1);
        const held = rows.reduce((sum, row) => sum + row.holds, 0);
        if (held !== spec.named.length - featured.length) throw new Error(what + ": " + held + " named experts marked inside rows");
      }
    }
    const [experts, spec] = cases[0];
    const layout = L.heatmapRows(experts, spec, 360, 1);
    const lines = L.heatmapSummary({ experts, from_step: 0, to_step: 10, width: 10, left_out: 0, first_left_out: null, columns: [null] }, spec, layout);
    const text = lines.join(" ");
    for (const want of ["1 overloaded expert: 1 shown on its own row.", "284 dead experts: 7 shown on their own rows, 277 inside the bands marked at the left.",
      "Expert 9 (overloaded) has no share in these steps.", "Expert 10 (dead)"]) {
      if (!text.includes(want)) throw new Error("missing: " + want + "\n" + text);
    }
    if (text.includes("Expert 100 ") || lines.length > 20) throw new Error("the summary lists named experts past the cap: " + lines.length);
    if (!L.heatmapLegend(false, layout.band, true).some((item) => item.tick)) throw new Error("the mark at the left in the legend");
  },

  "eight adjacent featured rows are each labelled at every screen's pixels, though their y are sums of fractions"() {
    // 512 experts, the report naming experts 15 to 22 first and hundreds after them: the featured rows are adjacent,
    // 12 pixels tall, each 12 pixels from the next only up to a float's last digit.
    const spec = L.routerFor({ kind: "moe_imbalance", router: "r", overloaded: [15], dead: Array.from({ length: 300 }, (_, at) => at + 16) });
    for (const ratio of [1, 1.5, 2, 3]) {
      const layout = L.heatmapRows(512, spec, 360, ratio);
      equal(layout.featured, [15, 16, 17, 18, 19, 20, 21, 22]);
      const own = layout.rows.filter((row) => row.own);
      if (own.length !== 8 || own.some((row, at) => at > 0 && row.first !== own[at - 1].first + 1 || row.height !== 12)) {
        throw new Error("ratio " + ratio + ": the featured rows are not 8 adjacent rows 12 pixels tall");
      }
      const { labels, unlabelled } = L.heatmapRowLabels(layout.rows, layout.featured, 12);
      const named = labels.filter((label) => label.named).map((label) => label.expert);
      if (named.join() !== layout.featured.join() || unlabelled.length) {
        throw new Error("ratio " + ratio + ": labelled " + named + ", unlabelled " + unlabelled);
      }
    }
  },

  "the heatmap's label for screen readers says what a row is as the legend and the summary say it"() {
    const range = { first: 0, last: 99 };
    const matrix = { experts: 512, from_step: 0, to_step: 100, width: 10, left_out: 0, first_left_out: null, columns: [null] };
    const spec = L.routerFor({ kind: "moe_imbalance", router: "r", overloaded: [15], dead: Array.from({ length: 300 }, (_, at) => at + 16) });
    const banded = L.heatmapRows(512, spec, 360, 2);
    const label = L.heatmapLabel("r", range, banded);
    const bands = L.heatmapBandWords(banded.band);
    equal(bands, "a row is a band of up to 2 experts");
    if (!label.includes(", with more experts than rows: " + bands + "; experts 15, 16, 17, 18, 19, 20, 21 and 22 have rows of their own;")) throw new Error(label);
    if (label.includes("one row an expert")) throw new Error("a banded map said one row an expert: " + label);
    if (!L.heatmapLegend(false, banded.band, true).some((item) => item.label.startsWith(bands + ","))) throw new Error("the legend's bands");
    if (!L.heatmapSummary(matrix, spec, banded).some((line) => line.includes(bands + ","))) throw new Error("the summary's bands");
    const one = L.heatmapRows(512, { router: "r", named: [7], ranked: [{ expert: 7, why: "starved" }] }, 360, 1);
    if (!L.heatmapLabel("r", range, one).includes("expert 7 has a row of its own;")) throw new Error(L.heatmapLabel("r", range, one));
    const none = L.heatmapRows(2048, null, 360, 1);
    if (!none.banded || !L.heatmapLabel("r", range, none).includes("; no expert has a row of its own;")) throw new Error(L.heatmapLabel("r", range, none));
    equal(L.heatmapLabel("r", range, L.heatmapRows(8, [3], 360, 1)),
      "Heatmap of the tokens each expert of router r took over steps 0 to 99, one row an expert; the text below it says what it shows.");
  },

  "the named are ranked by what the report says of them, and a label too close to another is left to the summary"() {
    const starved = L.routerFor({ kind: "starved_experts", experts: [{ router: "r", expert: 4, window_share: 0.05 }, { router: "r", expert: 30, window_share: 0.001 },
      { router: "r", expert: 2, window_share: 0.02 }] });
    equal(starved.ranked.map((e) => e.expert), [30, 2, 4]);
    const many = L.routerFor({ kind: "moe_imbalance", router: "r", overloaded: [300], dead: Array.from({ length: 20 }, (_, at) => at + 1) });
    equal(L.heatmapFeatured(many, 384), [300, 1, 2, 3, 4, 5, 6, 7]);
    const close = L.heatmapRows(50, [9, 10], 360, 1);
    equal([close.banded, close.rows[0].height], [false, 7]);
    const { labels, unlabelled } = L.heatmapRowLabels(close.rows, close.featured, 12);
    equal([labels.map((k) => k.expert), unlabelled], [[1, 9, 50], [10]]);
    const text = L.heatmapSummary({ experts: 50, from_step: 0, to_step: 10, width: 10, left_out: 0, first_left_out: null, columns: [null] }, { router: "r", named: [9, 10] }, close).join(" ");
    if (!text.includes("Expert 10 (named by the report)")) throw new Error("the summary carries the unlabelled name: " + text);
  },

  "the pointer reads the row painted under it at every screen's pixels"() {
    const heights = [1, 2, 12, 1, 1, 12, 2, 2, 1];
    let y = 0;
    const rows = heights.map((height, at) => { const row = { first: at, last: at, y, height }; y += height; return row; });
    for (const ratio of [1, 1.5, 2, 3]) {
      const painted = L.heatmapPaintRows(rows, 16, ratio);
      for (const place of painted) {
        const a = Math.round(place.top * ratio);
        const b = Math.round(place.bottom * ratio);
        if (b <= a) throw new Error("ratio " + ratio + ": row " + place.row.first + " is painted on no pixel");
        for (const pixel of [a, Math.floor((a + b - 1) / 2), b - 1]) {
          const read = L.heatmapRowAt(painted, (pixel + 0.5) / ratio);
          if (read !== place.row) throw new Error("ratio " + ratio + ": pixel " + pixel + " of row " + place.row.first + " reads " + (read && read.first));
        }
      }
      if (L.heatmapRowAt(painted, 15) !== null) throw new Error("above the rows reads none");
    }
  },

  "the pointer's fractional place picks the cell the paint drew there, on the screen pixels either side of an edge"() {
    // 384 experts at ratio 2 are banded, and the rows' edges fall on half CSS pixels. The canvas's box begins part way
    // into a screen pixel, a fifth or seven tenths of one, and is painted from the nearest whole screen pixel; the pointer
    // is on a screen pixel at its corner or its middle.
    const matrix = { experts: 384, from_step: 0, to_step: 100, width: 10, columns: new Array(10).fill(null) };
    const spec = L.routerFor({ kind: "starved_experts", experts: [{ router: "r", expert: 200, window_share: 0 }] });
    for (const ratio of [1, 1.5, 2, 3]) {
      const geometry = L.heatmapGeometry(matrix, { first: 0, last: 99 }, 64.25, 1000.75, 360, spec, ratio, 16);
      const drawn = { width: 1000, height: 400, ratio };
      if (ratio === 2 && !geometry.painted.some((place) => place.top % 1 !== 0)) throw new Error("ratio 2: no row edge on a half pixel to test");
      for (const part of [0.2, 0.7]) {
        const box = { left: (15 + part) / ratio, top: (240 + part) / ratio, width: 1000, height: 400 };
        const left = Math.round(box.left * ratio);
        const top = Math.round(box.top * ratio);
        const at = (screenX, screenY, middle) => {
          const point = L.canvasPoint((screenX + middle) / ratio, (screenY + middle) / ratio, box, drawn);
          return L.heatmapCellAt(geometry, point.x, point.y);
        };
        const x = left + Math.round(500 * ratio);
        for (let index = 1; index < geometry.painted.length; index += 1) {
          const edge = Math.round(geometry.painted[index].top * ratio);
          for (const [screen, want] of [[top + edge - 1, index - 1], [top + edge, index]]) {
            for (const middle of [0, 0.5]) {
              const cell = at(x, screen, middle);
              if (!cell || cell.row !== geometry.painted[want].row) {
                throw new Error("ratio " + ratio + ", box " + part + " into a pixel: screen pixel " + screen + (middle ? "'s middle" : "'s corner") +
                  " reads " + (cell && cell.row.first) + ", not " + geometry.painted[want].row.first);
              }
            }
          }
        }
        const y = top + Math.round(((geometry.painted[0].top + geometry.painted[0].bottom) / 2) * ratio);
        for (let index = 1; index < geometry.paintedColumns.length; index += 1) {
          const edge = Math.round(geometry.paintedColumns[index].left * ratio);
          if (geometry.paintedColumns[index - 1].right !== geometry.paintedColumns[index].left) throw new Error("ratio " + ratio + ": a seam between columns at " + edge);
          equal([at(left + edge - 1, y, 0).at, at(left + edge, y, 0.5).at], [index - 1, index]);
        }
        if (at(x, top + Math.round(15 * ratio), 0) !== null || at(left + 10, y, 0) !== null) throw new Error("outside the cells reads none");
      }
    }
    // A box drawn at another size than the canvas's (a canvas half as wide on the screen) is scaled back: the pointer
    // on screen pixel 100 of it is at the middle of that pixel, 100.5, doubled.
    equal(L.canvasPoint(110.25, 70.5, { left: 10, top: 20, width: 400, height: 200 }, { width: 800, height: 400, ratio: 1 }), { x: 201, y: 101 });
    equal(L.canvasPoint(10.75, 120.5, { left: 0.5, top: 20, width: 0, height: 0 }, { width: 800, height: 400, ratio: 2 }), { x: 10.25, y: 100.75 });
  },

  "a band keeps its experts' lowest and highest share, and a cell both starved and dominant is drawn split"() {
    const column = { steps: 10, tokens: [10, 10, 10, 10], low: [0.25, 0.25, 0, 0.25], high: [0.25, 0.25, 0.25, 0.9] };
    const band = L.heatmapCell(column, 0, 4, 3);
    equal([band.low, band.high, band.zero], [0, 0.9, true]);
    equal(L.heatmapCell(column, 0, 4, 1).value, 0);
    const both = L.heatmapCell({ steps: 10, tokens: [10, 10], low: [0.2, 0.5], high: [1, 0.5] }, 0, 2);
    equal(both.split, { fewer: Math.log2(0.4) / L.HEATMAP_CLIP, more: 1 / L.HEATMAP_CLIP });
    equal(L.heatmapCell({ steps: 10, tokens: [10, 10], low: [0.3, 0.5], high: [1, 0.5] }, 0, 2).split, null);
    equal(L.heatmapCell({ steps: 10, tokens: [10, 10], low: [0.2, 0.5], high: [0.9, 0.5] }, 0, 2).split, null);
    const splitMatrix = { experts: 4, from_step: 0, to_step: 10, width: 10, left_out: 0, first_left_out: null,
      columns: [{ first: 0, last: 9, steps: 10, no_tokens: 0, tokens: [10, 10, 10, 10], low: [0.1, 0.25, 0.25, 0.25], high: [0.6, 0.25, 0.25, 0.25] }] };
    const text = L.heatmapCellText(splitMatrix, 0, 0);
    if (!text.includes("lowest 10% and highest 60%") || !text.includes("half an even share or less on one step and twice or more on another")) throw new Error(text);
    const summary = L.heatmapSummary(splitMatrix, { router: "r", named: [] }).join(" ");
    if (!summary.includes("1 expert took half an even share or less on one step and twice or more on another of the same column")) throw new Error(summary);
    const bandText = L.heatmapCellText(splitMatrix, 0, 0, 3);
    if (!bandText.startsWith("Experts 1 to 4, step") || !bandText.includes("the lowest share of one of them 10% and the highest 60%")) throw new Error(bandText);
    const banded = L.heatmapSummary(splitMatrix, { router: "r", named: [] }, 3).join(" ");
    if (!banded.includes("a row is a band of up to 3 experts")) throw new Error(banded);
  },

  "the summary beside the heatmap says what it covers and names the experts the report names, from 1"() {
    const column = (low2) => ({ first: 0, last: 9, steps: 10, no_tokens: 0, tokens: [10, 10, 10, 10], low: [0.25, 0.25, low2, 0.25], high: [0.25, 0.25, 0.25, 0.7] });
    const matrix = { experts: 4, from_step: 0, to_step: 40, width: 10, left_out: 2, first_left_out: 31,
      columns: [column(0.25), column(0), null, { first: 30, last: 39, steps: 10, no_tokens: 10, tokens: [0, 0, 0, 0], low: null, high: null }] };
    const lines = L.heatmapSummary(matrix, { router: "r", named: [3], note: "A note." });
    const text = lines.join(" ");
    for (const want of ["Router r: 4 experts over steps 0 to 39, in 4 columns of 10 steps each.", "An even share is 25%",
      "Expert 3 (named by the report): no token on a step, first in steps 10 to 19; highest 25%",
      "Most tokens: Expert 4: lowest 25%, first in steps 0 to 9; highest 70%", "1 column holds no step of this router.",
      "1 column routed no token.", "2 steps' counts could not be drawn",
      "1 expert took no token on some step; 0 experts took more than 4 times an even share on some step.", "the first at step 31.", "A note."]) {
      if (!text.includes(want)) throw new Error("missing: " + want + "\n" + text);
    }
    if (text.includes("Fewest tokens")) throw new Error("the fewest is the named expert, said once");
    const none = L.heatmapSummary({ experts: null, columns: [] }, { router: "layer-03", named: [] }).join(" ");
    if (!none.includes("no counts of router layer-03") || !none.includes("by its layer's place")) throw new Error(none);
    equal(L.heatmapCellText(matrix, 1, 2), "Expert 3, steps 10 to 19: lowest 0% and highest 25% of a step's tokens; 25% over the column (an even share is 25%).");
    equal(L.heatmapCellText(matrix, 2, 0), "Expert 1, steps 20 to 29: no counts stored.");
    equal(L.heatmapCellText(matrix, 3, 0), "Expert 1, steps 30 to 39: no token routed.");
  },

  "a series read's query is encoded, its range whole steps"() {
    equal(L.seriesQuery({ kind: "param_grad", name: "a.<b> c&d" }, { from: 10.4, to: 20.2, points: 500 }),
      "kind=param_grad&name=a.%3Cb%3E%20c%26d&from_step=10&to_step=21&points=500");
    equal(L.seriesQuery({ kind: "grad_norm" }, null), "kind=grad_norm&points=1000");
  },

  "value ticks get the decimals their spacing needs"() {
    equal(L.tickLabels([9.0902, 9.0903, 9.0904]), ["9.0902", "9.0903", "9.0904"]);
    equal(L.tickLabels([0, 10, 20]), ["0", "10", "20"]);
    equal(L.tickLabels([0.2, 0.4, 0.6]), ["0.2", "0.4", "0.6"]);
    equal(L.tickLabels([1000, 2000]), ["1,000", "2,000"]);
    equal(L.tickLabels([0.0001, 0.0002]), ["1e-4", "2e-4"]);
    equal(L.tickLabels([5]), ["5"]);
  },

  "a band over more than 90% of the run is not drawn"() {
    equal(L.bandDrawn({ first: 0, last: 89 }, { first: 0, last: 99 }), true);
    equal(L.bandDrawn({ first: 0, last: 90 }, { first: 0, last: 99 }), false);
    equal(L.bandDrawn({ first: 5, last: 5 }, { first: 0, last: 0 }), false);
  },

  "ticks are evenly spaced steps inside the run"() {
    equal(L.niceTicks(0, 649, 5), [0, 200, 400, 600]);
    equal(L.niceTicks(0, 19, 4), [0, 5, 10, 15]);
    equal(L.niceTicks(7, 7, 4), [7]);
  },

  "the ribbon's spans sit at their steps between the same edges a chart uses"() {
    const incidents = [
      { kind: "moe_imbalance", class: "anomaly", step: 450 },
      { kind: "starved_experts", class: "anomaly", step: 49, spike_steps: [49, 99] },
      { kind: "stalled_weights", class: "invariant", step: 0 },
    ];
    const layout = L.ribbonLayout({ first: 0, last: 649, judged: 599, incidents, x0: 56, x1: 706, rowHeight: 12, rowGap: 4, pad: 6 });
    equal(layout.rows, ["invariant", "anomaly"]);
    near(layout.scale, 1, "a pixel a step");
    const [imbalance, starved, stalled] = layout.spans;
    near(imbalance.x, 506, "step 450");
    equal([imbalance.tick, imbalance.w, imbalance.row, imbalance.y], [true, 2, 1, 22]);
    near(starved.x, 105);
    near(starved.w, 51, "steps 49 to 99");
    equal([stalled.row, stalled.x, stalled.y], [0, 56, 6]);
    equal(layout.height, 6 * 2 + 12 * 2 + 4);
    near(layout.open.x, 656, "the first step not judged");
    near(layout.open.w, 50);
    // The last step ends at x1; a tick there stays inside.
    const end = L.ribbonLayout({ first: 0, last: 9, judged: 9, incidents: [{ kind: "grad_spike", step: 9 }], x0: 0, x1: 100 });
    near(end.spans[0].x + end.spans[0].w, 100, "the last step's right edge");
    equal(end.open, null);
    const none = L.ribbonLayout({ first: 10, last: 10, judged: null, incidents: [], x0: 0, x1: 50 });
    equal(none.rows, [null]);
    equal(none.open, null);
    const four = L.ribbonLayout({ first: 0, last: 9, incidents: [{ kind: "a", class: "invariant", step: 1 },
      { kind: "b", class: "anomaly", step: 1 }, { kind: "c", class: "observation", step: 1 }, { kind: "zz", step: 2 }], x0: 0, x1: 10 });
    equal(four.rows.length, 3, "at most three rows");
    equal(four.spans[3].row, 2, "no known class shares the last row");
  },

  "a liveness incident names its ranks and where each stopped"() {
    const stall = { kind: "job_stalled", step: 29, lost_ranks: [3], ranks: [{ rank: 3, last_step: 17, state: "lost" }] };
    equal(L.incidentSentence(stall), "Job stalled at step 29: rank 3 stopped at step 17 (lost).");
    equal(L.rankText(stall), "rank 3");
    const many = { kind: "rank_silent", step: 9, ranks: [0, 1, 2, 3].map((rank) => ({ rank, last_step: 5 + rank, state: "silent" })) };
    equal(L.stoppedRanks(many), "rank 0 stopped at step 5 (silent), rank 1 stopped at step 6 (silent), rank 2 stopped at step 7 (silent) and 1 more");
    equal(L.incidentSentence({ kind: "job_stalled", step: 4, ranks: [] }), "Job stalled at step 4.");
    equal(L.incidentSentence(Object.assign({ sentence: "The judge's words." }, stall)), "The judge's words.");
  },

  "liveness leads the verdict when the job stalled or a rank stopped"() {
    const rank = (n, state, last) => ({ rank: n, state, last_step: last });
    const eight = [0, 1, 2, 4, 5, 6, 7].map((n) => rank(n, "finished", 29)).concat([rank(3, "lost", 17)]).sort((a, b) => a.rank - b.rank);
    const status = { summary: "stalled", incidents: [{ kind: "job_stalled", step: 29 }] };
    equal(L.livenessLead(status, eight), "Stalled at step 29: rank 3 was lost at step 17; 7 of 8 ranks finished.");
    equal(L.livenessLead({ summary: "active", incidents: [] }, [rank(0, "active", 9), rank(1, "silent", 4)]),
      "Rank 1 is silent at step 4; 1 of 2 ranks is live.");
    equal(L.livenessLead({ summary: "stalled", incidents: [] }, [rank(0, "active", 9), rank(1, "active", 9)]),
      "Stalled at step 9: all 2 ranks are live.");
    equal(L.livenessLead({ summary: "active", incidents: [] }, [rank(0, "active", 9), rank(1, "reconnecting", 9)]), null);
    equal(L.livenessLead({ summary: "finished", incidents: [] }, [rank(0, "finished", 9)]), null);
    equal(L.livenessLead(null, []), null);
  },

  "the ranks view shows a host column only when a rank gives a host"() {
    equal(L.rankColumns([{ rank: 0 }, { rank: 1, host: "" }]), ["Rank", "State", "Last step", "Attempt", "Last heard"]);
    equal(L.rankColumns([{ rank: 0 }, { rank: 1, host: "node-7" }]), ["Rank", "State", "Last step", "Attempt", "Host", "Last heard"]);
  },

  "the kinds not checked are grouped by reason, the largest group first"() {
    const groups = L.groupNotChecked([
      { kind: "memory_growth", reason: "needs system.cuda (system=True)", ranks: null },
      { kind: "attention_collapse", reason: "needs probe with attention (probe=)", ranks: null },
      { kind: "allocator_retries", reason: "needs system.cuda (system=True)", ranks: null },
      { kind: "update_spike", reason: "needs update_rms", ranks: [1] },
      { kind: "memory_pressure", reason: "needs system.cuda (system=True)", ranks: null },
      { kind: "attention_uniform", reason: "needs probe with attention (probe=)", ranks: null },
    ]);
    equal(groups.map((group) => [group.reason, group.kinds.map((entry) => entry.kind)]), [
      ["needs system.cuda (system=True)", ["allocator_retries", "memory_growth", "memory_pressure"]],
      ["needs probe with attention (probe=)", ["attention_collapse", "attention_uniform"]],
      ["needs update_rms", ["update_spike"]],
    ]);
    equal(groups[2].kinds[0].ranks, [1]);
    equal(L.groupNotChecked([]), []);
  },

  "a failed read is tried again sooner first, then every 30 s at most"() {
    equal([1, 2, 3, 4, 5, 9].map((n) => L.retryDelay(n, 5000)), [5000, 10000, 20000, 30000, 30000, 30000]);
  },

  "an incident's key stays its own when an earlier incident comes"() {
    const a = { kind: "grad_spike", rank: 0, step: 250, parameters: [{ name: "w" }] };
    const b = { kind: "moe_imbalance", rank: 0, step: 450, router: "r" };
    const early = { kind: "stalled_weights", rank: 1, step: 10, parameters: ["v"] };
    const key = L.incidentKeys([a, b])[1];
    equal(key, "rank0:moe_imbalance:450:r");
    const s1 = { kind: "starved_experts", rank: 0, step: 49, experts: [{ router: "r", expert: 3 }] };
    const s2 = { kind: "starved_experts", rank: 0, step: 49, experts: [{ router: "r", expert: 7 }] };
    equal(L.incidentKeys([s1, s2]), ["rank0:starved_experts:49:r#3", "rank0:starved_experts:49:r#7"]);
    const m1 = { kind: "moe_imbalance", rank: 0, step: 9, layer: 2 };
    const m2 = { kind: "moe_imbalance", rank: 0, step: 9, layer: 5 };
    equal(L.incidentKeys([m1, m2]), ["rank0:moe_imbalance:9:layer=2", "rank0:moe_imbalance:9:layer=5"]);
    const a1 = { kind: "activation_spike", rank: 1, step: 4, modules: [{ module: "b", stat: "abs_max" }] };
    const a2 = { kind: "activation_spike", rank: 1, step: 4, modules: [{ module: "b", stat: "std" }] };
    equal(L.incidentKey(a1) === L.incidentKey(a2), false);
    equal(L.findIncident([early, a, b], key), 2, "found where it moved to");
    equal(L.findIncident([a], key), -1, "gone: not another incident");
    equal(L.incidentKey({ kind: "job_stalled", step: 29, assessment: "lost_connection", ranks: [] }), "run:job_stalled:lost_connection");
    equal(L.incidentKey({ kind: "job_stalled", step: 31, assessment: "lost_connection", ranks: [] }), "run:job_stalled:lost_connection", "the step moves, the key does not");
  },

  "the same incident keeps its address when an earlier duplicate arrives or leaves"() {
    const drift = (group) => ({ step: 5, parameters: ["w"], source: "replica", launch: "L", group });
    const later = drift([2, 3]);
    const earlier = drift([0, 1]);
    const alone = L.mergeIncidents([], { replica: { replica_drift: [later] } });
    const both = L.mergeIncidents([], { replica: { replica_drift: [earlier, later] } });
    const key = L.incidentKeys(alone)[0];
    const keys = L.incidentKeys(both);
    equal(keys[1], key, "an earlier duplicate arrived");
    equal(keys[0] === keys[1], false, "two incidents told apart by their groups");
    equal(L.findIncident(both, key), 1, "opens the same incident after the arrival");
    equal(L.incidentKeys(L.mergeIncidents([], { replica: { replica_drift: [later] } }))[0], key, "the earlier one left");
    equal(L.findIncident(alone, keys[0]), -1, "the one that left names no other incident");
  },

  "an address made before incidents carried their own identity opens only what it named unambiguously"() {
    const drift = (group) => ({ kind: "replica_drift", step: 5, parameters: ["w"], source: "replica", launch: "L", group });
    const one = [drift([0, 1])];
    const two = [drift([0, 1]), drift([2, 3])];
    equal(L.findIncident(one, "run:replica_drift:5:w"), 0, "the old key of the only incident with it");
    equal(L.findIncident(two, "run:replica_drift:5:w"), -1, "the old key of two incidents names neither");
    equal(L.findIncident(two, "run:replica_drift:5:w~2"), -1, "an old counter address names no incident");
    equal(L.findIncident(one, "run:replica_drift:5:w~2"), -1, "an old counter address names no incident, even with one left");
    const a = { kind: "grad_spike", rank: 0, step: 250, parameters: [{ name: "w" }] };
    equal(L.incidentKeys([a, Object.assign({}, a)]), ["rank0:grad_spike:250:w", "rank0:grad_spike:250:w"], "equal in every identity field: one address");
    equal(L.findIncident([a, Object.assign({}, a)], "rank0:grad_spike:250:w"), 0);
    const hang = (id) => ({ kind: "collective_hang", step: 7, collective: "all_reduce", group: { id, desc: "default_pg", size: 8 } });
    const hangs = L.incidentKeys([hang("0"), hang("1")]);
    equal(hangs[0] === hangs[1], false, "collectives told apart by their process group");
    equal(L.incidentKeys([hang("1")])[0], hangs[1]);
  },

  "a view that could not draw its reads says so, and a failure is told apart by where it was, its name and its message"() {
    const error = new TypeError("x is undefined");
    equal(L.drawTroubleText({ error, wait: 5000, lastGoodClock: "8:00:00 PM", kept: true }),
      "This view could not be drawn from the latest reads (x is undefined); reading and drawing it again in 5 s. What is shown is from before: the last good read was at 8:00:00 PM.");
    equal(L.drawTroubleText({ error, wait: 10000, lastGoodClock: "", kept: false }),
      "This view could not be drawn from the latest reads (x is undefined); reading and drawing it again in 10 s. Nothing of it is shown until then: no read has been drawn yet.");
    equal(L.failureReport("listener", error).key, L.failureReport("listener", new TypeError("x is undefined")).key, "the same failure again");
    equal(L.failureReport("listener", error).key === L.failureReport("listener", new TypeError("y is undefined")).key, false);
    equal(L.failureReport("listener", error).key === L.failureReport("release", error).key, false);
    const words = L.freshnessWords({ state: "finished", live: false, readMs: 0, now: 30000, failing: true, drawFailed: true, lastGood: 0, lastGoodClock: "8:00:00 PM" });
    equal([words.dot, words.text.startsWith("The latest reads could not be drawn; the last good read was at 8:00:00 PM")], [false, true], words.text);
  },

  "a report's sentence longer than 1,000 characters is cut"() {
    const long = "x".repeat(5000);
    const shown = L.incidentSentence({ kind: "grad_spike", step: 1, sentence: long });
    equal(Array.from(shown).length, 1000);
    equal(shown.endsWith("…"), true);
    equal(L.incidentSentence({ kind: "grad_spike", step: 1, sentence: "y".repeat(1000) }).length, 1000);
  },

  "the verdict never claims more than the judge and the server say"() {
    const parts = { fired: [], clear: ["a", "b", "c", "d", "e", "f", "g", "h"], notChecked: [] };
    const healthy = { run_state: { state: "healthy", reasons: [] }, ranks: [] };
    const rank = (n, last, judged) => ({ rank: n, state: "finished", last_step: last, report: judged === null ? null : { last_step: judged } });
    const base = { incidents: [], parts, first: 0, last: 349 };
    // The judge behind: the range is the judged one.
    let v = L.verdictLines(Object.assign({ ranks: [rank(0, 349, 200)], status: healthy }, base));
    equal(v.lead, "Nothing fired in 8 kinds checked over steps 0 to 200; steps 201 to 349 not judged yet.");
    equal([v.standing.look, v.standing.partial, v.standing.mark], [false, true, "not_checked"]);
    v = L.verdictLines(Object.assign({ ranks: [rank(0, 349, 200)], status: { run_state: { state: "unknown", reasons: [{ state: "unknown", detail: "no step has been judged yet" }] } } }, base));
    equal(v.lead, "Nothing fired in 8 kinds checked over steps 0 to 200; steps 201 to 349 not judged yet.", "the judged range leads");
    equal(v.second, "The server does not call this run healthy (unknown): no step has been judged yet.");
    // A rank with no report.
    const unknown = { run_state: { state: "unknown", reasons: [{ state: "unknown", code: "ranks_unknown", detail: "1 rank without a current report" }] }, ranks: [] };
    v = L.verdictLines(Object.assign({ ranks: [rank(0, 349, 349), rank(1, 349, null)], status: unknown }, base));
    equal(v.lead, "1 of 2 ranks has no current report from the judge (rank 1), so nothing here says whether the run is healthy.");
    equal([v.standing.judged, v.standing.partial, v.standing.mark], [-1, true, "not_checked"]);
    // Every run state the server gives (watchdog.rs RUN_STATES: healthy, degraded, unknown, unhealthy), all ranks judged.
    const whole = [rank(0, 349, 349)];
    const state = (name, detail) => ({ run_state: { state: name, reasons: detail ? [{ state: name, code: "x", detail }] : [] }, ranks: [] });
    v = L.verdictLines(Object.assign({ ranks: whole, status: state("healthy") }, base));
    equal([v.lead, v.second, v.standing.mark], ["Nothing fired in 8 kinds checked over steps 0 to 349.", null, "clear"]);
    v = L.verdictLines(Object.assign({ ranks: whole, status: state("degraded", "rank_silent and job_stalled not checked on 1 rank") }, base));
    equal(v.lead, "The server does not call this run healthy (degraded): rank_silent and job_stalled not checked on 1 rank.");
    equal([v.second, v.standing.mark], ["Nothing fired in 8 kinds checked over steps 0 to 349.", "not_checked"]);
    v = L.verdictLines(Object.assign({ ranks: whole, status: state("unknown", "the server's status says \"stalled\"") }, base));
    equal(v.lead.startsWith("The server does not call this run healthy (unknown)"), true, v.lead);
    v = L.verdictLines(Object.assign({ ranks: whole, status: state("unhealthy", "2 incidents listed") }, base));
    equal([v.standing.look, v.standing.mark], [true, "unknown"]);
    if (/^Nothing fired/.test(v.lead) && v.second === null) throw new Error("unhealthy read as clear");
    v = L.verdictLines(Object.assign({ ranks: whole, status: null }, base));
    equal(v.standing.mark, "not_checked", "no status: not called healthy");
    // Incidents lead as before.
    v = L.verdictLines(Object.assign({ ranks: whole, status: state("unhealthy") }, base, { incidents: [{ kind: "activation_spike", class: "anomaly", step: 5 }] }));
    equal(v.lead, "Unhealthy: 1 anomaly, the first at step 5.");
    // No judge at all.
    v = L.verdictLines(Object.assign({ ranks: [rank(0, 349, null)], status: null }, base));
    equal(v.lead, "No judge has reported on this run, so nothing here says whether it is healthy.");
  },

  "the runs list counts runs not judged whole and not read apart from those that need a look"() {
    equal(L.runsSentence([{ partial: true }, { partial: true }, {}]), "No run is known to need a look, but of 3 runs 2 are not judged whole.");
    equal(L.runsSentence([{ look: true }, { partial: true }, { unread: true }]), "1 of 3 runs needs a look; 1 is not judged whole and 1 is not read yet.");
    equal(L.runsSentence([{ live: true }, {}]), "No run needs a look. 2 runs, 1 live.");
  },

  "the read line never says live while reads fail"() {
    const now = 1_000_000;
    let words = L.freshnessWords({ state: "active", live: true, readMs: now - 3000, now });
    equal(words, { dot: true, text: "Live, read 3 s ago, read again every 5 s while this tab shows" });
    words = L.freshnessWords({ state: "active", live: true, readMs: now - 54000, now, failing: true, lastGood: now - 54000, lastGoodClock: "18:25:20" });
    equal(words.dot, false);
    equal(words.text, "The server is not answering; the last good read was at 18:25:20 (54 s ago); the run was live then");
    equal(L.freshnessWords({ live: false, now, failing: true, lastGood: null }).text, "The server is not answering; no read has succeeded yet");
    equal(L.rankNotes({ liveness: "not_checked", ended: { state: "without_notice" } }), ["liveness not checked", "without notice"]);
  },

  "a row whose latest read failed shows what was last known and never the check"() {
    const now = 10_000_000;
    const healthy = { run_state: { state: "healthy", reasons: [] }, ranks: [{ rank: 0, attempt: 1 }] };
    const kept = { summary: { ranks: [{ rank: 0, last_step: 9, report: { attempt: 1, last_step: 9 } }] }, status: healthy, incidents: [], first: 0, at: now - 30000, failed: null };
    const run = { run_id: "r", last_step: 9, incidents: {} };
    let view = L.rowView({ run, kept, now });
    equal([view.category, view.mark, view.words], ["fine", "clear", "Judged, nothing fired"]);
    view = L.rowView({ run, kept: Object.assign({}, kept, { failed: { error: { path: "./v1/runs/r/status", status: 503 }, at: now } }), now });
    equal([view.category, view.mark], ["failed", "unknown"]);
    equal(view.words, "Last known, read 30 s ago: Judged, nothing fired; the latest read failed");
    equal(view.note, "The latest read failed (./v1/runs/r/status answered 503); shown as last known, read 30 s ago.");
    // One that needed a look keeps its class: what was known is not made healthier.
    const bad = Object.assign({}, kept, { incidents: [{ kind: "activation_spike", class: "anomaly", step: 3 }], failed: { error: {}, at: now } });
    equal([L.rowView({ run, kept: bad, now }).category, L.rowView({ run, kept: bad, now }).mark], ["look", "anomaly"]);
    // Not read yet: no judgement shown.
    view = L.rowView({ run, kept: undefined, now });
    equal([view.category, view.mark, view.counts], ["unread", "unknown", "reading"]);
    // The headline and the read line count the same rows.
    const rows = [view, view, view].map((v) => ({ category: v.category }));
    equal(L.runsReadNote(L.runsCounts(rows)), "3 runs not read yet");
    equal(L.runsSentence(rows), "No run is known to need a look, but of 3 runs 3 are not read yet.");
  },

  "one definition of a current report everywhere"() {
    const ranks = [{ rank: 0, last_step: 349, report: { last_step: null } }];
    equal(L.hasCurrentReport(ranks[0]), false);
    equal(L.hasCurrentReport({ report: { last_step: 0 } }), true);
    equal(L.unreportedRanks(ranks), [0]);
    equal(L.judgedThrough(ranks, 349, 0), null);
    const healthy = { run_state: { state: "healthy", reasons: [] }, ranks: [] };
    const standing = L.runStanding({ incidents: [], ranks, status: healthy, first: 0, last: 349 });
    equal([standing.mark, standing.reported, standing.partial], ["not_checked", 0, true]);
    equal(L.ribbonCaptionText({ ranks, judged: null, last: 349, incidents: [] }), "No step judged yet (the dashed outline).");
    equal(L.judgedFact({ ranks, judged: null, last: 349 }), "not judged: no judge has reported");
    const two = [{ rank: 0, last_step: 9, report: { last_step: 9 } }, { rank: 1, last_step: 9, report: { last_step: null } }];
    equal(L.runStanding({ incidents: [], ranks: two, status: healthy, first: 0, last: 9 }).why, "1 rank has no current report");
    equal(L.ribbonCaptionText({ ranks: two, judged: -1, last: 9, incidents: [] }), "No step is judged for every rank: rank 1 has no current report (the dashed outline).");
    equal(L.judgedFact({ ranks: two, judged: -1, last: 9 }), "no step for every rank: rank 1 has no current report");
    // A rank that has stored no step and has no report is a rank with no current report.
    equal(L.unreportedRanks([{ rank: 0, last_step: 9, report: { last_step: 9 } }, { rank: 1, last_step: null, report: null }]), [1]);
    // The behind branch of the caption.
    equal(L.ribbonCaptionText({ ranks: [{ rank: 0, last_step: 9, report: { last_step: 5 } }], judged: 5, last: 9, incidents: [] }),
      "Judged through step 5; the dashed outline is not judged yet.");
    equal(L.ribbonJudged({ judged: null, first: 3 }), 2);
    equal(L.ribbonJudged({ judged: 7, first: 3 }), 7);
    equal(L.judgedFact({ ranks: [{ rank: 0, last_step: 9, report: { last_step: 9 } }], judged: 9, last: 9 }), "step 9, up to date");
    equal(L.ribbonCaptionText({ ranks: [{ rank: 0, last_step: 9, report: { last_step: 9 } }], judged: 9, last: 9, incidents: [{}] }),
      "Every stored step judged. Point at or tab to a span to read it.");
    equal(L.firstStepRank([{ rank: 3 }, { rank: 1 }, { rank: 2 }]), 1);
    equal(L.firstStepRank([]), null);
  },

  "every verdict form says when the judge is behind"() {
    const parts = { fired: [], clear: ["a"], notChecked: [] };
    const healthy = { run_state: { state: "healthy", reasons: [] }, ranks: [] };
    const ranks = [{ rank: 0, last_step: 299, report: { last_step: 150 } }];
    const v = L.verdictLines({ incidents: [{ kind: "activation_spike", class: "anomaly", step: 120 }], parts, first: 0, last: 299, ranks, status: healthy });
    equal(v.lead, "Unhealthy: 1 anomaly, the first at step 120; steps 151 to 299 not judged yet.");
    const stalled = { summary: "stalled", incidents: [{ kind: "job_stalled", step: 299 }], run_state: { state: "unknown", reasons: [] },
      ranks: [{ rank: 0, state: "lost", last_step: 299 }] };
    const w = L.verdictLines({ incidents: [], parts, first: 0, last: 299, ranks, status: stalled });
    equal(w.second, "Nothing fired in 1 kind checked over steps 0 to 150; steps 151 to 299 not judged yet.");
  },

  "the server's lines add to the lead and never contradict the reports read or repeat"() {
    const parts = { fired: [], clear: ["a"], notChecked: [] };
    const ranks = [{ rank: 0, last_step: 349, report: { last_step: 200 } }];
    const status = { run_state: { state: "unknown", reasons: [
      { state: "unknown", code: "no_steps", detail: "no step has been judged yet" },
      { state: "unknown", code: "ranks_unknown", ranks: [0], detail: "1 rank without a current report from this server" },
      { state: "degraded", code: "liveness_not_checked", detail: "rank_silent and job_stalled not checked on 1 rank" }] } };
    const v = L.verdictLines({ incidents: [], parts, first: 0, last: 349, ranks, status });
    equal(v.lead, "Nothing fired in 1 kind checked over steps 0 to 200; steps 201 to 349 not judged yet.");
    // A report behind the store: the server's "no current report" is true, said by the lead, and not called older.
    equal(v.second, null);
    let lines = L.serverLines({ status, ranks, shown: [v.lead, v.second], stopped: false });
    equal(lines, ["rank_silent and job_stalled not checked on 1 rank."]);
    // A current report up to date with the store: the server's lines are older than it, said once in those words.
    const fresh = [{ rank: 0, last_step: 349, report: { last_step: 349 } }];
    const w = L.verdictLines({ incidents: [], parts, first: 0, last: 349, ranks: fresh, status });
    equal(w.lead, L.NOT_YET_TAKEN);
    lines = L.serverLines({ status, ranks: fresh, shown: [w.lead, w.second], stopped: false });
    equal(lines, ["rank_silent and job_stalled not checked on 1 rank."]);
    const shown = [w.lead, w.second, ...lines];
    equal(new Set(shown).size, shown.length, "no sentence twice");
    equal(L.serverLines({ status, ranks: fresh, shown: [], stopped: false }).filter((line) => line === L.NOT_YET_TAKEN).length, 1);
    // A degraded reason quoted in the lead is not repeated under it.
    const degraded = { run_state: { state: "degraded", reasons: [{ state: "degraded", code: "not_checked", detail: "1 check could not be made" }] } };
    const whole = [{ rank: 0, last_step: 9, report: { last_step: 9 } }];
    const d = L.verdictLines({ incidents: [], parts, first: 0, last: 9, ranks: whole, status: degraded });
    equal(d.lead, "The server does not call this run healthy (degraded): 1 check could not be made.");
    equal(L.serverLines({ status: degraded, ranks: whole, shown: [d.lead, d.second], stopped: false }), []);
    // A rank with no report: the server's ranks_unknown adds nothing to the lead and is not shown.
    const one = [{ rank: 0, last_step: 9, report: { last_step: 9 } }, { rank: 1, last_step: 9, report: null }];
    const unknown = { run_state: { state: "unknown", reasons: [{ state: "unknown", code: "ranks_unknown", ranks: [1], detail: "1 rank without a current report" }] } };
    equal(L.serverLines({ status: unknown, ranks: one, shown: [], stopped: false }), []);
  },

  "a report of an earlier attempt judges nothing now, as the server decides it"() {
    const parts = { fired: [], clear: ["a"], notChecked: [] };
    const status = { run_state: { state: "unknown", reasons: [
      { state: "unknown", code: "no_steps", detail: "no step has been judged yet" },
      { state: "unknown", code: "ranks_unknown", ranks: [0], detail: "1 rank without a current report from this server" }] },
      ranks: [{ rank: 0, attempt: 2, state: "active", last_step: 700 }] };
    const ranks = L.joinRanks([{ rank: 0, attempt: 2, last_step: 700, report: { attempt: 1, last_step: 700 } }], status);
    equal(L.hasCurrentReport(ranks[0]), false);
    const v = L.verdictLines({ incidents: [], parts, first: 0, last: 700, ranks, status });
    equal(v.lead, "No rank has a current report from the judge (rank 0 has a report of an earlier attempt), so nothing here says whether the run is healthy.");
    equal(L.serverLines({ status, ranks, shown: [v.lead, v.second], stopped: false }).includes(L.NOT_YET_TAKEN), false, "the server's line is true");
    equal(L.ribbonCaptionText({ ranks, judged: L.judgedThrough(ranks, 700, 0), last: 700, incidents: [] }), "No step judged for the ranks' latest attempts (the dashed outline).");
    equal(L.judgedFact({ ranks, judged: L.judgedThrough(ranks, 700, 0), last: 700 }), "not judged: no rank has a current report");
    // The status's word wins over the summary's, and attempt_without_steps and capture_stopped are no current report.
    const same = [{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }];
    equal(L.hasCurrentReport(L.joinRanks(same, { ranks: [{ rank: 0, attempt: 1 }] })[0]), true);
    equal(L.hasCurrentReport(L.joinRanks(same, { ranks: [{ rank: 0, attempt: 3 }] })[0]), false);
    equal(L.hasCurrentReport(L.joinRanks(same, { ranks: [{ rank: 0, attempt: 1, attempt_without_steps: true }] })[0]), false);
    equal(L.hasCurrentReport(L.joinRanks(same, { ranks: [{ rank: 0, attempt: 1, capture_stopped: { step: 4 } }] })[0]), false);
    // No status, or no entry for the rank: not current, as the server calls it.
    equal(L.hasCurrentReport(L.joinRanks(same, null)[0]), false);
    equal(L.hasCurrentReport(L.joinRanks(same, { ranks: [{ rank: 5, attempt: 1 }] })[0]), false);
    equal(L.incidentsNote({ ranks, count: 0 }), "None reported for the ranks' latest attempts.");
  },

  "the caption, the judged fact and the incidents note say when the summary left ranks out"() {
    const ranks = [{ rank: 0, last_step: 9, report: { last_step: 9 } }];
    equal(L.ribbonCaptionText({ ranks, judged: 9, last: 9, incidents: [], omitted: 3 }), "Judged through step 9 on the ranks read; 3 ranks of the run not read.");
    equal(L.judgedFact({ ranks, judged: 9, last: 9, omitted: 3 }), "step 9 on the ranks read; 3 ranks of the run not read");
    equal(L.incidentsNote({ ranks, count: 0, omitted: 3 }), "None in the steps judged on the ranks read; 3 ranks of the run not read.");
    const known = L.lastKnown({ lastGood: 1000 }, 41000);
    equal(known.fact("step 9, up to date"), "step 9, up to date (last known, read 40 s ago)");
    equal(L.lastKnown(null, 0).fact("x"), "x");
    equal(L.judgeHint([{ rank: 0, last_step: 9, report: null }]).command, true);
    equal(L.judgeHint([{ rank: 0, attempt: 2, last_step: 9, report: { attempt: 1, last_step: 9 } }]),
      { command: false, text: "The judge has not yet reported on the ranks' latest attempts." });
    equal(L.judgeHint(ranks), null);
  },

  "a row whose kept read holds no incident where the listing counts some is not read yet, never the check"() {
    const now = 1_000_000;
    const healthy = { run_state: { state: "healthy", reasons: [] }, ranks: [{ rank: 0, attempt: 1 }] };
    const kept = { summary: { ranks: [{ rank: 0, last_step: 100, report: { attempt: 1, last_step: 100 } }] }, status: healthy, incidents: [], first: 0, last: 100,
      at: now - 30000, written: 1 };
    // The judge reported two incidents since the row was read; the status and the last step did not move.
    const view = L.rowView({ run: { run_id: "r", last_step: 100, status_written_ms: 1, incidents: { invariant: 2 } }, kept, now });
    equal([view.category, view.mark, view.words, view.counts], ["look", "unknown", "Not read yet", "reading"]);
  },

  "a run whose summary leaves ranks out is not judged whole"() {
    const parts = { fired: [], clear: ["a"], notChecked: [] };
    const healthy = { run_state: { state: "healthy", reasons: [] }, ranks: [] };
    const ranks = [{ rank: 0, last_step: 9, report: { last_step: 9 } }];
    const v = L.verdictLines({ incidents: [], parts, first: 0, last: 9, ranks, status: healthy, omitted: 1200 });
    equal(v.lead, "The page read 1 rank of the run and not the other 1,200, so nothing here says whether the run is healthy.");
    equal([v.standing.mark, v.standing.why], ["not_checked", "1,200 ranks were not read (the summary lists the first 1)"]);
  },

  "a row kept from before that does not reach the listing is not read yet, and a stale view has no dot or check"() {
    const now = 1_000_000;
    const healthy = { run_state: { state: "healthy", reasons: [] }, ranks: [{ rank: 0, attempt: 1 }] };
    const kept = { summary: { ranks: [{ rank: 0, last_step: 100, report: { attempt: 1, last_step: 100 } }] }, status: healthy, incidents: [], first: 0, last: 100, at: now - 1000 };
    equal(L.rowView({ run: { run_id: "r", last_step: 100 }, kept, now }).mark, "clear");
    const later = L.rowView({ run: { run_id: "r", last_step: 160 }, kept, now });
    equal([later.category, later.mark], ["unread", "unknown"]);
    const stale = L.rowView({ run: { run_id: "r", last_step: 100 }, kept, now, stale: { lastGood: now - 40000 }, live: true });
    equal([stale.mark, stale.live, stale.words], ["unknown", false, "Last known, read 40 s ago: Judged, nothing fired"]);
    const known = L.lastKnown({ lastGood: now - 5000 }, now);
    equal([known.lead("Nothing fired."), known.mark("clear"), known.mark("live"), known.mark("anomaly"), known.live(true)],
      ["Last known, read 5 s ago: Nothing fired.", "unknown", "unknown", "anomaly", false]);
    equal(L.troubleText({ path: "./v1/runs", status: 503, wait: 10000, lastGoodClock: "8:00:00 PM" }),
      "The server did not answer (./v1/runs answered 503); trying again in 10 s. What is shown is from before: the last good read was at 8:00:00 PM.");
  },

  "runs that need a look come first, then live ones, then the newest"() {
    const rows = [
      { id: "old", written: 1 }, { id: "live", live: true, written: 2 }, { id: "bad", look: true, written: 0 },
      { id: "new", written: 9 }, { id: "bad-live", look: true, live: true, written: 0 },
    ];
    equal(L.sortRuns(rows).map((row) => row.id), ["bad-live", "bad", "live", "new", "old"]);
    equal(L.runsSentence(rows), "2 of 5 runs need a look.");
    equal(L.runsSentence([{ look: true }]), "1 of 1 run needs a look.");
    equal(L.runsSentence([{ live: true }, {}, {}]), "No run needs a look. 3 runs, 1 live.");
  },

  "the ranks' sentence counts the live and finished and names the ranks in trouble"() {
    const rank = (n, state, last) => ({ rank: n, state, last_step: last });
    equal(L.ranksSentence([rank(0, "active", 5), rank(1, "active", 5)]), "All 2 ranks are live.");
    equal(L.ranksSentence([rank(0, "finished", 5)]), "Its one rank finished.");
    equal(L.ranksSentence([...Array(7)].map((_, n) => rank(n, "active", 500)).concat([rank(7, "lost", 412)])),
      "7 of 8 ranks are live; rank 7 was lost at step 412.");
    equal(L.ranksSentence([rank(0, "active", 9), rank(1, "finished", 9), rank(2, "silent", 3)]),
      "1 of 3 ranks is live, 1 finished; rank 2 is silent at step 3.");
    equal(L.ranksSentence([rank(0, "capture_stopped", 9)]), "Rank 0's capture stopped at step 9.");
    equal(L.ranksSentence([]), "No rank of this run has been seen yet.");
  },

  "what was checked is split in three from every rank's report"() {
    const reports = [
      { rank: 0, kind_checks: { activation_spike: { value: "checked" }, update_spike: { value: "not_configured", needs: "update_rms (updates=True)" },
        stalled_weights: { value: "checked" } }, not_checked: [{ kinds: ["collective_hang"], reason: "dumps stay on the nodes" }] },
      { rank: 1, kind_checks: { activation_spike: { value: "checked" }, update_spike: { value: "not_configured", needs: "update_rms (updates=True)" },
        stalled_weights: { value: "unavailable", reason: "no weight check yet" } } },
    ];
    const parts = L.checkedParts(reports, [{ kind: "activation_spike", class: "anomaly", step: 3 }, { kind: "replica_drift", step: 4 }]);
    equal(parts.fired, [{ kind: "activation_spike", cls: "anomaly" }, { kind: "replica_drift", cls: "invariant" }]);
    equal(parts.clear, []);
    equal(parts.notChecked, [
      { kind: "collective_hang", reason: "dumps stay on the nodes", value: "not_checked", ranks: [0] },
      { kind: "stalled_weights", reason: "no weight check yet", value: "unavailable", ranks: [1] },
      { kind: "update_spike", reason: "needs update_rms (updates=True)", value: "not_configured", ranks: null },
    ]);
    const healthy = L.checkedParts([{ kind_checks: { a: { value: "checked" }, b: { value: "insufficient" } } }], []);
    equal(healthy.clear, ["a"]);
    equal(healthy.notChecked[0].reason, "not enough records yet");
  },

  "the verdict never says healthy alone"() {
    const parts = { fired: [], clear: ["a", "b", "c"], notChecked: [{ kind: "d" }] };
    equal(L.verdictSentence({ incidents: [], parts, first: 0, last: 649 }), "Nothing fired in 3 kinds checked over steps 0 to 649; 1 kind was not checked.");
    equal(L.verdictSentence({ incidents: [], parts: { fired: [], clear: ["a"], notChecked: [] }, first: 0, last: 0 }), "Nothing fired in 1 kind checked over step 0.");
    const incidents = [{ kind: "stalled_weights", step: 900 }, { kind: "activation_spike", class: "anomaly", step: 450 }, { kind: "starved_experts", step: 500 }];
    equal(L.verdictSentence({ incidents, parts }), "Unhealthy: 1 invariant broken and 2 anomalies, the first at step 450.");
    equal(L.verdictSentence({ incidents: [{ kind: "gpu_throttled", step: 3 }], parts }), "Observations only: 1 observation, the first at step 3.");
  },

  "a gradient spike alone is an observation, and beside an invariant the run is unhealthy"() {
    const parts = { fired: [], clear: ["a"], notChecked: [] };
    equal(L.classOf({ kind: "grad_spike" }), "observation");
    equal(L.verdictSentence({ incidents: [{ kind: "grad_spike", step: 10 }], parts }), "Observations only: 1 observation, the first at step 10.");
    equal(L.verdictSentence({ incidents: [{ kind: "grad_spike", step: 10 }, { kind: "non_finite", step: 40 }], parts }),
      "Unhealthy: 1 invariant broken and 1 observation, the first at step 10.");
    equal(L.verdictSentence({ incidents: [{ kind: "activation_spike", step: 10 }], parts }), "Unhealthy: 1 anomaly, the first at step 10.");
    const status = { run_state: { state: "healthy", reasons: [{ state: "healthy", code: "observations", kinds: ["grad_spike"],
      detail: "1 observation listed, not counted as failures: grad_spike" }] } };
    const ranks = [{ rank: 0, attempt: 1, state: "finished", last_step: 20, report: { attempt: 1, last_step: 20 } }];
    const standing = L.runStanding({ incidents: [{ kind: "grad_spike", step: 10, rank: 0 }], ranks, status, first: 0, last: 20 });
    equal([standing.mark, standing.runState], ["observation", "healthy"]);
    equal(L.runStanding({ incidents: [{ kind: "activation_spike", step: 10, rank: 0 }], ranks, status, first: 0, last: 20 }).mark, "anomaly");
  },

  "a memory rise or a starved input alone is an observation, and beside an invariant the run is unhealthy"() {
    const parts = { fired: [], clear: ["a"], notChecked: [] };
    const ranks = [{ rank: 0, attempt: 1, state: "finished", last_step: 30, report: { attempt: 1, last_step: 30 } }];
    for (const kind of ["memory_growth", "input_starvation"]) {
      equal(L.classOf({ kind }), "observation", kind);
      equal(L.verdictSentence({ incidents: [{ kind, step: 19 }], parts }), "Observations only: 1 observation, the first at step 19.");
      equal(L.verdictSentence({ incidents: [{ kind, step: 19 }, { kind: "non_finite", step: 25 }], parts }),
        "Unhealthy: 1 invariant broken and 1 observation, the first at step 19.");
      const status = { run_state: { state: "healthy", reasons: [{ state: "healthy", code: "observations", kinds: [kind],
        detail: "1 observation listed, not counted as failures: " + kind }] } };
      const standing = L.runStanding({ incidents: [{ kind, step: 19, rank: 0 }], ranks, status, first: 0, last: 30 });
      equal([standing.mark, standing.runState], ["observation", "healthy"], kind);
      const unhealthy = { run_state: { state: "unhealthy", reasons: [{ state: "unhealthy", code: "incidents", kinds: ["non_finite"] }] } };
      equal(L.runStanding({ incidents: [{ kind, step: 19, rank: 0 }, { kind: "non_finite", step: 25, rank: 0 }], ranks,
        status: unhealthy, first: 0, last: 30 }).mark, "invariant", kind);
    }
  },

  "the judged step is held back only by a rank whose report is behind its own steps"() {
    const rank = (last, judged) => ({ last_step: last, report: judged === null ? null : { last_step: judged } });
    equal(L.judgedThrough([rank(649, 649), rank(649, 400)], 649), 400);
    equal(L.judgedThrough([rank(649, 649), rank(649, null)], 649, 0), -1, "a rank with no report: no step of the run is judged");
    equal(L.judgedThrough([rank(29, 29), rank(17, 17), rank(29, 29)], 29), 29, "a rank that stopped early is judged through its end");
    equal(L.judgedThrough([rank(29, 29), rank(17, 12)], 29), 12);
    equal(L.judgedThrough([rank(5, null)], 5), null);
    equal(L.judgedThrough(undefined, 5), null);
  },

  "a notch is where a later attempt begins, its ranks together, and says the steps it replaced"() {
    const ranks = [
      { rank: 1, segments: [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 400, replaced: { first: 400, last: 499 } }] },
      { rank: 0, segments: [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 400, replaced: { first: 400, last: 499 } }] },
      { rank: 2, segments: [{ attempt: 1, first: 0, replaced: null }, { attempt: 3, first: 450, replaced: null }] },
      { rank: 3, segments: [{ attempt: 1, first: 0, replaced: null }] },
      { rank: 4, segments: [{ attempt: 5, first: 0, replaced: { first: 0, last: 0 } }] },
    ];
    const notches = L.resumeNotches(ranks);
    equal(notches.map((notch) => [notch.step, notch.ranks]), [[0, [4]], [400, [0, 1]], [450, [2]]]);
    equal(L.notchWords(notches[1]), "Step 400: a later attempt begins here on ranks 0, 1 (a resume); steps 400 to 499 stored by an earlier attempt were replaced by this one, so the ribbon shows the later attempt's.");
    equal(L.notchWords(notches[2]), "Step 450: a later attempt begins here on rank 2 (a resume).");
    equal(L.notchWords(notches[0]), "Step 0: a later attempt begins here on rank 4 (a resume); step 0 stored by an earlier attempt was replaced by this one, so the ribbon shows the later attempt's.");
    const layout = L.ribbonLayout({ first: 0, last: 899, judged: 899, incidents: [], x0: 64, x1: 964 });
    equal(L.notchMarks(notches, layout, 100, 899).map((mark) => mark.step), [400, 450], "a notch outside the ribbon is left out");
    near(L.notchMarks(notches, layout, 0, 899)[1].x, 464, "the notch's x");
    equal(L.notchLabel(0), "");
    equal(L.notchLabel(2), "; 2 resumes are marked with a notch");
  },

  "the caption says the resumes and how far the ranks' attempts were read: no notch is not no resume"() {
    const one = [{ step: 400, ranks: [0], replaced: null }];
    equal(L.resumeCaption(one, { total: 2, read: 2, failed: [], pending: 0 }), "A later attempt begins at step 400 (the notch).");
    equal(L.resumeCaption([], { total: 8, read: 3, failed: [], pending: 5 }), "Attempts read for 3 of 8 ranks so far; a resume on the others is not shown yet.");
    equal(L.resumeCaption([], { total: 8, read: 7, failed: [5], pending: 0 }), "The attempts of rank 5 could not be read, so a resume there is not shown.");
    equal(L.resumeCaption([], { total: 8, read: 8, failed: [], pending: 0 }), "");
    equal(L.resumeCaption([], { total: 8, read: 8, failed: [], pending: 0, omitted: 3 }), "The run's summary leaves out 3 ranks, whose attempts were not read.");
    equal(L.resumeCaption([{ step: 4 }, { step: 9 }], null), "Later attempts begin at steps 4 and 9 (the notches).");
    const ranks = [{ rank: 0, attempt: 2, last_step: 9, report: { attempt: 2, last_step: 9 } }];
    equal(L.ribbonCaptionText({ ranks, judged: 9, last: 9, incidents: [], resumes: { notches: one, reading: { total: 1, read: 1, failed: [], pending: 0 } } }),
      "Every stored step judged. A later attempt begins at step 400 (the notch). Point at or tab to a notch to read it.");
    equal(L.ribbonCaptionText({ ranks, judged: 9, last: 9, incidents: [{ kind: "grad_spike", step: 3 }], resumes: { notches: one, reading: null } }),
      "Every stored step judged. A later attempt begins at step 400 (the notch). Point at or tab to a span or a notch to read it.");
  },

  "until every rank's report is read, and when one could not be, the run is not judged whole and the bar says so"() {
    const ranks = [0, 1, 2].map((rank) => ({ rank, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }));
    const healthy = { run_state: { state: "healthy", reasons: [] } };
    const parts = { fired: [], clear: ["grad_spike"], notChecked: [] };
    const reading = (read, failed, pending) => ({ total: 3, read, failed, pending, omitted: 0 });
    const options = (given) => ({ incidents: [], parts, first: 0, last: 9, ranks, status: healthy, reading: given });
    equal(L.verdictLines(options(reading(3, [], 0))).lead, "Nothing fired in 1 kind checked over steps 0 to 9.");
    equal(L.runStanding(options(reading(3, [], 0))).mark, "clear");
    const pending = L.verdictLines(options(reading(1, [], 2)));
    equal(pending.lead, "No incident in steps 0 to 9, but what was checked is not known whole: 1 of 3 ranks' reports read so far.");
    equal([pending.standing.mark, pending.standing.words], ["not_checked", "Not judged whole: 1 of 3 ranks' reports read so far"]);
    const failed = L.verdictLines(options(reading(2, [1], 0)));
    equal(failed.lead, "No incident in steps 0 to 9, but what was checked is not known whole: the report of rank 1 could not be read.");
    equal(failed.standing.mark, "not_checked");
    equal(L.reportsReadNote(reading(1, [], 2)), "Read from 1 of 3 ranks' reports so far; the others are being read.");
    equal(L.reportsReadNote(reading(1, [1, 2], 0)), "Read from 1 of 3 ranks' reports. The reports of ranks 1, 2 could not be read, so what they checked is not known.");
    equal(L.reportsReadNote(reading(3, [], 0)), "");
    equal(L.reportsReadNote({ total: 3, read: 3, failed: [], pending: 0, omitted: 4 }), "The run's summary leaves out 4 ranks, whose reports were not read.");
    // An incident leads as before; the reading does not hide it.
    const spike = { kind: "activation_spike", class: "anomaly", step: 4, rank: 0 };
    equal(L.verdictLines(Object.assign(options(reading(1, [], 2)), { incidents: [spike] })).lead, "Unhealthy: 1 anomaly, the first at step 4.");
  },

  "the Rerun command names the run, the rank and a file, and only flags the command has"() {
    const said = L.rerunCommand({ run: "ui-run", rank: 3, span: { first: 250, last: 252 }, ranks: null });
    equal(said.text, "python -m tensorquill <store>/runs/ui-run --rank 3 --rerun ./ui-run.rank3.rrd");
    equal(said.caption, "Write rank 3's steps to a Rerun recording");
    check(said.notes[1].includes("steps 250 to 252 on the recording's training_step timeline"), said.notes[1]);
    const flags = said.text.match(/--[a-z-]+/g);
    equal(flags, ["--rank", "--rerun"]);
    equal(L.rerunCommand({ run: "-x", rank: 0, span: { first: 1, last: 1 } }).text, "python -m tensorquill <store>/runs/-x --rank 0 --rerun ./-x.rank0.rrd",
      "a run ID that starts with a dash stays a path");
    for (const run of ["a b", "x;rm -rf ~", "$(id)", "..", ".", "", "a/b", "<img src=x>"]) {
      check(Boolean(L.rerunCommand({ run, rank: 0, span: { first: 1, last: 1 } }).none), "no command for " + JSON.stringify(run));
    }
    check(Boolean(L.rerunCommand({ run: "r", rank: null, span: { first: 1, last: 1 } }).none), "no command without a rank");
    const cross = L.rerunCommand({ run: "r", rank: 0, span: { first: 5, last: 5 }, ranks: [0, 1] });
    check(cross.notes[1].endsWith("The incident names ranks 0, 1; a recording holds one rank's steps, so this one is rank 0's."), cross.notes[1]);
  },
};
