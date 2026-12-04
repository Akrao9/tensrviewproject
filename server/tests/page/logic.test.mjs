// The page's pure functions (server/ui/js/logic.js): routes, words and numbers, incidents, the series table, the
// ribbon's layout, the order of runs and the sentences. Run by run.mjs; each test is a function that throws on a
// failure.

import * as L from "../../ui/js/logic.js";

function equal(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + e);
}

function near(actual, expected, what) {
  if (Math.abs(actual - expected) > 1e-9) throw new Error((what || "") + ": got " + actual + ", wanted " + expected);
}

export const tests = {
  "routes parse and are written back, a run ID kept whole"() {
    equal(L.parseRoute(""), { view: "runs" });
    equal(L.parseRoute("#/runs"), { view: "runs" });
    equal(L.parseRoute("#/runs/abc"), { view: "run", run: "abc" });
    equal(L.parseRoute("#/runs/abc/ranks"), { view: "ranks", run: "abc" });
    equal(L.parseRoute("#/runs/abc/incidents/3"), { view: "incident", run: "abc", n: 3 });
    equal(L.parseRoute("#/runs/abc/incidents/0").view, "missing");
    equal(L.parseRoute("#/runs/abc/incidents/x").view, "missing");
    equal(L.parseRoute("#/elsewhere").view, "missing");
    equal(L.parseRoute("#/runs/%E0%A4%A").view, "missing");
    for (const run of ["a.b-c_d", "with/slash", "<img src=x onerror=alert(1)>", "run 1"]) {
      for (const route of [{ view: "run", run }, { view: "ranks", run }, { view: "incident", run, n: 12 }]) {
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

  "a record that holds a measure twice names the whole model's"() {
    equal(L.recordLabel("grad_spike", "grad_norm"), "Gradient norm, whole model");
    equal(L.recordLabel("grad_spike", "baseline"), "Baseline, whole model");
    equal(L.recordLabel("grad_spike", "parameters"), "Parameters, each against its own baseline");
    equal(L.recordLabel("grad_spike", "spike_steps"), "Spike steps");
    equal(L.recordLabel("moe_imbalance", "diversity"), "Diversity");
  },

  "each of the 35 kinds has its class"() {
    equal(Object.keys(L.KIND_CLASS).length, 35);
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
    const merged = L.mergeIncidents([{ kind: "grad_spike", class: "anomaly", step: 5, rank: 0 }, null, "text"], status);
    equal(merged.length, 5, "the two that are not incidents are left out");
    const kinds = L.mergeIncidents([{ kind: "grad_spike", class: "anomaly", step: 5, rank: 0 }], status).map((i) => i.kind + "@" + i.step);
    equal(kinds, ["replica_drift@1", "replica_activation_mismatch@2", "replica_drift@5", "grad_spike@5", "rank_silent@90"]);
    equal(L.mergeIncidents([], null), []);
    equal(L.rankText({ group: [0, 1] }), "ranks 0, 1");
    equal(L.rankText({ rank: 4 }), "rank 4");
  },

  "each kind's series, or why there is none"() {
    const spike = { kind: "grad_spike", ratio: 13.8, baseline: 2.3, parameters: [{ name: "k.w", ratio: 7438, baseline: 0.0043 }] };
    equal(L.seriesFor(spike), { kind: "param_grad", name: "k.w", label: "Gradient norm of k.w", rule: { value: 0.0043, label: "baseline" } });
    equal(L.seriesFor({ kind: "grad_spike", ratio: 40, baseline: 1, parameters: [] }).kind, "grad_norm");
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
    for (const kind of ["routing_entropy_collapse", "attention_collapse", "memory_growth", "job_stalled", "repeated_steps",
      "gpu_throttled", "collective_hang", "replica_activation_mismatch", "unheard_of"]) {
      const spec = L.seriesFor({ kind, step: 1 });
      if (!spec.none || spec.kind) throw new Error(kind + " should have no series: " + JSON.stringify(spec));
    }
    for (const kind of Object.keys(L.KIND_CLASS)) {
      const spec = L.seriesFor({ kind, step: 1 });
      if (!spec.none && !spec.kind) throw new Error(kind + ": neither a series nor why not");
    }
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
      { rank: 0, kind_checks: { grad_spike: { value: "checked" }, update_spike: { value: "not_configured", needs: "update_rms (updates=True)" },
        stalled_weights: { value: "checked" } }, not_checked: [{ kinds: ["collective_hang"], reason: "dumps stay on the nodes" }] },
      { rank: 1, kind_checks: { grad_spike: { value: "checked" }, update_spike: { value: "not_configured", needs: "update_rms (updates=True)" },
        stalled_weights: { value: "unavailable", reason: "no weight check yet" } } },
    ];
    const parts = L.checkedParts(reports, [{ kind: "grad_spike", class: "anomaly", step: 3 }, { kind: "replica_drift", step: 4 }]);
    equal(parts.fired, [{ kind: "grad_spike", cls: "anomaly" }, { kind: "replica_drift", cls: "invariant" }]);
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
    const incidents = [{ kind: "stalled_weights", step: 900 }, { kind: "grad_spike", class: "anomaly", step: 450 }, { kind: "starved_experts", step: 500 }];
    equal(L.verdictSentence({ incidents, parts }), "Unhealthy: 1 invariant broken and 2 anomalies, the first at step 450.");
    equal(L.verdictSentence({ incidents: [{ kind: "gpu_throttled", step: 3 }], parts }), "Observations only: 1 observation, the first at step 3.");
  },

  "the judged step is held back only by a rank whose report is behind its own steps"() {
    const rank = (last, judged) => ({ last_step: last, report: judged === null ? null : { last_step: judged } });
    equal(L.judgedThrough([rank(649, 649), rank(649, 400), rank(649, null)], 649), 400);
    equal(L.judgedThrough([rank(29, 29), rank(17, 17), rank(29, 29)], 29), 29, "a rank that stopped early is judged through its end");
    equal(L.judgedThrough([rank(29, 29), rank(17, 12)], 29), 12);
    equal(L.judgedThrough([rank(5, null)], 5), null);
    equal(L.judgedThrough(undefined, 5), null);
  },
};
