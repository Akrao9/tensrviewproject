// How an incident's kind's rule has been proven (the report's `proven`): logic.provenLabel decides the label's words,
// and the run view's incident rows and the incident view's line above the sentence draw them, and nothing for an
// incident without the key or with a value the page does not know. Run by run.mjs.

import { element, installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const run = await import("../../ui/js/views/run.js");
const incidentView = await import("../../ui/js/views/incident.js");

function equal(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + e);
}

const STATUS = { run_state: { state: "unhealthy", reasons: [] }, ranks: [{ rank: 0, attempt: 1, state: "finished", last_step: 9 }] };

// A finished run of one rank judged to step 9, holding these incidents.
function runData(incidents) {
  const ranks = L.joinRanks([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], STATUS);
  return {
    runId: "r", summary: { state: "finished", last_step: 9, ranks: [{ rank: 0, attempt: 1, last_step: 9 }], world_size: null },
    status: STATUS, ranks, reports: [{ rank: 0, kind_checks: { grad_spike: { value: "fired" } } }],
    incidents, first: 0, last: 9, judged: L.judgedThrough(ranks, 9, 0), hasJudge: true,
  };
}

function labels(target) {
  return Array.from(target.querySelectorAll(".proven-label")).map((label) => label.textContent);
}

export const tests = {
  "an incident's proven value is a label in words, and no label without the key or for a value not known"() {
    equal(L.provenLabel({ kind: "grad_spike", proven: "gpu" }), "caught on a GPU run");
    equal(L.provenLabel({ kind: "duplicate_batches", proven: "cpu" }), "caught on CPU only");
    equal(L.provenLabel({ kind: "non_finite", proven: "untested" }), "rule not yet tried on a planted failure");
    // An older report's incident, or one of the status's: nothing, also for a kind the SDK's table holds.
    equal(L.provenLabel({ kind: "grad_spike" }), null);
    equal(L.provenLabel({ kind: "grad_spike", proven: null }), null);
    for (const value of ["GPU", "tpu", "", 1, true, ["gpu"], { gpu: 1 }, "constructor", "toString", "__proto__"]) {
      equal(L.provenLabel({ kind: "grad_spike", proven: value }), null, JSON.stringify(value));
    }
    equal(L.provenLabel(null), null);
    equal(Object.keys(L.PROVEN_LABELS), ["gpu", "cpu", "untested"]);
  },

  "the run view's incident rows draw the label beside the incident, and none where the incident has no value"() {
    const target = element("div");
    const incidents = [
      { kind: "grad_spike", class: "observation", rank: 0, step: 3, proven: "gpu", sentence: "Gradient spike at step 3" },
      { kind: "non_finite", class: "invariant", rank: 0, step: 4, proven: "untested" },
      { kind: "stalled_weights", class: "invariant", rank: 0, step: 5 },
      { kind: "update_spike", class: "anomaly", rank: 0, step: 6, proven: "<b>gpu</b>" },
    ];
    run.draw(target, runData(incidents), { view: "run", run: "r" }, null);
    const rows = Array.from(target.querySelectorAll(".incident-row"));
    equal(rows.length, 4, "rows");
    equal(rows.map((row) => Array.from(row.querySelectorAll(".proven-label")).map((label) => label.textContent)),
      [["caught on a GPU run"], ["rule not yet tried on a planted failure"], [], []]);
    // The label is beside the sentence, in the row's sentence cell.
    equal(rows[0].querySelector(".sentence").textContent, "Gradient spike at step 3caught on a GPU run");
  },

  "the incident view's line above the sentence draws the label after the class and kind, and none without the key"() {
    const labelled = incidentView.kicker({ kind: "grad_spike", rank: 0, step: 3, proven: "cpu" }, "observation", L.lastKnown(null, 0));
    equal(labels(labelled), ["caught on CPU only"]);
    equal(labelled.textContent, L.CLASS_HEADINGS.observation + ", grad_spikecaught on CPU only");
    const older = incidentView.kicker({ kind: "grad_spike", rank: 0, step: 3 }, "observation", L.lastKnown(null, 0));
    equal(labels(older), []);
    equal(older.textContent, L.CLASS_HEADINGS.observation + ", grad_spike");
    equal(labels(incidentView.kicker({ kind: "grad_spike", proven: "somewhere" }, "observation", L.lastKnown(null, 0))), []);
  },

  "the incident's record leaves the key out of its fields only when the label shows it"() {
    const named = (incident) => Array.from(incidentView.fieldsPart(incident).querySelectorAll("dl.fields dt")).map((dt) => dt.textContent);
    const label = L.recordLabel("grad_spike", "proven");
    equal(named({ kind: "grad_spike", step: 3, proven: "gpu" }).includes(label), false, "shown as the label");
    equal(named({ kind: "grad_spike", step: 3, proven: "tpu" }).includes(label), true, "a value with no label stays a field");
  },
};
