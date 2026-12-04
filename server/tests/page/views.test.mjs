// The views only render what logic.js decides: every view module loads with the names it imports, and no view holds
// a mark, a caption or a fact of its own (the words and shape names below come only from logic.js).

import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { element, installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const run = await import("../../ui/js/views/run.js");
const runs = await import("../../ui/js/views/runs.js");
const ranks = await import("../../ui/js/views/ranks.js");
const common = await import("../../ui/js/views/common.js");
const { makeShell } = await import("../../ui/js/shell.js");

function check(ok, what) {
  if (!ok) throw new Error(what);
}

// A run's data as loadRun gives it, from its summary ranks and status.
function runData(summaryRanks, status, last, state) {
  const ranksJoined = L.joinRanks(summaryRanks, status);
  const current = ranksJoined.filter(L.hasCurrentReport);
  return {
    runId: "r", summary: { state: state || "finished", last_step: last, ranks: summaryRanks, world_size: null },
    status, ranks: ranksJoined, reports: current.map((rank) => ({ rank: rank.rank, kind_checks: { grad_spike: { value: "checked" } } })),
    incidents: [], first: 0, last, judged: L.judgedThrough(ranksJoined, last, 0), hasJudge: current.length > 0,
  };
}

const HEALTHY = { run_state: { state: "healthy", reasons: [] }, ranks: [{ rank: 0, attempt: 1, state: "finished", last_step: 9 }] };

function drawRun(data, stale) {
  const target = element("div");
  run.draw(target, data, { view: "run", run: "r" }, stale);
  return {
    target,
    lead: target.querySelector("h1").textContent,
    caption: target.querySelector(".ribbon-caption").textContent,
    text: target.textContent,
    dots: target.querySelectorAll(".live-dot").length,
  };
}

const folder = fileURLToPath(new URL("../../ui/js/views/", import.meta.url));
const files = readdirSync(folder).filter((name) => name.endsWith(".js"));

// What a judgement shown on the page is made of; a view that writes one of these decides it itself.
const DECISIONS = [
  /"clear"/, /"not_checked"/, /"invariant"/, /"anomaly"/, /"observation"/,
  /nothing fired/i, /up to date/i, /every stored step/i, /not judged/i, /dashed outline/i, /read again/i,
  /not answering/i, /last known/i, /latest read/i, /not read yet/i, /no report/i, /judged whole/i, /"reading"/,
];

function strip(text) {
  return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
}

export const tests = {
  "the run view draws what logic decides: healthy, behind, an earlier attempt's report, the latest read failed"() {
    const healthy = drawRun(runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9));
    check(healthy.lead === "Nothing fired in 1 kind checked over steps 0 to 9.", healthy.lead);
    check(healthy.caption === "Every stored step judged.", healthy.caption);
    check(healthy.text.includes("step 9, up to date"), "the judged fact");

    const behind = drawRun(runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 5 } }], HEALTHY, 9));
    check(behind.lead === "Nothing fired in 1 kind checked over steps 0 to 5; steps 6 to 9 not judged yet.", behind.lead);
    check(behind.caption === "Judged through step 5; the dashed outline is not judged yet.", behind.caption);
    check(behind.text.includes("step 5, 4 steps behind the last stored"), "the judged fact when behind");

    const resumed = { run_state: { state: "unknown", reasons: [{ state: "unknown", code: "ranks_unknown", ranks: [0], detail: "1 rank without a current report" }] },
      ranks: [{ rank: 0, attempt: 2, state: "active", last_step: 9 }] };
    const older = drawRun(runData([{ rank: 0, attempt: 2, last_step: 9, report: { attempt: 1, last_step: 9 } }], resumed, 9, "active"));
    check(older.lead.startsWith("No rank has a current report from the judge"), older.lead);
    check(older.caption.startsWith("No step judged for the ranks' latest attempts"), older.caption);
    check(older.text.includes("not judged: no rank has a current report"), "the judged fact for an earlier attempt's report");
    check(!older.text.includes(L.NOT_YET_TAKEN), "the server's line is true here");
    check(older.dots === 1, "a live run shows its dot");

    const live = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9, "active");
    const failed = drawRun(live, { lastGood: Date.now() - 40000 });
    check(failed.lead === "Last known, read 40 s ago: Nothing fired in 1 kind checked over steps 0 to 9.", failed.lead);
    check(failed.caption.startsWith("Last known, read 40 s ago: "), failed.caption);
    check(failed.dots === 0, "no live dot while the latest read failed");
  },

  "the runs list and the ranks view draw no live dot and no check while the latest read failed"() {
    const listing = [{ run_id: "r", state: "active", last_step: 9, ranks: 1, incidents: {}, status_written_ms: 1 }];
    const reads = new Map([["r", { summary: { ranks: [{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }] },
      status: HEALTHY, incidents: [], first: 0, last: 9, at: Date.now() - 1000, failed: null, written: 1 }]]);
    const ctx = { current: () => true };
    let target = element("div");
    runs.draw(target, ctx, listing, null, reads);
    check(target.querySelectorAll(".stroke-clear").length === 1, "the check when judged whole");
    check(target.querySelectorAll("td .live-dot").length === 1, "the row's live dot");
    target = element("div");
    runs.draw(target, ctx, listing, { lastGood: Date.now() - 30000 }, reads);
    check(target.querySelectorAll(".stroke-clear").length === 0, "no check while the latest read failed");
    check(target.querySelectorAll(".live-dot").length === 0, "no live dot while the latest read failed");
    check(target.querySelector("h1").textContent.startsWith("Last known, read 30 s ago: "), target.querySelector("h1").textContent);
    // A kept row that does not reach the listing's last step: not read yet, no check.
    target = element("div");
    runs.draw(target, ctx, [Object.assign({}, listing[0], { last_step: 16 })], null, reads);
    check(target.querySelectorAll(".stroke-clear").length === 0, "no check for a row read before the listing moved");

    const model = { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }], token: null, status: null };
    target = element("div");
    ranks.draw(target, model, { view: "ranks", run: "r" }, null);
    check(target.querySelectorAll(".live-dot").length === 2, "the line's dot and the rank's");
    target = element("div");
    ranks.draw(target, model, { view: "ranks", run: "r" }, { lastGood: Date.now() - 20000 });
    check(target.querySelectorAll(".live-dot").length === 0, "no rank's live dot while the latest read failed");
    check(target.querySelector("h1").textContent.startsWith("Last known, read 20 s ago: "), "the ranks' sentence as last known");
  },

  "the read line drawn failing has no dot and says the server is not answering"() {
    const line = common.freshness("active", true, "");
    check(line.querySelectorAll(".live-dot").length === 1, "live");
    common.drawFreshness(line, { failing: true, lastGood: Date.now() - 12000 });
    check(line.querySelectorAll(".live-dot").length === 0, "no dot while failing");
    check(line.textContent.startsWith("The server is not answering; the last good read was at "), line.textContent);
  },

  async "the shell draws the view as last known and the read line as failing when a read fails after a good one"() {
    const main = element("main");
    const crumbs = element("ol");
    let calls = 0;
    let staleWith = null;
    const view = {
      async render(target, route, ctx) {
        calls += 1;
        if (calls === 1) {
          target.replaceChildren(common.freshness("active", true, ""));
          ctx.read(true);
        } else {
          ctx.failedRead({ path: "./v1/runs/r", status: 503 });
        }
      },
      stale(target, info) {
        staleWith = info;
      },
    };
    const shell = makeShell({ main, crumbs, forRoute: () => view, visible: () => false, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    check(token.target.querySelectorAll(".freshness .live-dot").length === 1, "live after a good read");
    await shell.refresh();
    check(staleWith && typeof staleWith.lastGood === "number", "the view was drawn as last known");
    check(token.target.querySelectorAll(".freshness .live-dot").length === 0, "the read line lost its dot");
    check(token.target.querySelector(".freshness").textContent.startsWith("The server is not answering"), "the read line says so");
    check(token.trouble.textContent === "The server did not answer (./v1/runs/r answered 503); trying again in 5 s. What is shown is from before: the last good read was at 8:00:00 PM.",
      token.trouble.textContent);
    shell.leave();
  },

  async "every view module loads with the names it imports"() {
    for (const name of files) await import(new URL("../../ui/js/views/" + name, import.meta.url));
  },

  "no view decides a mark, a caption or a fact itself"() {
    const found = [];
    for (const name of files) {
      const code = strip(readFileSync(folder + name, "utf8"));
      for (const pattern of DECISIONS) if (pattern.test(code)) found.push(name + ": " + pattern);
    }
    if (found.length) throw new Error("decided in a view, not in logic.js: " + found.join("; "));
  },

  "the check finds a decision written in a view"() {
    const bad = 'const mark = judged ? "clear" : "none"; caption.textContent = "Every stored step judged.";';
    const hits = DECISIONS.filter((pattern) => pattern.test(bad));
    if (hits.length < 2) throw new Error("the check missed a decision");
  },
};
