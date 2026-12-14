// The views only render what logic.js decides: every view module loads with the names it imports, and no view holds
// a mark, a caption or a fact of its own (the words and shape names below come only from logic.js).

import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { atFixedClock, element, installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const run = await import("../../ui/js/views/run.js");
const runs = await import("../../ui/js/views/runs.js");
const ranks = await import("../../ui/js/views/ranks.js");
const common = await import("../../ui/js/views/common.js");
const { makeShell } = await import("../../ui/js/shell.js");
const incidentView = await import("../../ui/js/views/incident.js");

// A stand-in server for the views' reads: each path answers the body given, or fails when `down` is set.
const server = { down: false, bodies: {} };
globalThis.fetch = async (path) => {
  if (server.down) throw new TypeError("no answer");
  const key = Object.keys(server.bodies).find((prefix) => String(path).startsWith(prefix));
  if (!key) return { ok: false, status: 404, json: async () => ({ error: { code: "not_found", message: "none" } }) };
  return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(server.bodies[key])) };
};

function serveRun() {
  const status = { run_state: { state: "healthy", reasons: [] }, incidents: [], ranks: [{ rank: 0, attempt: 1, state: "active", last_step: 9 }] };
  server.bodies = {
    "./v1/runs/r/status": status,
    "./v1/runs/r/incidents": { incidents: [{ rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }], proven: "gpu" }] },
    "./v1/runs/r/ranks/0/report": { rank: 0, kind_checks: { grad_spike: { value: "checked" }, stalled_weights: { value: "checked" } } },
    "./v1/runs/r/ranks/0/rows": { rows: [{ step: 0, scalars: {} }] },
    "./v1/runs/r/ranks/0/series": { points: [[0, 1], [4, 9], [9, 1]], downsampled: false, of: 3 },
    "./v1/runs/r": { run_id: "r", state: "active", last_step: 9, world_size: null, ranks: [{ rank: 0, attempt: 1, state: "active", last_step: 9, report: { attempt: 1, last_step: 9 } }] },
  };
}

const STAND_IN_CTX = { crumbs() {}, current: () => true, read() {}, failedRead() {}, onTeardown() {} };

// What no view drawn as last known may show: a check mark, a live dot, or one of these words without "last known".
const UNQUALIFIED = ["up to date", "Every stored step judged", "None in the steps judged", "Judged, nothing fired", "checked and clear",
  "Checked and clear", "Live"];

function assertLastKnown(target, what) {
  check(target.querySelectorAll(".stroke-clear").length === 0, what + ": a check mark while last known");
  check(target.querySelectorAll(".fill-clear").length === 0, what + ": a clear part of the bar while last known");
  check(target.querySelectorAll(".live-dot").length === 0, what + ": a live dot while last known");
  const leaves = [];
  const walk = (node) => {
    for (const child of node.children) {
      const own = Array.from(child.childNodes).filter((sub) => sub.nodeType === 3).map((sub) => sub.textContent).join("");
      if (own) leaves.push(child);
      walk(child);
    }
  };
  walk(target);
  for (const leaf of leaves) {
    const text = leaf.textContent;
    for (const phrase of UNQUALIFIED) {
      if (text.includes(phrase)) check(/last known/i.test(text), what + ": \"" + text + "\" without last known");
    }
  }
}
const { routerHeatmap } = await import("../../ui/js/heatmap.js");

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

// The time the tests that check an age in words draw at (atFixedClock): the views read the clock only through Date.now,
// so their ages are exact and do not depend on how long the machine takes to draw.
const NOW = Date.UTC(2026, 11, 10, 12, 0, 0);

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
// Drawing modules outside views/ that put words on the page: held to the same rule.
const drawers = ["heatmap.js"].map((name) => fileURLToPath(new URL("../../ui/js/" + name, import.meta.url)));

// What a judgement shown on the page is made of; a view that writes one of these decides it itself.
const DECISIONS = [
  /"clear"/, /"not_checked"/, /"invariant"/, /"anomaly"/, /"observation"/,
  /"gpu"/, /"cpu"/, /"untested"/, /\.proven\b/, /caught on/i, /planted failure/i,
  /nothing fired/i, /up to date/i, /every stored step/i, /not judged/i, /dashed outline/i, /read again/i,
  /not answering/i, /last known/i, /latest read/i, /not read yet/i, /no report/i, /judged whole/i, /"reading"/,
  /so far/i, /being read/i, /is shown from/i, /not known whole/i, /later attempt/i, /a resume\b/i, /--rerun/, /--rank/, /"Read from /,
  /<=?\s*0\.\d/,
];

// What the heatmap's judgement is made of: its colours, its words of shares and its rule of which step a cell shows.
const HEATMAP_DECISIONS = [/#[0-9a-fA-F]{6}\b/, /even share/i, /Math\.log2/, /no token/i, /starved/i, /\bexpert \d/i, /"%"/];

function strip(text) {
  return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
}

export const tests = {
  async "every view drawn as last known shows no check, no live dot and no unqualified judgement"() {
    await atFixedClock(NOW, async () => {
      serveRun();
      // The clock is held at NOW, so every age below is exactly 30 s. On the real clock this test once read "29 s" beside
      // the caption (CI, Dec 10, 2026): the view takes the time once per draw, and a lastGood read afresh from the clock
      // at each use fell below 29.5 s whenever 0.1 s passed inside the draw.
      const stale = { lastGood: NOW - 30000 };
      const live = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9, "active");
      let target = element("div");
      run.draw(target, live, { view: "run", run: "r" }, null);
      check(target.querySelectorAll(".stroke-clear").length > 0 && target.textContent.includes("up to date"), "the fresh run view shows its checks");
      target = element("div");
      run.draw(target, live, { view: "run", run: "r" }, stale);
      assertLastKnown(target, "run");
      // While reports are still being read, with a resume on the ribbon: the bar's note, the notch and its words say last known.
      const segments = [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 4, replaced: { first: 4, last: 6 } }];
      const reading = Object.assign({}, live, { reports: [], reading: { total: 1, read: 0, failed: [], pending: 1, omitted: 0 },
        attempts: [{ rank: 0, segments }], attemptsReading: { total: 1, read: 1, failed: [], pending: 0 }, readAt: NOW - 31000 });
      target = element("div");
      run.draw(target, reading, { view: "run", run: "r" }, stale);
      assertLastKnown(target, "run while reading");
      check(target.querySelector(".freshness").textContent.startsWith("The server is not answering"), target.querySelector(".freshness").textContent);
      check(target.querySelector("h1").textContent.startsWith("Last known, read 30 s ago: "), target.querySelector("h1").textContent);
      check(/\(last known, read 30 s ago\)$/.test(target.querySelector(".reports-read").textContent), target.querySelector(".reports-read").textContent);
      const notch = target.querySelector(".notch");
      check(/\(last known, read 30 s ago\)$/.test(notch.getAttribute("aria-label")), notch.getAttribute("aria-label"));
      check(target.querySelector(".ribbon-caption").textContent.startsWith("Last known: "), "the caption with its resume");
      check(target.querySelector(".ribbon-age").textContent.startsWith("Last known, read 30 s ago"), "the age beside the caption with its resume");
      // An incident's proven label is drawn as when fresh: it says how the kind's rule was tried, nothing of the run's health.
      target = element("div");
      run.draw(target, Object.assign({}, live, { incidents: [{ rank: 0, kind: "grad_spike", class: "observation", step: 4, proven: "gpu" }] }),
        { view: "run", run: "r" }, stale);
      assertLastKnown(target, "run with a proven label");
      const rowLabel = target.querySelector(".incident-row .proven-label");
      check(rowLabel && rowLabel.textContent === L.PROVEN_LABELS.gpu, "the row's proven label while last known");

      const listing = [{ run_id: "r", state: "active", last_step: 9, ranks: 1, incidents: {}, status_written_ms: 1 }];
      const reads = new Map([["r", { summary: { ranks: [{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }] },
        status: HEALTHY, incidents: [], first: 0, last: 9, at: NOW - 1000, failed: null, written: 1 }]]);
      target = element("div");
      runs.draw(target, { current: () => true }, listing, stale, reads);
      assertLastKnown(target, "runs");

      target = element("div");
      ranks.draw(target, { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }, { rank: 1, state: "finished", last_step: 9, attempt: 1 }],
        token: "more", status: null }, { view: "ranks", run: "r" }, stale);
      assertLastKnown(target, "ranks");
      check(!target.textContent.includes("Show more ranks"), "more ranks offered while last known");
      target = element("div");
      ranks.draw(target, { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }], token: "more", status: null }, { view: "ranks", run: "r" }, null);
      check(target.textContent.includes("Show more ranks"), "more ranks offered when fresh");

      target = element("div");
      const keys = L.incidentKeys([{ rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }] }]);
      await incidentView.render(target, { view: "incident", run: "r", key: keys[0] }, STAND_IN_CTX, false);
      check(target.querySelector(".ribbon-caption").textContent.startsWith("Every stored step judged."), "the fresh incident's caption");
      incidentView.stale(target, stale);
      assertLastKnown(target, "incident");
      const kickerLabel = target.querySelector(".kicker .proven-label");
      check(kickerLabel && kickerLabel.textContent === L.PROVEN_LABELS.gpu, "the incident's proven label while last known");
      check(target.querySelector(".rerun code") !== null, "the Rerun command is drawn, with no mark, while last known");

      // A router's incident: its heatmap and its series (the router's token entropy) say last known, with no mark.
      server.bodies["./v1/runs/r/incidents"] = { incidents: [{ rank: 0, kind: "routing_entropy_collapse", class: "anomaly", step: 4, router: "g",
        n_experts: 2, baseline: 0.9, share: 0.3 }] };
      server.bodies = { "./v1/runs/r/ranks/0/router": null, ...server.bodies };
      server.bodies["./v1/runs/r/ranks/0/router"] = { router: "g", experts: 2, from_step: 0, to_step: 10, width: 5, downsampled: true, of: 10,
        left_out: 0, first_left_out: null, columns: [{ first: 0, last: 4, steps: 5, no_tokens: 0, tokens: [5, 5], low: [0.5, 0.5], high: [0.5, 0.5] },
          { first: 5, last: 9, steps: 5, no_tokens: 0, tokens: [9, 1], low: [0.8, 0.1], high: [0.95, 0.2] }] };
      target = element("div");
      const routerKey = L.incidentKeys(server.bodies["./v1/runs/r/incidents"].incidents)[0];
      await incidentView.render(target, { view: "incident", run: "r", key: routerKey }, STAND_IN_CTX, false);
      const summaryLines = () => Array.from(target.querySelectorAll(".heatmap-summary li")).map((li) => li.textContent);
      check(summaryLines()[0].startsWith("Router g: 2 experts"), "the fresh heatmap's summary: " + summaryLines()[0]);
      check(target.querySelector(".chart-note").textContent.startsWith("The shaded band"), "the fresh series note");
      incidentView.stale(target, stale);
      assertLastKnown(target, "router incident");
      check(summaryLines()[0].startsWith("Last known, read 30 s ago: Router g"), "the heatmap's summary as last known: " + summaryLines()[0]);
      check(target.querySelector("canvas.heatmap-canvas").getAttribute("aria-label").startsWith("Last known"), "the heatmap's label as last known");
      check(target.querySelector(".chart-note").textContent.startsWith("Last known, read 30 s ago: The shaded band"),
        "the series note as last known: " + target.querySelector(".chart-note").textContent);
      check(target.querySelectorAll(".heatmap-summary [data-last-known]").length === 1 && target.querySelectorAll(".chart-note[data-last-known]").length === 1,
        "their age is brought up to date each second");
      serveRun();
    });
  },

  async "after the server comes back with unchanged data the view is drawn whole again and the trouble line cleared"() {
    serveRun();
    server.down = false;
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => run, visible: () => false, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    const lead = () => token.target.querySelector("h1").textContent;
    check(lead().startsWith("Observations only"), lead());
    server.down = true;
    await shell.refresh();
    check(lead().startsWith("Last known"), "stale after a failed read: " + lead());
    check(!token.trouble.hidden && token.trouble.textContent.startsWith("The server did not answer"), "the trouble line");
    shell.tick();
    check(token.target.querySelector(".freshness").textContent.startsWith("The server is not answering"), "the read line after a tick: " +
      token.target.querySelector(".freshness").textContent);
    check(lead().startsWith("Last known"), "still last known after a tick");
    server.down = false;
    await shell.refresh();
    check(lead().startsWith("Observations only"), "drawn whole again: " + lead());
    check(token.trouble.hidden && token.trouble.textContent === "", "the trouble line cleared");
    shell.leave();
  },

  async "the tick brings the age up to now in place: the focused element stays, the live region is not rewritten"() {
    serveRun();
    server.down = false;
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => run, visible: () => false, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    server.down = true;
    await shell.refresh();
    const link = token.target.querySelector(".incident-row");
    const heading = token.target.querySelector("h1");
    const caption = token.target.querySelector(".ribbon-caption");
    check(link && heading.textContent.startsWith("Last known"), "drawn as last known");
    link.focus();
    const before = heading.textContent;
    const said = caption.textContent;
    for (let at = 0; at < 3; at += 1) {
      token.lastGood -= 120000;
      shell.tick();
    }
    check(token.target.querySelector(".incident-row") === link && token.target.querySelector("h1") === heading, "the elements stay");
    check(document.activeElement === link, "focus stays");
    check(heading.textContent !== before && /read \d+ min ago/.test(heading.textContent), "the age counts on: " + heading.textContent);
    check(caption.textContent === said, "the live region is not rewritten");
    check(/read \d+ min ago/.test(token.target.querySelector(".ribbon-age").textContent), "the caption's age, outside the live region, counts on");
    shell.leave();
  },

  async "the ribbon's caption goes back to what the view says now when the pointer leaves"() {
    serveRun();
    server.down = false;
    const target = element("div");
    const keys = L.incidentKeys([{ rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }] }]);
    await incidentView.render(target, { view: "incident", run: "r", key: keys[0] }, STAND_IN_CTX, false);
    incidentView.stale(target, { lastGood: Date.now() - 20000 });
    const caption = target.querySelector(".ribbon-caption");
    const now = caption.textContent;
    check(now.startsWith("Last known"), now);
    const span = target.querySelector(".ribbon a");
    span.listeners.mouseenter[0]();
    check(caption.textContent !== now, "the span's words while pointed at");
    span.listeners.mouseleave[0]();
    check(caption.textContent === now, "back to the last-known caption: " + caption.textContent);
    // The caption is a live region: the age is not rewritten inside it each second.
    common.retimeLastKnownIn(target, Date.now() - 600000, Date.now());
    check(caption.textContent === now, "the live region rewritten: " + caption.textContent);
  },

  "no offer of more incidents or more runs while last known"() {
    const many = Array.from({ length: 12 }, (_, at) => ({ rank: 0, kind: "grad_spike", class: "observation", step: at, parameters: [{ name: "w" + at }] }));
    const data = Object.assign(runData([{ rank: 0, attempt: 1, last_step: 20, report: { attempt: 1, last_step: 20 } }], HEALTHY, 20), { incidents: many });
    let target = element("div");
    run.draw(target, data, { view: "run", run: "r" }, null);
    check(target.textContent.includes("Show 2 more"), "more incidents offered when fresh");
    target = element("div");
    run.draw(target, data, { view: "run", run: "r" }, { lastGood: Date.now() - 5000 });
    check(!target.textContent.includes("Show 2 more"), "more incidents offered while last known");
    const listing = [{ run_id: "r", state: "finished", last_step: 9, ranks: 1, incidents: {}, status_written_ms: 1 }];
    target = element("div");
    runs.draw(target, { current: () => true }, listing, null, new Map(), "next");
    check(target.textContent.includes("Show 100 more"), "more runs offered when fresh");
    target = element("div");
    runs.draw(target, { current: () => true }, listing, { lastGood: Date.now() - 5000 }, new Map(), "next");
    check(!target.textContent.includes("Show 100 more"), "more runs offered while last known");
  },

  async "the shell focuses a view only while it is the one shown"() {
    const main = element("main");
    let release;
    const slow = { render: () => new Promise((resolve) => { release = resolve; }) };
    const fast = { async render(target, route, ctx) { ctx.read(false); } };
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: (route) => (route.view === "slow" ? slow : fast), visible: () => false });
    document.activeElement = null;
    const first = shell.show({ view: "slow" });
    await shell.show({ view: "fast" });
    check(main.focusCount === 1, "the shown view focused");
    document.activeElement = null;
    release();
    await first;
    check(main.focusCount === 1, "a view left before its read ended took the focus");
    shell.leave();
  },

  async "a view whose last-known drawing throws still gets its trouble line and its retry"() {
    const main = element("main");
    let calls = 0;
    const view = {
      async render(target, route, ctx) {
        calls += 1;
        if (calls === 1) ctx.read(true);
        else ctx.failedRead({ path: "./v1/runs", status: 503 });
      },
      stale() {
        throw new TypeError("a drawing that fails");
      },
    };
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => view, visible: () => true, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "runs" });
    // The good read left a timer of its own: what counts is a timer set during the failed read, for the retry's wait.
    const before = token.timer;
    const waits = [];
    const real = globalThis.setTimeout;
    globalThis.setTimeout = (fn, wait) => {
      waits.push(wait);
      return real(fn, wait);
    };
    let thrown = null;
    try {
      await shell.refresh();
    } catch (error) {
      thrown = error;
    } finally {
      globalThis.setTimeout = real;
    }
    check(thrown instanceof TypeError, "the drawing's error is not swallowed");
    check(token.failures === 1, "the failed read is counted once: " + token.failures);
    check(!token.trouble.hidden && token.trouble.textContent.startsWith("The server did not answer"), "the trouble line is shown");
    const said = Number(token.trouble.textContent.match(/trying again in (\d+) s/)[1]) * 1000;
    check(token.timer !== null && token.timer !== before && waits.includes(said), "the retry is scheduled for the wait it names: " + waits);
    shell.leave();
  },

  async "a read that never answers is given up after 20 s and said as a failed read, so the view is read again"() {
    const realFetch = globalThis.fetch;
    const realTimeout = AbortSignal.timeout;
    const asked = [];
    // A fetch that answers nothing until its signal aborts, as a browser's does; the 20 s wait asked for is cut short.
    AbortSignal.timeout = (ms) => {
      asked.push(ms);
      return realTimeout.call(AbortSignal, 5);
    };
    globalThis.fetch = (path, init) => new Promise((resolve, reject) => {
      if (init && init.signal) init.signal.addEventListener("abort", () => reject(init.signal.reason));
    });
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => runs, visible: () => true, clock: () => "8:00:00 PM" });
    try {
      await Promise.race([shell.show({ view: "runs" }), new Promise((resolve) => setTimeout(resolve, 500))]);
      const token = shell.shown();
      check(asked.includes(20000), "the read asks to be given up after 20 s: " + asked);
      check(!token.reading, "the read is still waited for");
      check(token.failures === 1 && token.timer !== null, "a failed read with its retry: failures " + token.failures);
      check(!token.trouble.hidden && token.trouble.textContent.startsWith("The server did not answer"), "the trouble line: " + token.trouble.textContent);
    } finally {
      shell.leave();
      globalThis.fetch = realFetch;
      AbortSignal.timeout = realTimeout;
    }
  },

  async "a view that fails outside its own reads is said as a failed read and read again, and its error is not swallowed"() {
    const main = element("main");
    let calls = 0;
    const view = {
      async render(target, route, ctx) {
        calls += 1;
        if (calls === 1) ctx.read(false);
        else throw new TypeError("Cannot read properties of null (reading 'runs')");
      },
    };
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => view, visible: () => true, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "runs" });
    let thrown = null;
    try {
      await shell.refresh();
    } catch (error) {
      thrown = error;
    }
    try {
      check(thrown instanceof TypeError, "the view's error is not swallowed");
      check(token.failures === 1 && token.timer !== null, "a failed read with its retry: failures " + token.failures);
      check(!token.trouble.hidden && /trying again in 5 s/.test(token.trouble.textContent), "the trouble line: " + token.trouble.textContent);
    } finally {
      shell.leave();
    }
  },

  async "a total gradient spike charts the norm that spiked"() {
    serveRun();
    const incident = server.bodies["./v1/runs/r/incidents"].incidents[0];
    Object.assign(incident, { parameters: [], grad_norm: 100, baseline: 1, ratio: 100 });
    const key = L.incidentKeys([incident])[0];
    const realFetch = globalThis.fetch;
    const queries = [];
    globalThis.fetch = async (path, init) => {
      queries.push(String(path));
      return realFetch(path, init);
    };
    try {
      for (const clipped of [true, false]) {
        queries.length = 0;
        server.bodies["./v1/runs/r/ranks/0/rows"].rows = [
          { step: 4, grad_norm: clipped ? 1 : 100, clip_grad_norm: clipped ? 100 : null, scalars: {} },
        ];
        await incidentView.render(element("div"), { view: "incident", run: "r", key }, STAND_IN_CTX, false);
        check(queries.some((q) => q.includes("columns=scalars,clip_grad_norm")), queries.join(" "));
        const series = queries.filter((q) => q.includes("/series?"));
        check(series.length === 1 && series[0].includes("kind=" + (clipped ? "clip_grad_norm" : "grad_norm") + "&"), series.join(" "));
      }
    } finally {
      globalThis.fetch = realFetch;
    }
  },

  async "a scalars read that fails is said as a failed read, not as no scalar logged at the step"() {
    serveRun();
    server.down = false;
    const realFetch = globalThis.fetch;
    globalThis.fetch = async (path, init) => (String(path).includes("columns=scalars")
      ? { ok: false, status: 503, json: async () => ({ error: { code: "busy", message: "busy" } }) } : realFetch(path, init));
    try {
      const target = element("div");
      const keys = L.incidentKeys(server.bodies["./v1/runs/r/incidents"].incidents);
      await incidentView.render(target, { view: "incident", run: "r", key: keys[0] }, STAND_IN_CTX, false);
      const said = () => target.querySelector(".at-step").textContent;
      for (let at = 0; at < 200 && said().startsWith("Reading"); at += 1) await new Promise((resolve) => setTimeout(resolve, 5));
      check(!said().includes("No scalar was logged"), "a failed read said as a fact about the run: " + said());
      check(said().includes("could not be read") && said().includes("answered 503"), said());
    } finally {
      globalThis.fetch = realFetch;
    }
  },

  "the ranks' read line is live only when a rank's state, as the status gives it, is live"() {
    const target = element("div");
    ranks.draw(target, { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }], token: null,
      status: { ranks: [{ rank: 0, state: "lost", last_step: 9 }] } }, { view: "ranks", run: "r" }, null);
    check(target.querySelector(".rank-state").textContent.startsWith("Lost"), target.querySelector(".rank-state").textContent);
    check(target.querySelectorAll(".live-dot").length === 0, "a live dot over a lost rank");
  },

  async "a rebuild gives the focus back to the same incident link, or to the view"() {
    serveRun();
    server.down = false;
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => run, visible: () => false, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    const link = token.target.querySelector(".incident-row");
    const href = link.getAttribute("href");
    link.focus();
    server.down = true;
    await shell.refresh();
    check(document.activeElement !== link && document.activeElement.getAttribute("href") === href, "focus on the same incident after the last-known rebuild");
    server.down = false;
    await shell.refresh();
    check(token.target.querySelector("h1").textContent.startsWith("Observations only"), "drawn whole again");
    check(document.activeElement.getAttribute("href") === href && token.target.contains(document.activeElement), "focus on the same incident after recovery");
    // An element with no address that is gone: the focus goes to the view, never to the body.
    const button = element("button");
    token.target.append(button);
    button.focus();
    server.down = true;
    await shell.refresh();
    check(document.activeElement === main, "focus on the view's container");
    shell.leave();
  },

  "views draw marks and live dots only through the view's last-known rule"() {
    const found = [];
    for (const name of files.filter((file) => file !== "common.js")) {
      const code = strip(readFileSync(folder + name, "utf8"));
      if (/(^|[^\w])shape\(/.test(code.replace(/markShape\(/g, ""))) found.push(name + ": shape(");
      if (code.includes("live-dot")) found.push(name + ": live-dot");
    }
    if (found.length) throw new Error("drawn without logic.lastKnown: " + found.join("; "));
  },

  async "the run view draws what logic decides: healthy, behind, an earlier attempt's report, the latest read failed"() {
    await atFixedClock(NOW, async () => {
      const healthy = drawRun(runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9));
      check(healthy.lead === "Nothing fired in 1 kind checked over steps 0 to 9.", healthy.lead);
      check(healthy.caption === "Every stored step judged.", healthy.caption);
      check(healthy.text.includes("step 9, up to date"), "the judged fact");

      check(healthy.target.querySelectorAll(".fill-clear").length === 1 && healthy.text.includes("1 checked and clear") &&
        !healthy.text.includes("checked and clear through"), "the clear part drawn whole when judged whole");

      const behind = drawRun(runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 5 } }], HEALTHY, 9));
      check(behind.target.querySelectorAll(".fill-clear").length === 0, "no filled clear part while the judge is behind");
      check(behind.target.querySelectorAll(".checked-legend .stroke-clear").length + behind.target.querySelectorAll(".checked-lists .stroke-clear").length === 0 &&
        healthy.target.querySelectorAll(".checked-legend .stroke-clear").length === 1, "no check by the clear kinds while behind");
      check(behind.text.includes("1 checked and clear through step 5; steps 6 to 9 not judged yet"), "the legend says over which steps");
      check(behind.text.includes("Checked and clear through step 5; steps 6 to 9 not judged yet"), "the heading says over which steps");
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
      const failed = drawRun(live, { lastGood: NOW - 40000 });
      check(failed.lead === "Last known, read 40 s ago: Nothing fired in 1 kind checked over steps 0 to 9.", failed.lead);
      check(failed.caption === "Last known: Every stored step judged.", failed.caption);
      check(failed.target.querySelector(".ribbon-age").textContent === "Last known, read 40 s ago.", "the caption's age beside it");
      check(failed.dots === 0, "no live dot while the latest read failed");
    });
  },

  async "the run view draws the reports read so far, the reports that could not be read, and the resumes as notches"() {
    await atFixedClock(NOW, async () => {
      const summaryRanks = [0, 1].map((rank) => ({ rank, attempt: 2, last_step: 899, report: { attempt: 2, last_step: 899 } }));
      const status = { run_state: { state: "healthy", reasons: [] }, ranks: summaryRanks.map((rank) => ({ rank: rank.rank, attempt: 2, state: "finished", last_step: 899 })) };
      const segments = [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 400, replaced: { first: 400, last: 499 } }];
      const data = Object.assign(runData(summaryRanks, status, 899), {
        reading: { total: 2, read: 1, failed: [], pending: 1, omitted: 0 },
        attempts: [{ rank: 0, segments }, { rank: 1, segments }],
        attemptsReading: { total: 2, read: 2, failed: [], pending: 0 },
      });
      data.reports = data.reports.slice(0, 1);
      let drawn = drawRun(data);
      check(drawn.lead === "No incident in steps 0 to 899, but what was checked is not known whole: 1 of 2 ranks' reports read so far.", drawn.lead);
      check(drawn.target.querySelector(".reports-read").textContent === "Read from 1 of 2 ranks' reports so far; the others are being read.", "the bar's note");
      const notch = drawn.target.querySelector(".notch");
      check(notch && notch.getAttribute("tabindex") === "0", "a notch to tab to");
      check(notch.getAttribute("aria-label").startsWith("Step 400: a later attempt begins here on ranks 0, 1 (a resume); steps 400 to 499"), notch.getAttribute("aria-label"));
      check(drawn.caption.includes("A later attempt begins at step 400 (the notch)."), drawn.caption);
      notch.listeners.focus[0]();
      check(drawn.target.querySelector(".ribbon-caption").textContent === notch.getAttribute("aria-label"), "the notch says itself on focus");
      notch.listeners.blur[0]();
      check(drawn.target.querySelector(".ribbon-caption").textContent === drawn.caption, "and the caption again on blur");
      data.reading = { total: 2, read: 1, failed: [1], pending: 0, omitted: 0 };
      data.attemptsReading = { total: 2, read: 1, failed: [1], pending: 0 };
      data.attempts = data.attempts.slice(0, 1);
      drawn = drawRun(data);
      check(drawn.lead.endsWith("the report of rank 1 could not be read."), drawn.lead);
      check(drawn.caption.includes("The attempts of rank 1 could not be read"), drawn.caption);
      check(drawn.target.querySelectorAll(".stroke-clear").length === 0 || !drawn.text.includes("Nothing fired"), "no clean verdict");
      // Drawn again from the reader's pages, the read line keeps the time the run was read.
      data.readAt = NOW - 30000;
      drawn = drawRun(data);
      check(drawn.target.querySelector(".freshness").textContent.includes("read 30 s ago"), drawn.target.querySelector(".freshness").textContent);
    });
  },

  "an incident's Rerun command is text with a copy button, and none for a run ID a shell would misread"() {
    const part = incidentView.rerunPart("ui-run", 0, { kind: "grad_spike", step: 120, rank: 0 }, { first: 120, last: 122 });
    check(part.querySelector("code").textContent === "python -m tensorquill <store>/runs/ui-run --rank 0 --rerun ./ui-run.rank0.rrd", part.querySelector("code").textContent);
    check(part.querySelector("button.copy") !== null, "a copy button");
    check(part.querySelectorAll(".rerun-notes p").length === 3, "its notes");
    const none = incidentView.rerunPart("a b", 0, { kind: "grad_spike", step: 1, rank: 0 }, { first: 1, last: 1 });
    check(none.querySelector("code") === null && none.textContent.includes("No command is shown"), none.textContent);
  },

  async "the runs list and the ranks view draw no live dot and no check while the latest read failed"() {
    await atFixedClock(NOW, async () => {
      const listing = [{ run_id: "r", state: "active", last_step: 9, ranks: 1, incidents: {}, status_written_ms: 1 }];
      const reads = new Map([["r", { summary: { ranks: [{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }] },
        status: HEALTHY, incidents: [], first: 0, last: 9, at: NOW - 1000, failed: null, written: 1 }]]);
      const ctx = { current: () => true };
      let target = element("div");
      runs.draw(target, ctx, listing, null, reads);
      check(target.querySelectorAll(".stroke-clear").length === 1, "the check when judged whole");
      check(target.querySelectorAll("td .live-dot").length === 1, "the row's live dot");
      target = element("div");
      runs.draw(target, ctx, listing, { lastGood: NOW - 30000 }, reads);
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
      ranks.draw(target, model, { view: "ranks", run: "r" }, { lastGood: NOW - 20000 });
      check(target.querySelectorAll(".live-dot").length === 0, "no rank's live dot while the latest read failed");
      check(target.querySelector("h1").textContent.startsWith("Last known, read 20 s ago: "), "the ranks' sentence as last known");
    });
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
    staleWith = null;
    shell.tick();
    check(staleWith === null, "the tick does not rebuild the view");
    check(token.target.querySelectorAll(".freshness .live-dot").length === 0, "the read line lost its dot");
    check(token.target.querySelector(".freshness").textContent.startsWith("The server is not answering"), "the read line says so");
    check(token.trouble.textContent === "The server did not answer (./v1/runs/r answered 503); trying again in 5 s. What is shown is from before: the last good read was at 8:00:00 PM.",
      token.trouble.textContent);
    shell.leave();
  },

  async "the heatmap draws what logic decides: its summary, legend and label, and says when the store holds no counts"() {
    const columns = [{ first: 0, last: 4, steps: 5, no_tokens: 0, tokens: [5, 5], low: [0, 0.5], high: [0.5, 1] }, null];
    const answers = [
      { router: "g", experts: 2, from_step: 0, to_step: 10, width: 5, downsampled: true, columns, of: 5, left_out: 0, first_left_out: null },
      { router: "g", experts: null, columns: [], of: 0, left_out: 0, first_left_out: null },
      null,
      "fail",
    ];
    answers[2] = answers[0];
    const asked = [];
    const before = globalThis.fetch;
    globalThis.fetch = async (path) => {
      asked.push(path);
      const answer = answers[asked.length - 1];
      if (answer === "fail") return { ok: false, status: 503, json: async () => ({ error: { code: "store_unavailable", message: "m" } }) };
      return { ok: true, status: 200, json: async () => answer };
    };
    const part = element("section");
    const spec = L.routerFor({ kind: "starved_experts", experts: [{ router: "g", expert: 1 }] });
    const heat = routerHeatmap(part, { run: "r", rank: 0, spec, extent: { first: 0, last: 9 }, span: { first: 3, last: 9 }, cls: "anomaly",
      step: 3, ctx: { current: () => true } });
    await heat.draw(null);
    check(asked[0] === "./v1/runs/r/ranks/0/router?" + L.routerQuery("g", { from: 0, to: 10, points: 1000 - 64 - 8 }), asked[0]);
    const lines = Array.from(part.querySelectorAll(".heatmap-summary li")).map((li) => li.textContent);
    const want = L.heatmapSummary(answers[0], spec);
    check(lines.length === want.length && lines.every((line, at) => line === want[at]), "the summary is logic's: " + lines.join(" | "));
    check(lines.some((line) => line.startsWith("Expert 1 (starved): no token on a step")), "the named expert, from 1");
    const legend = Array.from(part.querySelectorAll(".heatmap-legend li")).map((li) => li.textContent);
    check(legend.join("|") === L.heatmapLegend(false).map((item) => item.label).join("|"), legend.join("|"));
    const label = part.querySelector("canvas.heatmap-canvas").getAttribute("aria-label");
    check(label === L.heatmapLabel("g", { first: 0, last: 9 }, L.heatmapRows(2, spec, 360, 1)) && label.includes(", one row an expert;"), "the label: " + label);
    check(part.querySelector("h2").textContent === L.heatmapTitle("g"), "the title");
    await heat.draw({ from: 2, to: 6 });
    check(asked[1].includes("from_step=2&to_step=7"), asked[1]);
    check(part.querySelector(".heatmap-summary").textContent === L.heatmapSummary(answers[1], spec).join(""), "no counts said");
    check(part.querySelector("canvas.heatmap-canvas").hidden === true, "no empty heatmap drawn");
    await heat.draw(null);
    check(part.querySelectorAll(".heatmap-summary li").length === want.length, "drawn again");
    await heat.draw(null);
    check(part.querySelector(".error") !== null, "the failed read is said");
    check(part.querySelectorAll(".heatmap-summary li").length === 0 && part.querySelectorAll(".heatmap-legend li").length === 0,
      "no summary or legend of an earlier read stays under a failed one");
    heat.release();
    globalThis.fetch = before;
  },

  async "a band is painted with its members' lowest and highest share, recorded through a stand-in canvas"() {
    const experts = 384;
    const even = 1 / experts;
    const low = new Array(experts).fill(even);
    const high = new Array(experts).fill(even);
    low[1] = 0;
    const answer = { router: "g", experts, from_step: 0, to_step: 10, width: 10, downsampled: true, of: 10, left_out: 0, first_left_out: null,
      columns: [{ first: 0, last: 9, steps: 10, no_tokens: 0, tokens: new Array(experts).fill(10), low, high }] };
    const before = globalThis.fetch;
    globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => answer });
    const calls = [];
    const state = {};
    const recorder = new Proxy(state, {
      get(target, name) {
        if (name === "fillRect") return (x, y, w, hgt) => calls.push({ fill: target.fillStyle, x, y, w, h: hgt });
        if (name in target) return target[name];
        return () => {};
      },
      set(target, name, value) {
        target[name] = value;
        return true;
      },
    });
    const part = element("section");
    const spec = L.routerFor({ kind: "starved_experts", experts: [{ router: "g", expert: 200, window_share: 0 }] });
    const heat = routerHeatmap(part, { run: "r", rank: 0, spec, extent: { first: 0, last: 9 }, span: { first: 3, last: 9 }, cls: "anomaly",
      step: 3, ctx: { current: () => true } });
    part.querySelector("canvas.heatmap-canvas").getContext = () => recorder;
    await heat.draw(null);
    const layout = L.heatmapRows(experts, spec, 360, 1);
    check(layout.banded && layout.rows[0].last >= 1, "expert 2 shares a band with expert 1");
    const painted = L.heatmapPaintRows(layout.rows, 16, 1);
    const fewer = [L.heatmapColour(-1, false), L.heatmapColour(-1, true)];
    const firstBand = calls.filter((call) => call.y === painted[0].top && call.x >= 64 && fewer.includes(call.fill));
    check(firstBand.length === 1, "the first band's cell keeps expert 2's step with no token: " + JSON.stringify(calls.filter((call) => call.y === painted[0].top)));
    // The label for screen readers says the bands as the legend and the summary do, and which expert has a row of its own.
    const label = part.querySelector("canvas.heatmap-canvas").getAttribute("aria-label");
    check(label === L.heatmapLabel("g", { first: 0, last: 9 }, layout), "the label is logic's: " + label);
    const bands = L.heatmapBandWords(layout.band);
    const said = [label, ...[...part.querySelectorAll(".heatmap-legend li"), ...part.querySelectorAll(".heatmap-summary li")].map((li) => li.textContent)].filter((text) => text.includes(bands));
    check(said.length === 3 && label.includes("expert 200 has a row of its own") && !label.includes("one row an expert"), "the bands said alike: " + said.join(" | "));
    // The pointer at the middle of expert 200's painted row reads expert 200, from its client position and the canvas's
    // box (here 10.5 CSS pixels from the page's left and 30.25 from its top).
    const own = painted.find((place) => place.row.first === 199);
    const canvas = part.querySelector("canvas.heatmap-canvas");
    canvas.getBoundingClientRect = () => ({ left: 10.5, top: 30.25, width: canvas.width / window.devicePixelRatio, height: canvas.height / window.devicePixelRatio });
    canvas.listeners.pointermove[0]({ clientX: 510.5, clientY: 30.25 + (own.top + own.bottom) / 2 });
    const hovered = part.querySelector(".heatmap-hover").textContent;
    check(hovered.startsWith("Expert 200, step"), "the pointer reads the row under it: " + hovered);
    const below = painted[painted.indexOf(own) + 1];
    canvas.listeners.pointermove[0]({ clientX: 510.5, clientY: 30.25 + below.top + 0.25 });
    check(part.querySelector(".heatmap-hover").textContent.startsWith("Experts " + (below.row.first + 1) + " to "),
      "a quarter pixel under its edge reads the next row: " + part.querySelector(".heatmap-hover").textContent);
    canvas.listeners.pointerleave[0]({ pointerType: "mouse" });
    check(part.querySelector(".heatmap-hover").textContent === L.HEATMAP_HINT, "the hint again when the pointer leaves");
    // A touch reads the cell it lands on, and the words stay when the finger lifts and so leaves the canvas.
    canvas.listeners.pointerdown[0]({ pointerType: "touch", clientX: 510.5, clientY: 30.25 + (own.top + own.bottom) / 2 });
    canvas.listeners.pointerleave[0]({ pointerType: "touch" });
    check(part.querySelector(".heatmap-hover").textContent.startsWith("Expert 200, step"), "a touch's cell stays said: " + part.querySelector(".heatmap-hover").textContent);
    // At 2 screen pixels a CSS pixel a row's edge can lie on a half CSS pixel or a whole one. The pointer on the screen
    // pixel just above an edge (its client y half a CSS pixel less) reads the row above, on the one at the edge the row
    // below: rounding the position to a whole CSS pixel errs at a whole edge, cutting it errs at a half one.
    const ratioBefore = window.devicePixelRatio;
    window.devicePixelRatio = 2;
    canvas.getBoundingClientRect = () => ({ left: 10.5, top: 30, width: canvas.width / 2, height: canvas.height / 2 });
    await heat.draw(null);
    const halves = L.heatmapPaintRows(L.heatmapRows(experts, spec, 360, 2).rows, 16, 2);
    const edges = [halves.findIndex((place, index) => index > 0 && place.top % 1 === 0.5), halves.findIndex((place, index) => index > 0 && place.top % 1 === 0)];
    check(edges.every((at) => at > 0), "edges on a half and on a whole pixel at ratio 2");
    for (const at of edges) {
      for (const [shift, place] of [[-0.5, halves[at - 1]], [0, halves[at]]]) {
        canvas.listeners.pointermove[0]({ clientX: 510.5, clientY: 30 + halves[at].top + shift });
        const read = part.querySelector(".heatmap-hover").textContent;
        const band = place.row.last > place.row.first;
        check(read.startsWith((band ? "Experts " : "Expert ") + (place.row.first + 1) + (band ? " to " : ",")), shift + " from the edge at " + halves[at].top + " reads " + read);
      }
    }
    window.devicePixelRatio = ratioBefore;
    heat.release();
    globalThis.fetch = before;
  },

  "the heatmap's file holds no words of its own: every string in it is a name, a token or the failed read's words"() {
    const code = strip(readFileSync(drawers[0], "utf8"));
    const allowed = new Set(["./api.js","./dom.js","./logic.js","./ribbon.js","color-scheme","dark","canvas","heatmap-swatch","aria-hidden","true","2d","idle","--rule","--soft","div","heatmap","heatmap-canvas","img","p","heatmap-hover","aria-live","polite","ul","heatmap-legend","heatmap-summary","chart-head","h2","label","span","soft small"," rank ","read","--ink","--font","right","middle","600 ","","11px ","--","unknown","soft","center","top","li","aria-label","pointermove","pointerdown","pointerleave","touch","function","runs","ranks","router","?","error","code","the router's counts"," ","answered "," (",")","did not answer",".","hatch","dots"]);
    const own = [...code.matchAll(/"([^"\\]*)"/g)].map((m) => m[1]).filter((text) => !allowed.has(text));
    check(!own.length, "words written in heatmap.js, not in logic.js: " + own.join(" | "));
    check(!/'[^']*[a-z]{3}[^']*'|`[^`]*[a-z]{3}/i.test(code.replace(/"[^"]*"/g, "")), "no other quotes in heatmap.js");
  },

  async "every view module loads with the names it imports"() {
    for (const name of files) await import(new URL("../../ui/js/views/" + name, import.meta.url));
  },

  "no view decides a mark, a caption or a fact itself"() {
    const found = [];
    for (const path of [...files.map((name) => folder + name), ...drawers]) {
      const code = strip(readFileSync(path, "utf8"));
      const patterns = drawers.includes(path) ? [...DECISIONS, ...HEATMAP_DECISIONS] : DECISIONS;
      for (const pattern of patterns) if (pattern.test(code)) found.push(path.split("/").pop() + ": " + pattern);
    }
    if (found.length) throw new Error("decided in a view, not in logic.js: " + found.join("; "));
  },

  "the check finds a decision written in a view"() {
    const bad = 'const mark = judged ? "clear" : "none"; caption.textContent = "Every stored step judged.";';
    const hits = DECISIONS.filter((pattern) => pattern.test(bad));
    if (hits.length < 2) throw new Error("the check missed a decision");
  },

  async "a view's release that throws is reported once, the releases after it still run, and the next view shows"() {
    const reported = [];
    const before = console.error;
    console.error = (...args) => reported.push(args);
    try {
      const failure = new Error("cannot release");
      let released = 0;
      const leaving = {
        async render(target, route, ctx) {
          ctx.onTeardown(() => { throw failure; });
          ctx.onTeardown(() => { released += 1; });
          target.replaceChildren(element("p"));
          ctx.read(false);
        },
      };
      const next = {
        async render(target, route, ctx) {
          const line = element("p");
          line.textContent = "the next view";
          target.replaceChildren(line);
          ctx.read(false);
        },
      };
      const main = element("main");
      const shell = makeShell({ main, crumbs: element("ol"), forRoute: (route) => (route.view === "next" ? next : leaving), visible: () => false });
      await shell.show({ view: "leaving" });
      await shell.show({ view: "next" });
      check(released === 1, "the release after the failing one ran: " + released);
      check(main.textContent.includes("the next view"), "the next view shows: " + main.textContent);
      check(reported.length === 1 && reported[0].includes(failure), "the failure is reported with its error: " + reported.length);
      await shell.show({ view: "leaving" });
      await shell.show({ view: "next" });
      check(released === 2, "released again: " + released);
      check(reported.length === 1, "the same failure is not reported again: " + reported.length);
      shell.leave();
    } finally {
      console.error = before;
    }
  },

  async "a visibility refresh asked while a read is in flight runs once that read ends"() {
    let isVisible = false;
    let release;
    let renders = 0;
    const view = {
      async render(target, route, ctx) {
        renders += 1;
        if (renders === 1) {
          await new Promise((resolve) => { release = resolve; });
        }
        ctx.read(true);
      },
    };
    const shell = makeShell({ main: element("main"), crumbs: element("ol"), forRoute: () => view, visible: () => isVisible });
    const shown = shell.show({ view: "run", run: "r" });
    while (!release) await Promise.resolve();
    isVisible = true;
    // Refresh asked while render #1 is still running: must queue and run render #2 once #1 finishes.
    shell.refresh();
    release();
    await shown;
    await new Promise((resolve) => setTimeout(resolve, 10));
    check(renders === 2, "queued visibility refresh ran once in-flight read ended: " + renders);
    shell.leave();
  },
};
