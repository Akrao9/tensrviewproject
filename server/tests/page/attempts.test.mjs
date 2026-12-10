// A rank's attempts as run-data.js finds them from the read API's rows (rankAttempts, against a stand-in of the rows
// route that gives what server/src/read.rs gives: resolved rows, or every attempt's in the attempts' order), and the
// reader that reads every rank's report and attempts a page of ranks at a time (loadRun, against a stand-in fetch).

import { atFixedClock, installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const data = await import("../../ui/js/run-data.js");
const { ReadFailure } = await import("../../ui/js/api.js");
const runView = await import("../../ui/js/views/run.js");
const { element } = await import("./fake-dom.mjs");
const { makeShell } = await import("../../ui/js/shell.js");

function equal(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + e);
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

// A rank's stored rows: `attempts` in the server's order, each {attempt, steps}. An attempt's rows are resolved below
// the first step of every later attempt that has rows (read.rs, cutoffs).
function rankModel(attempts) {
  const withRows = attempts.filter((entry) => entry.steps.length);
  const cut = withRows.map((entry, at) => {
    const later = withRows.slice(at + 1).map((other) => Math.min(...other.steps));
    return later.length ? Math.min(...later) : Infinity;
  });
  const resolved = withRows.flatMap((entry, at) => entry.steps.filter((step) => step < cut[at]).map((step) => ({ attempt: entry.attempt, step })))
    .sort((a, b) => a.step - b.step);
  const all = withRows.flatMap((entry) => entry.steps.slice().sort((a, b) => a - b).map((step) => ({ attempt: entry.attempt, step })));
  const newest = withRows[withRows.length - 1];
  const stored = newest ? { attempt: newest.attempt, step: Math.max(...newest.steps) } : null;
  return { resolved, all, stored };
}

// The rows route over one rank's model, for the queries rowsProbe makes.
function rowsRoute(model) {
  return (query) => {
    const from = query.has("from_step") ? Number(query.get("from_step")) : -Infinity;
    const to = query.has("to_step") ? Number(query.get("to_step")) : Infinity;
    const size = Number(query.get("page_size") || 1000);
    const rows = (query.get("attempts") === "all" ? model.all : model.resolved).filter((row) => row.step >= from && row.step < to).slice(0, size);
    return { rows: rows.map((row) => ({ run_id: "r", rank: 0, attempt: row.attempt, step: row.step })), stored_through: model.stored, held: null };
  };
}

function counted(model) {
  const route = rowsRoute(model);
  const probe = { count: 0 };
  probe.read = async (path) => {
    probe.count += 1;
    return route(new URL(path, "http://page/").searchParams);
  };
  return probe;
}

// What rankAttempts should find, read straight from the model.
function expected(model) {
  const segments = [];
  for (const row of model.resolved) {
    if (!segments.length || segments[segments.length - 1].attempt !== row.attempt) segments.push({ attempt: row.attempt, first: row.step, replaced: null });
  }
  if (!model.stored || segments.length === 0) return [];
  segments.forEach((segment, at) => {
    const end = at + 1 < segments.length ? segments[at + 1].first : model.stored.step + 1;
    const others = model.all.filter((row) => row.attempt !== segment.attempt && row.step >= segment.first && row.step < end);
    segment.replaced = others.length ? { first: Math.min(...others.map((row) => row.step)), last: Math.max(...others.map((row) => row.step)) } : null;
  });
  return segments;
}

const range = (from, to, by) => Array.from({ length: Math.floor((to - from) / (by || 1)) + 1 }, (_, at) => from + at * (by || 1));

async function attemptsOf(attempts, hints) {
  const model = rankModel(attempts);
  const probe = counted(model);
  const segments = await data.rankAttempts(data.rowsProbe(probe.read, "r", 0), hints || { starts: [], ends: [] });
  return { segments, reads: probe.count, model };
}

// A stand-in of the read API for loadRun: `ranks` summary entries; `reports` gives a rank's report or a status to
// answer; `incidents`, when given, answers the run's incidents (given the answer maker); each read waits `delay` ms; reads of reports and rows are counted, at once and in all.
// With no `delay` a read answers without a timer, so a whole pass of reads ends before any timer fires, the loader's
// `wait` included, however long the machine stalls between reads.
function fakeServer(options) {
  const server = { reads: [], inFlight: 0, most: 0, perRank: new Map(), mostPerRank: 0 };
  globalThis.fetch = async (path) => {
    const url = new URL(path, "http://page/");
    const parts = url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
    server.reads.push(url.pathname + url.search);
    const rank = parts[3] === "ranks" ? Number(parts[4]) : null;
    // The reader's reads (reports, and rows asked for a rank's attempts); the view's own read of the first row is not one.
    const counts = rank !== null && (parts[5] === "report" || url.searchParams.has("attempts") || url.searchParams.has("from_step"));
    if (counts) {
      server.inFlight += 1;
      server.most = Math.max(server.most, server.inFlight);
      server.perRank.set(rank, (server.perRank.get(rank) || 0) + 1);
      server.mostPerRank = Math.max(server.mostPerRank, server.perRank.get(rank));
    }
    if (options.delay) await new Promise((resolve) => setTimeout(resolve, options.delay));
    else await null;
    if (counts) {
      server.inFlight -= 1;
      server.perRank.set(rank, server.perRank.get(rank) - 1);
    }
    const answer = (status, body) => ({ ok: status === 200, status, json: async () => body });
    if (parts.length === 3) return answer(200, { run_id: "r", state: "finished", last_step: 9, ranks: options.ranks(), world_size: null });
    if (parts[3] === "status") {
      return answer(200, { run_state: { state: "healthy", reasons: [] },
        ranks: options.ranks().map((rank) => ({ rank: rank.rank, attempt: rank.attempt, state: rank.state, last_step: rank.last_step })) });
    }
    if (parts[3] === "incidents") return options.incidents ? options.incidents(answer) : answer(200, { incidents: [] });
    if (parts[5] === "rows") return answer(200, rowsRoute(options.model ? options.model(rank) : rankModel([{ attempt: 1, steps: range(0, 9) }]))(url.searchParams));
    if (parts[5] === "report") {
      const given = options.reports(rank);
      if (typeof given === "number") return answer(given, { error: { code: "x" } });
      return answer(200, given);
    }
    return answer(404, {});
  };
  return server;
}

const summaryRanks = (count, attempt) => Array.from({ length: count }, (_, rank) => ({ rank, attempt: attempt || 1, state: "finished", last_step: 9,
  report: { attempt: attempt || 1, last_step: 9 } }));
const reportOf = (rank, value) => ({ rank, attempt: 1, last_step: 9, kind_checks: { grad_spike: { value: value || "checked" } } });

async function until(test, what) {
  for (let at = 0; at < 400; at += 1) {
    if (test()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  throw new Error("waited for " + what);
}

export const tests = {
  async "one attempt costs one read and makes no notch"() {
    const found = await attemptsOf([{ attempt: 7, steps: range(0, 99) }]);
    equal(found.segments, [{ attempt: 7, first: 0, replaced: null }]);
    equal(found.reads, 1, "reads");
    equal(L.resumeNotches([{ rank: 0, segments: found.segments }]), []);
  },

  async "a resume that rewrote steps: where the later attempt begins and the steps it replaced"() {
    const found = await attemptsOf([{ attempt: 1, steps: range(0, 499) }, { attempt: 2, steps: range(400, 899) }]);
    equal(found.segments, [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 400, replaced: { first: 400, last: 499 } }]);
    check(found.reads <= 30, "a resume costs about twenty reads, not " + found.reads);
    const clean = await attemptsOf([{ attempt: 1, steps: range(0, 399) }, { attempt: 2, steps: range(400, 899) }]);
    equal(clean.segments[1], { attempt: 2, first: 400, replaced: null }, "a resume after the last step stored replaces nothing");
  },

  async "an attempt every later one replaced, a start again from the first step, and steps with gaps"() {
    const hidden = await attemptsOf([{ attempt: 1, steps: range(0, 500) }, { attempt: 2, steps: range(400, 450) }, { attempt: 3, steps: range(300, 900) }]);
    equal(hidden.segments, [{ attempt: 1, first: 0, replaced: null }, { attempt: 3, first: 300, replaced: { first: 300, last: 500 } }]);
    const again = await attemptsOf([{ attempt: 1, steps: range(0, 99) }, { attempt: 2, steps: range(0, 199) }]);
    equal(again.segments, [{ attempt: 2, first: 0, replaced: { first: 0, last: 99 } }]);
    equal(L.resumeNotches([{ rank: 0, segments: again.segments }]).map((notch) => notch.step), [0], "a start again is a notch at the first step");
    const gaps = await attemptsOf([{ attempt: 1, steps: range(0, 490, 10) }, { attempt: 2, steps: range(400, 890, 10) }]);
    equal(gaps.segments[1], { attempt: 2, first: 400, replaced: { first: 400, last: 490 } });
  },

  async "the attempts found equal the model's on random ranks"() {
    let seed = 12345;
    const random = (n) => {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      return seed % n;
    };
    for (let round = 0; round < 300; round += 1) {
      const count = 1 + random(4);
      const attempts = [];
      for (let at = 0; at < count; at += 1) {
        const first = random(300);
        const by = 1 + random(3);
        attempts.push({ attempt: 100 + at, steps: range(first, first + random(200), by) });
      }
      const found = await attemptsOf(attempts);
      equal(found.segments, expected(found.model), "round " + round + " " + JSON.stringify(attempts.map((a) => [a.steps[0], a.steps[a.steps.length - 1]])));
    }
  },

  async "a rank that resumed where another did takes a few reads, and one that resumed elsewhere is not fooled by the hint"() {
    const hints = { starts: [], ends: [] };
    const shape = [{ attempt: 1, steps: range(0, 499) }, { attempt: 2, steps: range(400, 899) }];
    await attemptsOf(shape, hints);
    const second = await attemptsOf(shape, hints);
    check(second.reads <= 8, "the second rank took " + second.reads + " reads");
    equal(second.segments[1], { attempt: 2, first: 400, replaced: { first: 400, last: 499 } });
    const other = await attemptsOf([{ attempt: 1, steps: range(0, 459) }, { attempt: 2, steps: range(380, 899) }], hints);
    equal(other.segments, [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 380, replaced: { first: 380, last: 459 } }]);
    const near = await attemptsOf([{ attempt: 1, steps: range(0, 499) }, { attempt: 2, steps: range(401, 899) }], hints);
    equal(near.segments[1], { attempt: 2, first: 401, replaced: { first: 401, last: 499 } }, "a step past the hint");
  },

  async "every rank's report is read, a page at a time, two at once, with no read of a rank overlapping another of it"() {
    data.forgetReaders();
    const ranks = summaryRanks(40);
    const server = fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 5 });
    const first = await data.loadRun("r", { wait: 0 });
    check(first.reading.total === 40 && first.reading.pending > 0, "not all read at once: " + JSON.stringify(first.reading));
    check(L.readingWhy(first.reading).endsWith("ranks' reports read so far"), L.readingWhy(first.reading));
    const reader = data.readerFor("r");
    let pages = 0;
    const stop = reader.listen(() => { pages += 1; });
    // A view's read again while the pass runs starts no second pass.
    await data.loadRun("r", { wait: 0 });
    await until(() => data.withReads(first).reading.pending === 0, "every report");
    stop();
    const done = data.withReads(first);
    equal([done.reading.read, done.reading.failed, done.reports.length], [40, [], 40]);
    check(server.most <= 2, "at most two reads at once, saw " + server.most);
    check(server.mostPerRank <= 1, "a rank read twice at once");
    const reportReads = server.reads.filter((path) => path.endsWith("/report")).length;
    equal(reportReads, 40, "each report read once");
    check(pages >= 2, "pages told to the listener: " + pages);
    // Nothing changed: a read again reads no report.
    await data.loadRun("r", { wait: 50 });
    equal(server.reads.filter((path) => path.endsWith("/report")).length, 40, "no report read again");
  },

  async "a report that cannot be read, or that the read API does not have, is said and makes the run not judged whole"() {
    data.forgetReaders();
    const ranks = summaryRanks(4);
    fakeServer({ ranks: () => ranks, reports: (rank) => (rank === 1 ? 503 : rank === 2 ? 404 : reportOf(rank)) });
    const loaded = await data.loadRun("r", { wait: 2000 });
    equal(loaded.reading.failed, [1, 2]);
    equal(loaded.reports.length, 2);
    const standing = L.runStanding({ incidents: [], ranks: loaded.ranks, status: { run_state: { state: "healthy", reasons: [] } }, first: 0, last: 9,
      reading: loaded.reading });
    check(standing.partial && standing.mark === "not_checked", "not judged whole");
    equal(standing.why, "the reports of ranks 1, 2 could not be read");
  },

  async "a report of the same attempt read before stands until its read again answers; one of an earlier attempt does not"() {
    data.forgetReaders();
    let ranks = summaryRanks(2);
    let value = "checked";
    fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank, value), delay: 30 });
    await data.loadRun("r", { wait: 2000 });
    ranks = ranks.map((rank) => Object.assign({}, rank, { last_step: 12, report: { attempt: 1, last_step: 12 } }));
    value = "insufficient";
    const moved = await data.loadRun("r", { wait: 0 });
    equal(moved.reading.pending, 0, "the earlier report stands");
    equal(moved.reports.map((report) => report.kind_checks.grad_spike.value), ["checked", "checked"]);
    ranks = ranks.map((rank) => Object.assign({}, rank, { attempt: 2, report: { attempt: 2, last_step: 12 } }));
    const resumed = await data.loadRun("r", { wait: 0 });
    equal([resumed.reading.pending, resumed.reports.length], [2, 0], "a report of another attempt is not shown for this one");
    data.forgetReaders();
  },

  async "the run view draws what it has read and draws again as each page of ranks comes, until its owner lets go"() {
    data.forgetReaders();
    const ranks = summaryRanks(40);
    fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 120 });
    const teardowns = [];
    const ctx = { crumbs() {}, current: () => true, read() {}, failedRead(error) { throw error; }, onTeardown: (release) => teardowns.push(release) };
    const target = element("div");
    await runView.render(target, { view: "run", run: "r" }, ctx, false);
    // Drawn before every report was read: the view did not wait for them all.
    const lead = () => target.querySelector("h1").textContent;
    check(/read so far\.$/.test(lead()), lead());
    await until(() => lead().startsWith("Nothing fired"), "the whole verdict, drawn by the reader's pages");
    check(target.querySelector(".reports-read") === null, "no note once every report is read");
    for (const release of teardowns) release();
    check(data.readerFor("r").listeners.size === 0, "the owner let go of the reader");
    data.forgetReaders();
  },

  async "a listener that throws stops neither the reads nor the other listeners, and its failure is reported once"() {
    data.forgetReaders();
    const ranks = summaryRanks(40);
    const server = fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 5 });
    const reported = [];
    const before = console.error;
    console.error = (...args) => reported.push(args);
    try {
      const told = [];
      let calls = 0;
      const failure = new Error("cannot draw");
      const stopBad = data.listenReads("r", () => { throw failure; }, (error) => told.push(error));
      const stopGood = data.listenReads("r", () => { calls += 1; });
      await data.loadRun("r", { wait: 0 });
      await until(() => server.reads.filter((path) => path.endsWith("/report")).length === 40 && !data.readerFor("r").pass, "every page read");
      check(calls >= 3, "the other listener was called after each page: " + calls);
      equal(told.length, calls, "the failing listener's owner is told of each failure");
      check(told.every((error) => error === failure), "with the error");
      equal(reported.length, 1, "the same failure is reported once");
      check(reported[0].includes(failure), "the report carries the error");
      stopBad();
      stopGood();
    } finally {
      console.error = before;
      data.forgetReaders();
    }
  },

  async "a run view that fails to draw a page of reads is said above the view and shown as last known, and the next good read draws it whole"() {
    data.forgetReaders();
    const ranks = summaryRanks(40);
    const server = fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 60 });
    const reported = [];
    const before = console.error;
    console.error = (...args) => reported.push(args);
    const shell = makeShell({ main: element("main"), crumbs: element("ol"), forRoute: () => runView, visible: () => false, clock: () => "8:00:00 PM" });
    try {
      const token = await shell.show({ view: "run", run: "r" });
      const target = token.target;
      const lead = () => target.querySelector("h1").textContent;
      check(/read so far\.$/.test(lead()), "drawn before every report was read: " + lead());
      const failure = new Error("cannot draw");
      const drawn = target.replaceChildren;
      let throws = 1;
      target.replaceChildren = function (...nodes) {
        if (throws > 0) {
          throws -= 1;
          throw failure;
        }
        return drawn.apply(this, nodes);
      };
      await until(() => !token.trouble.hidden, "the failed drawing said above the view");
      equal(token.trouble.textContent, L.drawTroubleText({ error: failure, wait: 5000, lastGoodClock: "8:00:00 PM", kept: true }));
      check(/^Last known/.test(lead()), "the view is drawn as last known: " + lead());
      check(target.querySelectorAll(".live-dot").length === 0 && target.querySelectorAll(".stroke-clear").length === 0, "no live dot or check mark");
      check(/could not be drawn/.test(target.querySelector(".freshness").textContent), "the read line says the reads were not drawn: " + target.querySelector(".freshness").textContent);
      await until(() => server.reads.filter((path) => path.endsWith("/report")).length === 40 && !data.readerFor("r").pass, "the reads went on");
      check(/^Last known/.test(lead()), "a later page does not draw the view as current: " + lead());
      equal(reported.length, 1, "reported once");
      check(reported[0].includes(failure), "the report carries the error");
      await shell.refresh();
      check(token.trouble.hidden, "the next good read clears the trouble line");
      check(lead().startsWith("Nothing fired"), "and draws the view whole: " + lead());
    } finally {
      console.error = before;
      shell.leave();
      data.forgetReaders();
    }
  },

  async "a run view whose last-known drawing fails too is emptied, not left looking current"() {
    data.forgetReaders();
    const ranks = summaryRanks(40);
    fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 60 });
    const before = console.error;
    const reported = [];
    console.error = (...args) => reported.push(args);
    const shell = makeShell({ main: element("main"), crumbs: element("ol"), forRoute: () => runView, visible: () => false, clock: () => "8:00:00 PM" });
    try {
      const token = await shell.show({ view: "run", run: "r" });
      const target = token.target;
      const failure = new Error("cannot draw");
      const drawn = target.replaceChildren;
      let throws = 2;
      target.replaceChildren = function (...nodes) {
        if (throws > 0) {
          throws -= 1;
          throw failure;
        }
        return drawn.apply(this, nodes);
      };
      await until(() => !token.trouble.hidden, "the failed drawing said above the view");
      equal(target.childElementCount, 0, "nothing of the old drawing is left");
      equal(token.trouble.textContent, L.drawTroubleText({ error: failure, wait: 5000, lastGoodClock: "8:00:00 PM", kept: false }));
      equal(reported.length, 2, "the failed page and the failed last-known drawing, each once");
    } finally {
      console.error = before;
      shell.leave();
      data.forgetReaders();
    }
  },

  async "a page keeps ranks for attempts while reports wait, so a run whose reports keep changing still has its resumes read"() {
    data.forgetReaders();
    const ranks = summaryRanks(40);
    fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 5 });
    const loaded = await data.loadRun("r", { wait: 0, attempts: true });
    const reader = data.readerFor("r");
    let pages = 0;
    const stop = reader.listen(() => { pages += 1; });
    await until(() => pages >= 1, "a page");
    const after = data.withReads(loaded);
    check(after.attemptsReading.read >= 4 && after.reading.read >= 1, "both read on the first page: " + JSON.stringify([after.reading, after.attemptsReading]));
    stop();
    data.forgetReaders();
  },

  async "a read that failed is tried again RETRY_MS later, three times, and then said until the summary changes"() {
    // The clock is held still, so a stall between the failed read and the check below cannot make the retry due.
    const now = Date.UTC(2026, 11, 10, 12, 0, 0);
    await atFixedClock(now, async () => {
      data.forgetReaders();
      const ranks = summaryRanks(2);
      const server = fakeServer({ ranks: () => ranks, reports: (rank) => (rank === 0 ? 503 : reportOf(rank)), delay: 1 });
      const loaded = await data.loadRun("r", { wait: 2000 });
      equal(loaded.reading.failed, [0]);
      equal(server.reads.filter((path) => path.endsWith("/ranks/0/report")).length, 1, "read once, not again at once");
      const reader = data.readerFor("r");
      equal(reader.page(now + data.RETRY_MS - 1).length, 0, "not again before RETRY_MS");
      for (let round = 0; round < 5; round += 1) {
        const tasks = reader.page(now + data.RETRY_MS);
        for (const task of tasks) await task();
      }
      equal(server.reads.filter((path) => path.endsWith("/ranks/0/report")).length, 4, "the first read and three again");
      equal(data.withReads(loaded).reading.failed, [0], "still said");
      data.forgetReaders();
    });
  },

async "an incidents answer whose body cannot be read fails the run's read instead of reading as no incident"() {
    data.forgetReaders();
    const ranks = summaryRanks(1).map((rank) => Object.assign({}, rank, { report: { attempt: 1, last_step: 9, incidents: 1 } }));
    fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 1,
      incidents: () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError("Unexpected token <"); } }) });
    let failure = null;
    try {
      await data.loadRun("r", { wait: 0 });
    } catch (error) {
      failure = error;
    }
    check(failure instanceof ReadFailure && failure.path === "./v1/runs/r/incidents" && failure.status === 200,
      "a 200 whose body does not parse is a failed read, got " + (failure ? failure.path + " " + failure.status : "no failure"));
    data.forgetReaders();
  },

  async "a run whose incidents are not found while its summary answers fails the run's read"() {
    data.forgetReaders();
    const ranks = summaryRanks(1).map((rank) => Object.assign({}, rank, { report: { attempt: 1, last_step: 9, incidents: 1 } }));
    fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank), delay: 1,
      incidents: (answer) => answer(404, { error: { code: "run_not_found", message: "no run r" } }) });
    let failure = null;
    try {
      await data.loadRun("r", { wait: 0 });
    } catch (error) {
      failure = error;
    }
    check(failure instanceof ReadFailure && failure.path === "./v1/runs/r/incidents" && failure.status === 404,
      "the incidents not found is a failed read, got " + (failure ? failure.path + " " + failure.status : "no failure"));
    data.forgetReaders();
  },

  async "the run's ranks' attempts are read when asked, and a rank whose rows cannot be read is said"() {
    data.forgetReaders();
    const ranks = summaryRanks(3);
    const server = fakeServer({ ranks: () => ranks, reports: (rank) => reportOf(rank),
      model: (rank) => rankModel([{ attempt: 1, steps: range(0, 499) }, { attempt: 2, steps: range(400 + rank, 899) }]) });
    const realFetch = globalThis.fetch;
    globalThis.fetch = async (path) => (String(path).includes("/ranks/2/rows") && String(path).includes("attempts=all") ? { ok: false, status: 503, json: async () => ({}) } : realFetch(path));
    const loaded = await data.loadRun("r", { wait: 3000, attempts: true });
    equal(loaded.attemptsReading.failed, [2]);
    equal(L.resumeNotches(loaded.attempts).map((notch) => [notch.step, notch.ranks]), [[400, [0]], [401, [1]]]);
    check(L.resumeCaption(L.resumeNotches(loaded.attempts), loaded.attemptsReading).includes("The attempts of rank 2 could not be read"), "said");
    void server;
    data.forgetReaders();
  },
};
