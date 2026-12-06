// What the run's views read: the run, its status, its incidents, its first stored step, and, through one reader a run
// kept across the view's reads, every rank's report and every rank's stored attempts.

import { apiPath, limited, read } from "./api.js";
import { firstStepRank, hasCurrentReport, joinRanks, judgedThrough, mergeIncidents } from "./logic.js";

// A page of ranks, read two at a time: the read API runs four reads at once and answers `503 busy` to a read that
// waits 2 s for one, so the page leaves room for the view's own reads and for other clients.
export const PAGE_RANKS = 16;
const WIDTH = 2;
// How long a view's read waits for the ranks' reads before it draws what it has; the rest are drawn as they come.
const WAIT_MS = 1500;
// A rank's read that failed is tried again this long after, at most this many times for the same report or attempt.
export const RETRY_MS = 10000;
const RETRIES = 3;
// Of a page, the ranks kept for attempts while reports are also waiting, so that on a run whose reports change at
// every read the attempts are still read.
const ATTEMPTS_KEPT = 4;

export async function loadRun(runId, options) {
  const withReports = !options || options.reports !== false;
  const withAttempts = Boolean(options && options.attempts);
  const [summary, status, listed] = await Promise.all([
    read(apiPath("runs", runId)),
    read(apiPath("runs", runId, "status"), { missing: true }),
    // Not found only for a run not found, which the summary read just now found: a failed read, never "no incident".
    read(apiPath("runs", runId, "incidents")),
  ]);
  // Each rank with its status entry, which says which attempt a current report must be of (logic.hasCurrentReport).
  const ranks = joinRanks(Array.isArray(summary.ranks) ? summary.ranks : [], status);
  const lowest = firstStepRank(ranks);
  const firstRow = lowest === null ? null : await read(apiPath("runs", runId, "ranks", lowest, "rows") + "?page_size=1", { missing: true });
  const firstStep = firstRow && Array.isArray(firstRow.rows) && firstRow.rows.length ? firstRow.rows[0].step : 0;
  const lastStep = typeof summary.last_step === "number" ? summary.last_step : firstStep;
  const judgedRanks = ranks.filter(hasCurrentReport);
  const incidents = mergeIncidents(listed && Array.isArray(listed.incidents) ? listed.incidents : [], status);
  const judged = judgedThrough(ranks, lastStep, Math.min(firstStep, lastStep));
  const base = {
    runId,
    summary,
    status,
    ranks,
    incidents,
    first: Math.min(firstStep, lastStep),
    last: lastStep,
    judged,
    hasJudge: judgedRanks.length > 0,
    withReports,
    withAttempts,
    // When these reads were made: a view drawn again from the reader's pages says this time, not the page's.
    readAt: Date.now(),
  };
  if (withReports || withAttempts) {
    const reader = readerFor(runId);
    await reader.want(ranks, { reports: withReports, attempts: withAttempts, wait: options && typeof options.wait === "number" ? options.wait : WAIT_MS });
  }
  return withReads(base);
}

// `data` (loadRun's) with what the run's reader holds now: the reports read and how far (reading), and each rank's
// attempts read and how far (attempts, attemptsReading). Reads nothing.
export function withReads(data) {
  const reader = readers.get(data.runId);
  const omitted = typeof data.summary.ranks_omitted === "number" && data.summary.ranks_omitted > 0 ? data.summary.ranks_omitted : 0;
  const reports = data.withReports && reader ? reader.reportsNow(data.ranks) : { reports: [], reading: { total: 0, read: 0, failed: [], pending: 0 } };
  const attempts = data.withAttempts && reader ? reader.attemptsNow(data.ranks) : { attempts: [], reading: { total: 0, read: 0, failed: [], pending: 0 } };
  attempts.reading.omitted = data.withAttempts ? omitted : 0;
  return Object.assign({}, data, {
    reports: reports.reports,
    reading: Object.assign({ omitted }, reports.reading),
    attempts: attempts.attempts,
    attemptsReading: attempts.reading,
  });
}

// Calls `listener` after each page of the run's reads; gives back the function that stops it.
export function listenReads(runId, listener) {
  return readerFor(runId).listen(listener);
}

const readers = new Map();

export function readerFor(runId, reader) {
  if (!readers.has(runId)) readers.set(runId, new RunReader(runId, reader || read));
  return readers.get(runId);
}

// Forgets every run's reader (for tests).
export function forgetReaders() {
  for (const reader of readers.values()) reader.stop();
  readers.clear();
}

// What a rank's report is read again for: the summary's digest of it changed.
function reportKey(rank) {
  return JSON.stringify(rank.report || null);
}

function reportAttempt(rank) {
  return rank.report && typeof rank.report.attempt === "number" ? rank.report.attempt : null;
}

// What a rank's attempts are read again for: its attempt changed, or its new attempt stored its first step.
function attemptKey(rank) {
  const entry = rank.entry || {};
  return [rank.attempt, entry.attempt, entry.attempt_without_steps === true, typeof rank.last_step === "number"].join("|");
}

// One reader a run: it holds each rank's report and attempts as last read, reads those the run's summary says changed,
// one pass at a time and a page of ranks at a time (no read of a rank overlaps another of it, and a view's reads
// again never start a second pass), and tells its listeners after each page. With no listener it stops after the page
// it is reading. A rank's read that fails is tried again after RETRY_MS, RETRIES times, and is said until then.
class RunReader {
  constructor(runId, readFn) {
    this.runId = runId;
    this.read = readFn;
    this.reports = new Map();
    this.attempts = new Map();
    this.wanted = { reports: [], attempts: [] };
    this.pass = null;
    this.listeners = new Set();
    this.hints = { starts: [], ends: [] };
    this.timer = null;
    this.waiting = 0;
  }

  listen(listener) {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  stop() {
    this.listeners.clear();
    clearTimeout(this.timer);
    this.timer = null;
  }

  // Asks for the ranks' reports (those with a current report) and attempts, and resolves when the pass this starts
  // ends or after `wait` ms, whichever is first.
  want(ranks, options) {
    this.wanted.reports = options.reports ? ranks.filter(hasCurrentReport).map((rank) => ({ rank: rank.rank, key: reportKey(rank), attempt: reportAttempt(rank) })) : [];
    this.wanted.attempts = options.attempts ? ranks.map((rank) => ({ rank: rank.rank, key: attemptKey(rank) })) : [];
    // A view's read counts as a listener while it waits, so its pass is not stopped for want of one.
    this.waiting += 1;
    const pass = this.start();
    let timer = null;
    const waited = new Promise((resolve) => {
      timer = setTimeout(resolve, options.wait || 0);
    });
    return Promise.race([pass, waited]).then(() => {
      clearTimeout(timer);
      this.waiting -= 1;
    });
  }

  start() {
    if (!this.pass) {
      this.pass = this.run().finally(() => {
        this.pass = null;
        this.again();
      });
    }
    return this.pass;
  }

  // A pass: pages until nothing wanted is left to read.
  async run() {
    for (;;) {
      if (!this.listeners.size && !this.waiting) return;
      const page = this.page(Date.now());
      if (!page.length) return;
      await limited(page, WIDTH);
      for (const listener of [...this.listeners]) {
        try {
          listener();
        } catch (error) {
          // A listener that fails stops nothing of the reads.
        }
      }
    }
  }

  // After a pass, a failed read is tried again RETRY_MS later while a view listens (a finished run is not read again
  // by its view).
  again() {
    clearTimeout(this.timer);
    this.timer = null;
    const retry = (held) => held && held.failed && held.tries <= RETRIES;
    const due = this.wanted.reports.some((want) => { const held = this.reports.get(want.rank); return held && held.key === want.key && retry(held); }) ||
      this.wanted.attempts.some((want) => { const held = this.attempts.get(want.rank); return held && held.key === want.key && retry(held); });
    if (due && this.listeners.size) this.timer = setTimeout(() => this.start(), RETRY_MS);
  }

  // The next page of reads: reports first (the verdict waits on them), with ATTEMPTS_KEPT ranks of the page kept for
  // attempts while any wait. A read that failed (`tries` counts the reads of the same report or attempt) is due again
  // RETRY_MS after it, RETRIES times.
  page(now) {
    const pending = (held, want) => !held || held.key !== want.key || (held.failed && held.tries <= RETRIES && now - held.at >= RETRY_MS);
    const reports = [];
    for (const want of this.wanted.reports) {
      if (reports.length >= PAGE_RANKS) break;
      const held = this.reports.get(want.rank);
      if (pending(held, want)) reports.push(() => this.readReport(want, held));
    }
    const attempts = [];
    for (const want of this.wanted.attempts) {
      if (attempts.length >= PAGE_RANKS) break;
      const held = this.attempts.get(want.rank);
      if (pending(held, want)) attempts.push(() => this.readAttempts(want, held));
    }
    const kept = Math.min(attempts.length, Math.max(ATTEMPTS_KEPT, PAGE_RANKS - reports.length));
    return [...reports.slice(0, PAGE_RANKS - kept), ...attempts.slice(0, kept)];
  }

  async readReport(want, held) {
    const tries = held && held.key === want.key ? held.tries + 1 : 1;
    try {
      const report = await this.read(apiPath("runs", this.runId, "ranks", want.rank, "report"), { missing: true });
      // A report the summary calls current and the read API does not have is a read that failed, not a rank with nothing.
      if (!report) throw new Error("no report");
      this.reports.set(want.rank, { key: want.key, attempt: want.attempt, report, failed: null, tries, at: Date.now() });
    } catch (error) {
      const kept = held && held.report && held.attempt === want.attempt ? held.report : null;
      this.reports.set(want.rank, { key: want.key, attempt: want.attempt, report: kept, failed: error, tries, at: Date.now() });
    }
  }

  async readAttempts(want, held) {
    const tries = held && held.key === want.key ? held.tries + 1 : 1;
    try {
      const segments = await rankAttempts(rowsProbe(this.read, this.runId, want.rank), this.hints);
      this.attempts.set(want.rank, { key: want.key, segments, failed: null, tries, at: Date.now() });
    } catch (error) {
      this.attempts.set(want.rank, { key: want.key, segments: null, failed: error, tries, at: Date.now() });
    }
  }

  // The reports to show and how far they were read. A rank read before whose report has changed since, of the same
  // attempt, shows the report read before until its read answers; one of another attempt is not read yet.
  reportsNow(ranks) {
    const reports = [];
    const failed = [];
    let pending = 0;
    for (const rank of ranks.filter(hasCurrentReport)) {
      const held = this.reports.get(rank.rank);
      const key = reportKey(rank);
      if (held && held.key === key && held.failed) failed.push(rank.rank);
      else if (held && held.report && (held.key === key || held.attempt === reportAttempt(rank))) reports.push(held.report);
      else pending += 1;
    }
    const total = ranks.filter(hasCurrentReport).length;
    return { reports, reading: { total, read: reports.length, failed, pending } };
  }

  attemptsNow(ranks) {
    const attempts = [];
    const failed = [];
    let pending = 0;
    for (const rank of ranks) {
      const held = this.attempts.get(rank.rank);
      if (held && held.key === attemptKey(rank) && held.failed) failed.push(rank.rank);
      else if (held && held.key === attemptKey(rank) && held.segments) attempts.push({ rank: rank.rank, segments: held.segments });
      else pending += 1;
    }
    return { attempts, reading: { total: ranks.length, read: attempts.length, failed, pending } };
  }
}

// --- a rank's attempts --------------------------------------------------------------------------------------------
//
// The read API serves a rank's rows resolved (each step from the attempt that owns it: an earlier attempt's steps end
// where a later one begins) or, with attempts=all, every attempt's rows in the order the server keeps the attempts.
// A page of one row from a step on is a cheap read, so a rank's attempts are found by halving: the resolved rows' attempt
// can only move on to a later one as the step grows, and an earlier attempt's rows past a later one's start are the
// steps it replaced. One attempt costs one read; a resume about twenty, and two to four on a rank that resumed where
// a rank read before did (`hints`).

// The reads of one rank's rows that rankAttempts makes, each a page of one row: {attempt, step} or null.
export function rowsProbe(readFn, runId, rank) {
  const base = apiPath("runs", runId, "ranks", rank, "rows") + "?page_size=1";
  const row = (page) => (page && Array.isArray(page.rows) && page.rows.length &&
    typeof page.rows[0].step === "number" ? { attempt: page.rows[0].attempt, step: page.rows[0].step } : null);
  return {
    // The first row of the rank's first attempt with rows, and the newest attempt with rows and its last step.
    async head() {
      const page = await readFn(base + "&attempts=all");
      const stored = page && page.stored_through && typeof page.stored_through.step === "number" ? page.stored_through : null;
      return { first: row(page), stored };
    },
    // The resolved row at the first step at or after `from`.
    async resolved(from) {
      return row(await readFn(base + (from === null ? "" : "&from_step=" + from)));
    },
    // The first row in the attempts' order with a step in [from, to).
    async all(from, to) {
      return row(await readFn(base + "&attempts=all&from_step=" + from + "&to_step=" + to));
    },
  };
}

const MOST_ATTEMPTS = 64;

// A rank's segments in the attempts' order: each {attempt, first, replaced}, `first` the step from which the attempt's
// rows are the resolved ones and `replaced` the steps ({first, last}) an earlier attempt had stored from there that it
// replaced, or null. An empty list for a rank with no stored step. `hints` ({starts, ends}) are steps found on other
// ranks, tried first, and given the steps found here.
export async function rankAttempts(probe, hints) {
  const hint = hints || { starts: [], ends: [] };
  const head = await probe.head();
  if (!head.first || !head.stored) return [];
  const newest = head.stored.attempt;
  const lastStep = head.stored.step;
  if (head.first.attempt === newest) return [{ attempt: newest, first: head.first.step, replaced: null }];
  let at = await probe.resolved(null);
  if (!at) return [];
  const segments = [{ attempt: at.attempt, first: at.step, replaced: null }];
  while (at.attempt !== newest && segments.length < MOST_ATTEMPTS) {
    const next = await firstChange(probe, at, lastStep, hint.starts);
    if (!next) break;
    segments.push({ attempt: next.attempt, first: next.step, replaced: null });
    remember(hint.starts, next.step);
    at = next;
  }
  for (let index = 0; index < segments.length; index += 1) {
    const end = index + 1 < segments.length ? segments[index + 1].first : lastStep + 1;
    segments[index].replaced = await replacedIn(probe, segments[index], end, hint.ends);
    if (segments[index].replaced) remember(hint.ends, segments[index].replaced.last);
  }
  return segments;
}

function remember(list, step) {
  const at = list.indexOf(step);
  if (at >= 0) list.splice(at, 1);
  list.unshift(step);
  list.length = Math.min(list.length, 4);
}

// The resolved row where the attempt after `from`'s begins: the first step at or after which the resolved rows'
// attempt is no longer `from`'s.
async function firstChange(probe, from, lastStep, hinted) {
  for (const step of hinted) {
    if (!(step > from.step && step <= lastStep)) continue;
    const there = await probe.resolved(step);
    if (!there || there.attempt === from.attempt) continue;
    const before = await probe.resolved(step - 1);
    if (before && before.attempt === from.attempt && before.step === step - 1) return there;
  }
  let low = from.step + 1;
  let high = lastStep;
  let found = null;
  while (low <= high) {
    const mid = low + Math.floor((high - low) / 2);
    const row = await probe.resolved(mid);
    if (!row) high = mid - 1;
    else if (row.attempt !== from.attempt) {
      found = row;
      high = mid - 1;
    } else low = row.step + 1;
  }
  return found;
}

// The steps in [segment.first, end) an attempt before the segment's had stored, as {first, last}, or null.
async function replacedIn(probe, segment, end, hinted) {
  const first = await probe.all(segment.first, end);
  if (!first || first.attempt === segment.attempt) return null;
  for (const step of hinted) {
    if (!(step >= first.step && step < end)) continue;
    const there = await probe.all(step, end);
    if (!there || there.attempt === segment.attempt || there.step !== step) continue;
    const after = step + 1 < end ? await probe.all(step + 1, end) : null;
    if (!after || after.attempt === segment.attempt) return { first: first.step, last: step };
  }
  let last = first.step;
  let low = first.step + 1;
  let high = end - 1;
  while (low <= high) {
    const mid = low + Math.floor((high - low) / 2);
    const row = await probe.all(mid, end);
    if (row && row.attempt !== segment.attempt) {
      last = row.step;
      low = row.step + 1;
    } else high = mid - 1;
  }
  return { first: first.step, last };
}
