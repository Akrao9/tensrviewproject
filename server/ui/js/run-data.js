import { apiPath, limited, read } from "./api.js";
import { reporter } from "./dom.js";
import { failureReport, firstStepRank, hasCurrentReport, joinRanks, judgedThrough, mergeIncidents, reportMatches } from "./logic.js";

export const PAGE_RANKS = 16;
const WIDTH = 2;
const WAIT_MS = 1500;
export const RETRY_MS = 10000;
const RETRIES = 3;
const ATTEMPTS_KEPT = 4;

export async function loadRun(runId, options) {
  const withReports = !options || options.reports !== false;
  const withAttempts = Boolean(options && options.attempts);
  const [summary, status, listed] = await Promise.all([
    read(apiPath("runs", runId)),
    read(apiPath("runs", runId, "status"), { missing: true }),
    read(apiPath("runs", runId, "incidents")),
  ]);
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
    readAt: Date.now(),
  };
  if (withReports || withAttempts) {
    const reader = readerFor(runId);
    await reader.want(ranks, { reports: withReports, attempts: withAttempts, wait: options && typeof options.wait === "number" ? options.wait : WAIT_MS });
    return withReads(base, reader);
  }
  return withReads(base);
}

function unread(total) {
  return { total, read: 0, failed: [], pending: total, earlier: [] };
}

export function withReads(data, given) {
  const reader = given || readers.get(data.runId);
  const omitted = typeof data.summary.ranks_omitted === "number" && data.summary.ranks_omitted > 0 ? data.summary.ranks_omitted : 0;
  const reports = !data.withReports ? { reports: [], reading: unread(0) }
    : reader ? reader.reportsNow(data.ranks) : { reports: [], reading: unread(data.ranks.filter(hasCurrentReport).length) };
  const attempts = !data.withAttempts ? { attempts: [], reading: unread(0) }
    : reader ? reader.attemptsNow(data.ranks) : { attempts: [], reading: unread(data.ranks.length) };
  attempts.reading.omitted = data.withAttempts ? omitted : 0;
  return Object.assign({}, data, {
    reports: reports.reports,
    reading: Object.assign({ omitted }, reports.reading),
    attempts: attempts.attempts,
    attemptsReading: attempts.reading,
  });
}

export function listenReads(runId, listener, failed) {
  return readerFor(runId).listen(listener, failed);
}

const readers = new Map();

export function readerFor(runId, reader) {
  if (!readers.has(runId)) readers.set(runId, new RunReader(runId, reader || read));
  return readers.get(runId);
}

export function forgetReaders() {
  for (const reader of readers.values()) reader.stop();
  readers.clear();
}

export function readersKept() {
  return readers.size;
}

function reportKey(rank) {
  return JSON.stringify(rank.report || null);
}

function reportAttempt(rank) {
  return rank.report && typeof rank.report.attempt === "number" ? rank.report.attempt : null;
}

function attemptKey(rank) {
  const entry = rank.entry || {};
  return [rank.attempt, entry.attempt, entry.attempt_without_steps === true, typeof rank.last_step === "number"].join("|");
}

class RunReader {
  constructor(runId, readFn) {
    this.runId = runId;
    this.read = readFn;
    this.reports = new Map();
    this.attempts = new Map();
    this.wanted = { reports: [], attempts: [] };
    this.pass = null;
    this.listeners = new Map();
    this.report = reporter();
    this.hints = { starts: [], ends: [] };
    this.timer = null;
    this.waiting = 0;
  }

  listen(listener, failed) {
    this.listeners.set(listener, typeof failed === "function" ? failed : null);
    return () => {
      this.listeners.delete(listener);
      this.release();
    };
  }

  stop() {
    this.listeners.clear();
    clearTimeout(this.timer);
    this.timer = null;
  }

  release() {
    if (this.listeners.size || this.waiting || this.pass) return;
    this.stop();
    if (readers.get(this.runId) === this) readers.delete(this.runId);
  }

  want(ranks, options) {
    this.wanted.reports = options.reports
      ? ranks.filter(hasCurrentReport).map((rank) => ({ rank: rank.rank, key: reportKey(rank), attempt: reportAttempt(rank), summary: rank.report }))
      : [];
    this.wanted.attempts = options.attempts ? ranks.map((rank) => ({ rank: rank.rank, key: attemptKey(rank) })) : [];
    this.waiting += 1;
    const pass = this.start();
    let timer = null;
    const waited = new Promise((resolve) => {
      timer = setTimeout(resolve, options.wait || 0);
    });
    return Promise.race([pass, waited]).then(() => {
      clearTimeout(timer);
      this.waiting -= 1;
      this.release();
    });
  }

  start() {
    if (!this.pass) {
      this.pass = this.run().finally(() => {
        this.pass = null;
        this.again();
        this.release();
      });
    }
    return this.pass;
  }

  async run() {
    for (;;) {
      if (!this.listeners.size && !this.waiting) return;
      const page = this.page(Date.now());
      if (!page.length) return;
      await limited(page, WIDTH);
      for (const [listener, failed] of [...this.listeners]) {
        try {
          listener();
        } catch (error) {
          this.report(failureReport("listener", error), error);
          if (failed) {
            try {
              failed(error);
            } catch (again) {
              this.report(failureReport("draw", again), again);
            }
          }
        }
      }
    }
  }

  again() {
    clearTimeout(this.timer);
    this.timer = null;
    const retry = (held) => held && held.failed && held.tries <= RETRIES;
    const due = this.wanted.reports.some((want) => { const held = this.reports.get(want.rank); return held && held.key === want.key && retry(held); }) ||
      this.wanted.attempts.some((want) => { const held = this.attempts.get(want.rank); return held && held.key === want.key && retry(held); });
    if (due && this.listeners.size) this.timer = setTimeout(() => this.start(), RETRY_MS);
  }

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
    const kept = held && held.report && held.attempt === want.attempt ? held.report : null;
    let entry;
    try {
      const report = await this.read(apiPath("runs", this.runId, "ranks", want.rank, "report"), { missing: true });
      if (!report) throw new Error("no report");
      entry = reportMatches(report, want.summary) ? { report, current: true, failed: null, unmatched: false }
        : { report: kept, current: false, failed: new Error("the report read is not the one the run's summary names"), unmatched: true };
    } catch (error) {
      entry = { report: kept, current: false, failed: error, unmatched: false };
    }
    this.reports.set(want.rank, Object.assign({ key: want.key, attempt: want.attempt, tries, at: Date.now() }, entry));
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

  reportsNow(ranks) {
    const reports = [];
    const failed = [];
    const earlier = [];
    let read = 0;
    let pending = 0;
    const current = ranks.filter(hasCurrentReport);
    for (const rank of current) {
      const held = this.reports.get(rank.rank);
      const same = Boolean(held) && held.key === reportKey(rank);
      if (same && held.current) {
        reports.push(held.report);
        read += 1;
        continue;
      }
      if (same && held.failed && !(held.unmatched && held.tries <= RETRIES)) failed.push(rank.rank);
      else pending += 1;
      if (held && held.report && held.attempt === reportAttempt(rank)) {
        reports.push(held.report);
        earlier.push({ rank: rank.rank, step: held.report.last_step });
      }
    }
    return { reports, reading: { total: current.length, read, failed, pending, earlier } };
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

export function rowsProbe(readFn, runId, rank) {
  const base = apiPath("runs", runId, "ranks", rank, "rows") + "?page_size=1";
  const row = (page) => (page && Array.isArray(page.rows) && page.rows.length &&
    typeof page.rows[0].step === "number" ? { attempt: page.rows[0].attempt, step: page.rows[0].step } : null);
  return {
    async head() {
      const page = await readFn(base + "&attempts=all");
      const stored = page && page.stored_through && typeof page.stored_through.step === "number" ? page.stored_through : null;
      return { first: row(page), stored };
    },
    async resolved(from) {
      return row(await readFn(base + (from === null ? "" : "&from_step=" + from)));
    },
    async all(from, to) {
      return row(await readFn(base + "&attempts=all&from_step=" + from + "&to_step=" + to));
    },
  };
}

const MOST_ATTEMPTS = 64;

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
