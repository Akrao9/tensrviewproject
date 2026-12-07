// The ranks' reports: which rank has a current report and which only an earlier attempt's, through which step every
// rank is judged, what the run view says of starting a judge, and how many of the reports were read.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js only, and must import no module that reads incidents, ranks' states or the verdict.

import { formatStep, plural, rankList, stepText } from "./words.js";

// The run summary's ranks, each with its entry in the run's status (`entry`, or null): what hasCurrentReport reads.
export function joinRanks(ranks, status) {
  const entries = new Map();
  for (const entry of status && Array.isArray(status.ranks) ? status.ranks : []) {
    if (entry && typeof entry.rank === "number" && !entries.has(entry.rank)) entries.set(entry.rank, entry);
  }
  return (ranks || []).map((rank) => Object.assign({}, rank, { entry: entries.get(rank && rank.rank) || null }));
}

// A rank has a current report as the server decides it (watchdog.rs, run_state): a report with a step, of the attempt
// the status names for the rank (an entry with no attempt is attempt 0; no entry, or no status, is no current report),
// and not of a rank whose new attempt has stored nothing yet (attempt_without_steps) or whose capture stopped. A report
// of an older attempt (after a resume) judges nothing of the rank now. Every view's ranks are joined first
// (run-data.js, rowView); a rank not joined (only in this module's tests) compares the summary's own attempt.
export function hasCurrentReport(rank) {
  if (!(rank && rank.report && typeof rank.report.last_step === "number" && Number.isFinite(rank.report.last_step))) return false;
  // Joined with the status (joinRanks) and no entry for the rank, or no status: the server calls it not current.
  if (rank.entry === null) return false;
  const entry = rank.entry || null;
  if (entry && (entry.attempt_without_steps === true || (entry.capture_stopped !== undefined && entry.capture_stopped !== null))) return false;
  const expected = entry ? (typeof entry.attempt === "number" ? entry.attempt : 0) : rank.attempt;
  const attempt = rank.report.attempt;
  if (typeof expected === "number" || typeof attempt === "number") return expected === attempt;
  return true;
}

// The ranks with no current report, a rank that has stored no step among them.
export function unreportedRanks(ranks) {
  return (ranks || []).filter((rank) => rank && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

// The ranks whose report has a step and is not current: of an earlier attempt, or of a rank whose new attempt has
// stored nothing yet or whose capture stopped.
export function earlierReports(ranks) {
  return (ranks || []).filter((rank) => rank && rank.report && typeof rank.report.last_step === "number" && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

// A current report that is not behind its rank's stored steps.
function upToDate(rank) {
  return hasCurrentReport(rank) && !(typeof rank.last_step === "number" && rank.report.last_step < rank.last_step);
}

// The rank whose first stored row gives the run's first step: its lowest rank (the runs list and the run view alike).
export function firstStepRank(ranks) {
  const numbers = (ranks || []).map((rank) => rank && rank.rank).filter((rank) => typeof rank === "number" && Number.isFinite(rank));
  return numbers.length ? Math.min(...numbers) : null;
}

// What the run view says of starting a judge: the command when no rank has a report of any attempt; when reports
// there are of earlier attempts only, that the judge has not yet reported on the new attempt; nothing otherwise.
export function judgeHint(ranks) {
  if ((ranks || []).some(hasCurrentReport)) return null;
  if (earlierReports(ranks).length) return { command: false, text: "The judge has not yet reported on the ranks' latest attempts." };
  return { command: true, text: "Start the server with its judge, with the flags this one was given" };
}

function omittedWords(omitted) {
  return plural(omitted, "rank", "ranks") + " of the run not read";
}

// The run's step through which every rank's current report is up to date with that rank's own stored steps: the lowest
// report step of a rank whose report is behind its stored steps, else `last`; null with no current report; one step
// before `first` when a rank with stored steps has no current report (none of the run's steps is judged for every
// rank). A rank that stopped early (its report as far as its own last step) holds nothing back.
export function judgedThrough(ranks, last, first) {
  const judged = (ranks || []).filter(hasCurrentReport);
  if (!judged.length) return null;
  if (unreportedRanks(ranks).length) return (typeof first === "number" ? first : 0) - 1;
  const behind = judged
    .filter((rank) => typeof rank.last_step === "number" && rank.report.last_step < rank.last_step)
    .map((rank) => rank.report.last_step);
  return behind.length ? Math.min(...behind) : last;
}

// --- the ranks' reports read ----------------------------------------------------------------------------------
//
// "What was checked" reads every rank's report, a page of ranks at a time (run-data.js). `reading` is {total, read,
// failed (ranks), pending, omitted}: the ranks with a current report, those whose report was read, those whose read
// failed, those not read yet, and the ranks the run's summary leaves out. Until every report is read, and when one
// could not be read, the run is not judged whole.

// Why the reports read do not make the run judged whole, or "" when they do.
export function readingWhy(reading) {
  if (!reading || !(reading.total > 0)) return "";
  const failed = Array.isArray(reading.failed) ? reading.failed : [];
  if (failed.length) return "the " + (failed.length === 1 ? "report of " : "reports of ") + rankList(failed) + " could not be read";
  if (reading.pending > 0) return formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") + " read so far";
  return "";
}

// The line above the checked bar: how many ranks' reports it is read from, while not all are, and which could not be.
export function reportsReadNote(reading) {
  if (!reading || !(reading.total > 0)) return "";
  const failed = Array.isArray(reading.failed) ? reading.failed : [];
  const parts = [];
  if (reading.pending > 0 || failed.length) {
    parts.push("Read from " + formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") +
      (reading.pending > 0 ? " so far; the others are being read." : "."));
  }
  if (failed.length) parts.push("The " + (failed.length === 1 ? "report of " : "reports of ") + rankList(failed) + " could not be read, so what " +
    (failed.length === 1 ? "it" : "they") + " checked is not known.");
  if (reading.omitted > 0) parts.push("The run's summary leaves out " + plural(reading.omitted, "rank", "ranks") + ", whose reports were not read.");
  return parts.join(" ");
}

// The verdict when nothing fired and the reports are not all read: no count of kinds checked, only why.
export function readingSentence(options) {
  const { first, last, reading } = options;
  return "No incident in " + stepText(first, last) + ", but what was checked is not known whole: " + readingWhy(reading) + ".";
}

// Shared with the other modules under logic/ only: logic.js does not give these names.
export { omittedWords, upToDate };
