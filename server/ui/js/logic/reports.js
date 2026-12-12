import { capital, formatStep, plural, rankList, stepText } from "./words.js";

export function joinRanks(ranks, status) {
  const entries = new Map();
  for (const entry of status && Array.isArray(status.ranks) ? status.ranks : []) {
    if (entry && typeof entry.rank === "number" && !entries.has(entry.rank)) entries.set(entry.rank, entry);
  }
  return (ranks || []).map((rank) => Object.assign({}, rank, { entry: entries.get(rank && rank.rank) || null }));
}

export function hasCurrentReport(rank) {
  if (!(rank && rank.report && typeof rank.report.last_step === "number" && Number.isFinite(rank.report.last_step))) return false;
  if (rank.entry === null) return false;
  const entry = rank.entry || null;
  if (entry && (entry.attempt_without_steps === true || (entry.capture_stopped !== undefined && entry.capture_stopped !== null))) return false;
  const expected = entry ? (typeof entry.attempt === "number" ? entry.attempt : 0) : rank.attempt;
  const attempt = rank.report.attempt;
  if (typeof expected === "number" || typeof attempt === "number") return expected === attempt;
  return true;
}

export function unreportedRanks(ranks) {
  return (ranks || []).filter((rank) => rank && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

export function earlierReports(ranks) {
  return (ranks || []).filter((rank) => rank && rank.report && typeof rank.report.last_step === "number" && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

function upToDate(rank) {
  return hasCurrentReport(rank) && !(typeof rank.last_step === "number" && rank.report.last_step < rank.last_step);
}

export function firstStepRank(ranks) {
  const numbers = (ranks || []).map((rank) => rank && rank.rank).filter((rank) => typeof rank === "number" && Number.isFinite(rank));
  return numbers.length ? Math.min(...numbers) : null;
}

export function judgeHint(ranks) {
  if ((ranks || []).some(hasCurrentReport)) return null;
  if (earlierReports(ranks).length) return { command: false, text: "The judge has not yet reported on the ranks' latest attempts." };
  return { command: true, text: "Start the server with its judge, with the flags this one was given" };
}

function omittedWords(omitted) {
  return plural(omitted, "rank", "ranks") + " of the run not read";
}

export function judgedThrough(ranks, last, first) {
  const judged = (ranks || []).filter(hasCurrentReport);
  if (!judged.length) return null;
  if (unreportedRanks(ranks).length) return (typeof first === "number" ? first : 0) - 1;
  const behind = judged
    .filter((rank) => typeof rank.last_step === "number" && rank.report.last_step < rank.last_step)
    .map((rank) => rank.report.last_step);
  return behind.length ? Math.min(...behind) : last;
}

const REPORT_FACTS = ["attempt", "last_step", "steps", "rebuilds"];

export function reportMatches(report, summary) {
  if (!report || typeof report !== "object" || !summary || typeof summary !== "object") return false;
  return REPORT_FACTS.every((key) => typeof summary[key] !== "number" || report[key] === summary[key]);
}

function earlierOf(reading) {
  return reading && Array.isArray(reading.earlier) ? reading.earlier : [];
}

export function earlierWords(earlier) {
  if (!earlier || !earlier.length) return "";
  const steps = earlier.map((entry) => entry.step).filter((step) => typeof step === "number");
  const low = steps.length ? Math.min(...steps) : null;
  const high = steps.length ? Math.max(...steps) : null;
  const through = low === null ? "" : low === high ? " through step " + formatStep(low) : " through steps " + formatStep(low) + " to " + formatStep(high);
  return "what " + rankList(earlier.map((entry) => entry.rank)) + " checked is shown from " + (earlier.length === 1 ? "its report" : "their reports") + through;
}

function withEarlier(text, reading) {
  const earlier = earlierWords(earlierOf(reading));
  return earlier ? text + "; " + earlier : text;
}

export function readingWhy(reading) {
  if (!reading || !(reading.total > 0)) return "";
  const failed = Array.isArray(reading.failed) ? reading.failed : [];
  if (failed.length) return withEarlier("the " + (failed.length === 1 ? "report of " : "reports of ") + rankList(failed) + " could not be read", reading);
  if (reading.pending > 0 || earlierOf(reading).length) {
    return withEarlier(formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") + " read so far", reading);
  }
  return "";
}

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
  const earlier = earlierOf(reading);
  if (earlier.length) {
    parts.push(capital(earlierWords(earlier)) + " until " + (earlier.length === 1 ? "its current report is" : "their current reports are") + " read.");
  }
  if (reading.omitted > 0) parts.push("The run's summary leaves out " + plural(reading.omitted, "rank", "ranks") + ", whose reports were not read.");
  return parts.join(" ");
}

export function readingSentence(options) {
  const { first, last, reading } = options;
  return "No incident in " + stepText(first, last) + ", but what was checked is not known whole: " + readingWhy(reading) + ".";
}

export { earlierOf, omittedWords, upToDate, withEarlier };
