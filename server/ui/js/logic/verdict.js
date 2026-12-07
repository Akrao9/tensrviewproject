// The run's verdict, one rule for every view: its standing, the lead and its lines, the server's lines shown under it,
// the "Judged through" fact, the note under the Incidents heading and the verdict sentence.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js, kinds.js, ranks.js, incidents.js and reports.js, and must import no module listed after it in
// logic.js.

import { capital, formatStep, plural, rankList, stepText } from "./words.js";
import { CLASSES, classWords, countsByClass } from "./kinds.js";
import { livenessLead } from "./ranks.js";
import { LIVENESS_KINDS } from "./incidents.js";
import {
  earlierReports, hasCurrentReport, judgedThrough, omittedWords, readingSentence, readingWhy, unreportedRanks, upToDate,
} from "./reports.js";

// --- judging: one rule for every view ------------------------------------------------------------------------
//
// The page's lead is built from the ranks' reports and the run's status together (runStanding, verdictLines). A line of
// the server's own (a run-state reason) is shown under it only when it adds something the lead does not say and does
// not contradict what the page has just read (serverLines): "no_steps" and "ranks_unknown" are either said by the lead
// (no judge, a rank with no report) or older than a report the page has read, and then the page says that the server
// has not yet taken the report into its state, in those words, instead of printing the server's line. No sentence is
// printed twice.

export const NOT_YET_TAKEN = "The server has not yet taken the report into its state.";

const JUDGING_CODES = ["no_steps", "ranks_unknown"];

// Whether a server reason is older than a report the page has read: "no_steps", or "ranks_unknown" naming a rank,
// where the page read a report that is current (of the rank's latest attempt) and at or past the rank's stored steps,
// which is what the server's line speaks of. A report of an older attempt, or behind the store, makes the line true.
function olderThanReports(reason, ranks) {
  if (!reason || !JUDGING_CODES.includes(reason.code)) return false;
  const fresh = new Set((ranks || []).filter(upToDate).map((rank) => rank.rank));
  if (reason.code === "no_steps") return fresh.size > 0;
  return Array.isArray(reason.ranks) && reason.ranks.length > 0 && reason.ranks.every((rank) => fresh.has(rank));
}

function reasonsOf(status) {
  return status && status.run_state && Array.isArray(status.run_state.reasons) ? status.run_state.reasons.filter((entry) => entry && typeof entry === "object") : [];
}

function stateOf(status) {
  return status && status.run_state && typeof status.run_state.state === "string" ? status.run_state.state : null;
}

// How far a run can be trusted, from its incidents, its ranks' reports and the server's run state together, for the
// run view's verdict and the runs list's mark alike. `ranks` are the run's (each with its report or none), `status`
// its status (run_state, liveness) or null, `first` and `last` its stored steps.
//   look: something needs a look (an incident, the server's "unhealthy", or a stalled job or stopped rank);
//   partial: nothing needs a look, but the run is not judged whole (no current report, a rank with none, the judge
//     behind, or a run state other than "healthy", which the page never contradicts);
//   mark and words: the class's shape when it needs a look, a hatch when partial, the check only when judged whole
//     and the server says "healthy".
export function runStanding(options) {
  const incidents = options.incidents || [];
  const ranks = options.ranks || [];
  const status = options.status || null;
  const first = typeof options.first === "number" ? options.first : 0;
  const last = typeof options.last === "number" ? options.last : first;
  const runState = stateOf(status);
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const reported = ranks.filter(hasCurrentReport).length;
  const unreported = unreportedRanks(ranks);
  const judged = judgedThrough(ranks, last, first);
  const stopped = livenessLead(status, status && Array.isArray(status.ranks) && status.ranks.length ? status.ranks : ranks);
  const counts = countsByClass(incidents);
  const worst = CLASSES.find((cls) => counts[cls] > 0) || (counts.unknown > 0 ? "unknown" : null);
  const look = incidents.length > 0 || runState === "unhealthy" || stopped !== null;
  const behind = reported > 0 && !unreported.length && judged !== null && judged < last;
  let why = "";
  if (!reported) why = "no judge has reported";
  else if (unreported.length) why = plural(unreported.length, "rank has", "ranks have") + " no current report";
  else if (omitted) why = plural(omitted, "rank was", "ranks were") + " not read (the summary lists the first " + formatStep(ranks.length) + ")";
  else if (readingWhy(options.reading)) why = readingWhy(options.reading);
  else if (behind) why = "steps " + formatStep(judged + 1) + " to " + formatStep(last) + " not judged yet";
  else if (runState !== "healthy") {
    const own = reasonsOf(status).find((entry) => entry.state === runState && typeof entry.detail === "string" && entry.detail &&
      !JUDGING_CODES.includes(entry.code));
    const older = reasonsOf(status).some((entry) => olderThanReports(entry, ranks));
    why = own ? "the server says " + runState + ": " + own.detail.replace(/[.]$/, "")
      : older ? "the server has not yet taken the report into its state"
      : "the server says " + (runState || "nothing of its state");
  }
  const partial = !look && why !== "";
  let mark = "clear";
  let words = "Judged, nothing fired";
  if (look) {
    mark = worst || "unknown";
    words = worst ? "Needs a look" : "Needs a look: " + (stopped ? "the job stalled or a rank stopped" : "the server says unhealthy");
  } else if (partial) {
    mark = "not_checked";
    words = "Not judged whole: " + why;
  }
  return { look, partial, why, judged, behind, reported, unreported, omitted, runState, stopped, mark, words };
}

// The run view's verdict: the lead sentence and the one under it. Liveness leads when the job stalled or a rank
// stopped; the detectors' sentence covers only the steps every rank's report reached and, in every form, says when
// the judge is behind; a rank with no report, or a run state that is not "healthy", is said, never passed over.
export function verdictLines(options) {
  const { incidents, parts, first, last } = options;
  const standing = runStanding(options);
  const detected = incidents.filter((incident) => !LIVENESS_KINDS.includes(incident.kind));
  const clause = standing.behind ? "; steps " + formatStep(standing.judged + 1) + " to " + formatStep(last) + " not judged yet." : null;
  const withClause = (sentence) => (clause ? sentence.replace(/[.]$/, "") + clause : sentence);
  const stored = earlierReports(options.ranks);
  // Reports there are, of no rank's latest attempt (a resume after them): none of them judges the run now.
  const noJudge = stored.length
    ? "No rank has a current report from the judge (" + rankList(stored) + " " + (stored.length === 1 ? "has a report" : "have reports") +
      " of an earlier attempt), so nothing here says whether the run is healthy."
    : "No judge has reported on this run, so nothing here says whether it is healthy.";
  let detector;
  if (!standing.reported) detector = noJudge;
  else if (detected.length) {
    detector = withClause(verdictSentence({ incidents: detected, parts, first, last }));
    if (standing.unreported.length) detector += " " + capital(plural(standing.unreported.length, "rank has", "ranks have")) +
      " no current report (" + rankList(standing.unreported) + "), so there may be more.";
  } else if (standing.unreported.length) {
    detector = formatStep(standing.unreported.length) + " of " + plural(options.ranks.length, "rank", "ranks") +
      (standing.unreported.length === 1 ? " has" : " have") + " no current report from the judge (" + rankList(standing.unreported) +
      "), so nothing here says whether the run is healthy.";
  } else if (standing.omitted) {
    detector = "The page read " + plural(options.ranks.length, "rank", "ranks") + " of the run and not the other " + formatStep(standing.omitted) +
      ", so nothing here says whether the run is healthy.";
  } else if (readingWhy(options.reading)) {
    detector = withClause(readingSentence({ first, last: standing.behind ? standing.judged : last, reading: options.reading }));
  } else {
    detector = withClause(verdictSentence({ incidents: [], parts, first, last: standing.behind ? standing.judged : last }));
  }
  const server = standing.runState !== "healthy" && !detected.length && standing.reported && !standing.unreported.length
    ? serverStateSentence(options.status, options.ranks) : null;
  if (standing.stopped) return { lead: standing.stopped, second: detector, standing };
  // The judge behind leads with the steps it reached; the server's own word on the run follows.
  if (server && standing.behind) return { lead: detector, second: server, standing };
  if (server) return { lead: server, second: detector, standing };
  return { lead: detector, second: null, standing };
}

// The server's own words when its run state is not "healthy": its first reason of that state that the page has not
// read past ("The server does not call this run healthy (degraded): ..."); when its only reasons are older than the
// reports the page read, that the server has not yet taken the report into its state.
export function serverStateSentence(status, ranks) {
  const state = stateOf(status);
  if (state === "healthy") return null;
  const reasons = reasonsOf(status);
  const own = reasons.find((entry) => entry.state === state && typeof entry.detail === "string" && entry.detail && !JUDGING_CODES.includes(entry.code));
  if (own) return "The server does not call this run healthy (" + state + "): " + own.detail.replace(/[.]$/, "") + ".";
  if (reasons.some((entry) => olderThanReports(entry, ranks))) return NOT_YET_TAKEN;
  // Its only reasons are about judging, which the lead says from the reports themselves.
  if (reasons.some((entry) => entry.state === state && JUDGING_CODES.includes(entry.code))) return null;
  return "The server does not call this run healthy (" + (state || "no state") + "): " + (status ? "it gives no reason" : "the run has no status yet") + ".";
}

// The server's reason lines shown under the verdict: only those that add something the lead does not say and do not
// contradict what the page has read (the rule above). `shown` are the verdict's own sentences.
export function serverLines(options) {
  const { status, ranks, shown, stopped } = options;
  const said = (shown || []).filter(Boolean).join(" ");
  const lines = [];
  let older = false;
  for (const entry of reasonsOf(status)) {
    if (entry.code === "incidents" || typeof entry.detail !== "string" || !entry.detail) continue;
    if (stopped && (entry.code === "status_summary" || entry.code === "observations")) continue;
    if (JUDGING_CODES.includes(entry.code)) {
      older = older || olderThanReports(entry, ranks);
      continue;
    }
    const detail = entry.detail.replace(/[.]$/, "");
    if (said.includes(detail)) continue;
    const line = capital(detail) + ".";
    if (!lines.includes(line)) lines.push(line);
  }
  if (older && !said.includes(NOT_YET_TAKEN)) lines.push(NOT_YET_TAKEN);
  return lines;
}

// The run's "Judged through" fact.
export function judgedFact(options) {
  const { ranks, judged, last } = options;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  if (!(ranks || []).some(hasCurrentReport)) {
    return earlierReports(ranks).length ? "not judged: no rank has a current report" : "not judged: no judge has reported";
  }
  const unreported = unreportedRanks(ranks);
  if (unreported.length) return "no step for every rank: " + rankList(unreported) + " " + (unreported.length === 1 ? "has" : "have") + " no current report";
  if (judged === null) return "unknown";
  const behind = last - judged;
  if (omitted) return "step " + formatStep(judged) + " on the ranks read; " + omittedWords(omitted);
  return "step " + formatStep(judged) + (behind > 0 ? ", " + plural(behind, "step", "steps") + " behind the last stored" : ", up to date");
}

// The line under the run's Incidents heading: why there are none, or that those listed are the server's own when no
// judge has reported; none otherwise.
export function incidentsNote(options) {
  const judged = (options.ranks || []).some(hasCurrentReport);
  if (!options.count && !judged && earlierReports(options.ranks).length) return "None reported for the ranks' latest attempts.";
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  if (!options.count && judged && omitted) return "None in the steps judged on the ranks read; " + omittedWords(omitted) + ".";
  if (!options.count) return judged ? "None in the steps judged." : "None reported: no judge has looked at this run.";
  return judged ? "" : "These are the server's own, from what it receives; no judge has looked at the records.";
}

// The verdict at the top of a run: never "healthy" alone. With incidents, their classes and the first step; with
// none, how many kinds were checked over which steps and how many were not.
export function verdictSentence(options) {
  const { incidents, parts, first, last } = options;
  if (incidents.length) {
    const counts = countsByClass(incidents);
    const firstStep = Math.min(...incidents.map((incident) => incident.step));
    const lead = counts.invariant + counts.anomaly + counts.unknown > 0 ? "Unhealthy" : "Observations only";
    return lead + ": " + classWords(counts) + ", the first at step " + formatStep(firstStep) + ".";
  }
  const checked = parts.clear.length;
  const off = parts.notChecked.length;
  let sentence = "Nothing fired in " + plural(checked, "kind", "kinds") + " checked over " + stepText(first, last);
  sentence += off ? "; " + plural(off, "kind was", "kinds were") + " not checked." : ".";
  return sentence;
}
