// A rank's state and its liveness: the words for each state, which states are live, the ranks view's mark, notes,
// columns and sentence, and the liveness lead of a run's verdict.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js only, and must import no module that reads incidents or reports.

import { capital, formatStep, joinWords, plural } from "./words.js";

// --- runs and ranks -------------------------------------------------------------------------------------------

export const LIVE_STATES = ["active", "starting", "paused"];
const ATTENTION_STATES = ["silent", "unresponsive", "reconnecting", "lost", "capture_stopped"];

export const STATE_WORDS = {
  active: "live",
  starting: "starting",
  paused: "paused",
  silent: "silent",
  unresponsive: "unresponsive",
  reconnecting: "reconnecting",
  lost: "lost",
  finished: "finished",
  capture_stopped: "capture stopped",
  abandoned: "abandoned",
};

export function stateWords(state) {
  if (typeof state !== "string" || !state) return "unknown";
  return STATE_WORDS[state] || state.replace(/_/g, " ");
}

export function isLive(state) {
  return LIVE_STATES.includes(state) || ["silent", "unresponsive", "reconnecting"].includes(state);
}

// The mark a rank's state takes in the ranks view: a live dot, a check when finished, a square when lost, a triangle
// when silent, unresponsive or reconnecting, a hatch when its capture stopped, an outline otherwise.
export function rankMark(state) {
  if (LIVE_STATES.includes(state)) return "live";
  if (state === "finished") return "clear";
  if (state === "lost") return "invariant";
  if (["silent", "unresponsive", "reconnecting"].includes(state)) return "anomaly";
  if (state === "capture_stopped") return "not_checked";
  return "unknown";
}

// What a rank's row adds to its state, from the status's entry: liveness not judged, an end that was not a clean close.
export function rankNotes(watched) {
  const notes = [];
  if (watched && watched.liveness === "not_checked") notes.push("liveness not checked");
  if (watched && watched.ended && watched.ended.state && watched.ended.state !== "closed") notes.push(String(watched.ended.state).replace(/_/g, " "));
  return notes;
}

// The ranks view's columns: Host only when at least one rank gives a host.
export function rankColumns(ranks) {
  const hosts = (ranks || []).some((rank) => rank && typeof rank.host === "string" && rank.host);
  return ["Rank", "State", "Last step", "Attempt", ...(hosts ? ["Host"] : []), "Last heard"];
}

const STOPPED_STATES = ["lost", "silent", "unresponsive"];

// The ranks a run's liveness names: "rank 3 was lost at step 17", "rank 5 is silent at step 300".
function troubleWords(ranks, states) {
  const troubled = ranks.filter((rank) => states.includes(rank.state));
  const named = troubled.slice(0, 3).map((rank) => {
    const at = typeof rank.last_step === "number" ? " at step " + formatStep(rank.last_step) : "";
    const verb = rank.state === "lost" ? " was lost" : rank.state === "capture_stopped" ? "'s capture stopped" : " is " + stateWords(rank.state);
    return "rank " + rank.rank + verb + at;
  });
  if (troubled.length > 3) named.push(plural(troubled.length - 3, "more", "more"));
  return named;
}

// How many ranks are live and how many finished: "7 of 8 ranks finished", "All 2 ranks are live".
function countWords(ranks) {
  const total = ranks.length;
  const live = ranks.filter((rank) => LIVE_STATES.includes(rank.state)).length;
  const finished = ranks.filter((rank) => rank.state === "finished").length;
  const parts = [];
  if (finished === total) parts.push(total === 1 ? "Its one rank finished" : "All " + formatStep(total) + " ranks finished");
  else if (live === total) parts.push(total === 1 ? "Its one rank is live" : "All " + formatStep(total) + " ranks are live");
  else {
    if (live > 0) parts.push(formatStep(live) + " of " + plural(total, "rank", "ranks") + (live === 1 ? " is live" : " are live"));
    if (finished > 0) parts.push(live > 0 ? formatStep(finished) + " finished" : formatStep(finished) + " of " + plural(total, "rank", "ranks") + " finished");
  }
  return parts.join(", ");
}

// The verdict's lead when the server's liveness says something went wrong (the job stalled, or a rank is lost, silent
// or unresponsive), in the ranks view's words: "Stalled at step 29: rank 3 was lost at step 17; 7 of 8 ranks
// finished." Null when it says nothing is wrong.
export function livenessLead(status, ranks) {
  const incidents = status && Array.isArray(status.incidents) ? status.incidents : [];
  const stall = incidents.find((incident) => incident && incident.kind === "job_stalled");
  const stalled = Boolean(stall) || (status && status.summary === "stalled");
  const named = troubleWords(ranks || [], STOPPED_STATES);
  if (!stalled && !named.length) return null;
  const steps = (ranks || []).map((rank) => rank.last_step).filter((step) => typeof step === "number");
  const step = stall && typeof stall.step === "number" ? stall.step : steps.length ? Math.max(...steps) : null;
  const body = [joinWords(named), countWords(ranks || [])].filter(Boolean).join("; ");
  if (!stalled) return capital(body) + ".";
  return "Stalled" + (step === null ? "" : " at step " + formatStep(step)) + (body ? ": " + lowerFirst(body) : "") + ".";
}

function lowerFirst(text) {
  return /^(All|Its) /.test(text) ? text.charAt(0).toLowerCase() + text.slice(1) : text;
}

// The sentence at the top of the ranks view, from the status's ranks (or the run's, which carry the same states).
export function ranksSentence(ranks) {
  const total = ranks.length;
  if (total === 0) return "No rank of this run has been seen yet.";
  const count = (states) => ranks.filter((rank) => states.includes(rank.state)).length;
  const live = count(LIVE_STATES);
  const finished = count(["finished"]);
  const parts = [];
  if (finished === total) parts.push(total === 1 ? "Its one rank finished" : "All " + formatStep(total) + " ranks finished");
  else if (live === total) parts.push(total === 1 ? "Its one rank is live" : "All " + formatStep(total) + " ranks are live");
  else {
    if (live > 0) parts.push(formatStep(live) + " of " + plural(total, "rank", "ranks") + (live === 1 ? " is live" : " are live"));
    if (finished > 0) parts.push((live > 0 ? "" : formatStep(finished) + " of " + plural(total, "rank", "ranks") + " ") +
      (live > 0 ? formatStep(finished) + " finished" : "finished"));
  }
  const troubled = ranks.filter((rank) => ATTENTION_STATES.includes(rank.state));
  const named = troubled.slice(0, 3).map((rank) => {
    const at = typeof rank.last_step === "number" ? " at step " + formatStep(rank.last_step) : "";
    const verb = rank.state === "lost" ? " was lost" : rank.state === "capture_stopped" ? "'s capture stopped" : " is " + stateWords(rank.state);
    return "rank " + rank.rank + verb + at;
  });
  if (troubled.length > 3) named.push(plural(troubled.length - 3, "more", "more"));
  const others = total - live - finished - troubled.length;
  if (others > 0 && parts.length === 0 && named.length === 0) parts.push(plural(others, "rank is", "ranks are") + " in no state the server names");
  let sentence = parts.join(", ");
  if (named.length) sentence = sentence ? sentence + "; " + joinWords(named) : capital(joinWords(named));
  return sentence + ".";
}
