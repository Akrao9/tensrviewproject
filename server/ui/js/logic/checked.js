// What was checked: the run's kinds as fired, checked and clear, and not checked, the shapes of those parts and the
// standing of the clear part.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js, kinds.js and reports.js, and must import no module listed after it in logic.js.

import { formatStep, plural, rankList } from "./words.js";
import { CLASSES, classOf } from "./kinds.js";
import { hasCurrentReport, judgedThrough, omittedWords, unreportedRanks } from "./reports.js";

// --- what was checked -----------------------------------------------------------------------------------------

// The shapes of "What was checked": fired takes the worst class fired (an outline with none), clear the check, not
// checked the hatch.
export function checkedShapes(fired) {
  return { fired: CLASSES.find((cls) => fired.some((entry) => entry.cls === cls)) || "unknown", clear: "clear", off: "not_checked" };
}

// The "checked and clear" part of the run view: a filled bar part and the check only when every rank has a current
// report that reaches every stored step, no rank is left out of the summary, every report was read and the view is
// not last known. Otherwise the part is an outline (fill "fill-none", mark "unknown") and its legend and heading say
// over which steps, or on how many ranks' reports, the kinds were found clear.
export function clearStanding(options) {
  const ranks = options.ranks || [];
  const first = typeof options.first === "number" ? options.first : 0;
  const last = typeof options.last === "number" ? options.last : first;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const reading = options.reading || null;
  const reported = ranks.filter(hasCurrentReport).length;
  const unreported = unreportedRanks(ranks);
  const judged = judgedThrough(ranks, last, first);
  const failed = reading && Array.isArray(reading.failed) ? reading.failed : [];
  let qualifier = "";
  if (!reported) qualifier = ", but no rank has a current report";
  else if (unreported.length) {
    qualifier = " on " + formatStep(reported) + " of " + plural(ranks.length, "rank's report", "ranks' reports") + "; " + rankList(unreported) + " " +
      (unreported.length === 1 ? "has" : "have") + " no current report";
  } else if (omitted) qualifier = " on the " + plural(ranks.length, "rank", "ranks") + " read; " + omittedWords(omitted);
  else if (reading && reading.total > 0 && (reading.pending > 0 || failed.length)) {
    qualifier = " on " + formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") +
      (reading.pending > 0 ? " read so far" : " read; " + (failed.length === 1 ? "the report of " : "the reports of ") + rankList(failed) + " could not be read");
  } else if (judged === null) qualifier = " over no known step";
  else if (judged < last) qualifier = " through step " + formatStep(judged) + "; steps " + formatStep(judged + 1) + " to " + formatStep(last) + " not judged yet";
  const whole = qualifier === "" && !options.stale;
  const count = typeof options.count === "number" ? options.count : 0;
  return {
    whole,
    fill: whole ? "fill-clear" : "fill-none",
    mark: whole ? "clear" : "unknown",
    legend: count + " checked and clear" + qualifier,
    heading: "Checked and clear" + qualifier,
  };
}

const VALUE_WORDS = {
  not_configured: "not configured",
  unavailable: "unavailable",
  insufficient: "not enough records yet",
};

function reasonOf(entry) {
  if (!entry || typeof entry !== "object") return "";
  for (const key of ["reason", "why", "detail"]) if (typeof entry[key] === "string" && entry[key]) return entry[key];
  if (typeof entry.needs === "string" && entry.needs) return "needs " + entry.needs;
  return "";
}

// The run's kinds in three parts, from each rank's report: fired (a kind with an incident), checked and clear (a kind
// every report checked and none fired), and not checked (any other kind a report names), each with why in the
// report's words and the ranks it holds for when not all of them.
export function checkedParts(reports, incidents) {
  const firedKinds = new Map();
  for (const incident of incidents) if (!firedKinds.has(incident.kind)) firedKinds.set(incident.kind, classOf(incident));
  const kinds = new Map();
  const note = (kind, rank, value, reason) => {
    if (!kinds.has(kind)) kinds.set(kind, { kind, values: new Map() });
    const entry = kinds.get(kind);
    if (!entry.values.has(rank) || value !== "checked") entry.values.set(rank, { value, reason });
  };
  reports.forEach((report, at) => {
    if (!report || typeof report !== "object") return;
    const rank = typeof report.rank === "number" ? report.rank : at;
    const checks = report.kind_checks && typeof report.kind_checks === "object" ? report.kind_checks : {};
    for (const [kind, check] of Object.entries(checks)) {
      const value = check && typeof check.value === "string" ? check.value : "unknown";
      note(kind, rank, value, value === "checked" ? "" : reasonOf(check));
    }
    for (const entry of Array.isArray(report.not_checked) ? report.not_checked : []) {
      for (const kind of Array.isArray(entry && entry.kinds) ? entry.kinds : []) note(kind, rank, "not_checked", reasonOf(entry));
    }
  });
  for (const kind of firedKinds.keys()) if (!kinds.has(kind)) kinds.set(kind, { kind, values: new Map() });
  const fired = [];
  const clear = [];
  const notChecked = [];
  const ranksSeen = reports.filter(Boolean).length;
  for (const { kind, values } of kinds.values()) {
    if (firedKinds.has(kind)) {
      fired.push({ kind, cls: firedKinds.get(kind) });
      continue;
    }
    const off = [...values.entries()].filter(([, entry]) => entry.value !== "checked");
    if (off.length === 0) {
      clear.push(kind);
      continue;
    }
    const reasons = [...new Set(off.map(([, entry]) => entry.reason || VALUE_WORDS[entry.value] || entry.value.replace(/_/g, " ")))];
    const ranks = off.map(([rank]) => rank).sort((a, b) => a - b);
    notChecked.push({ kind, reason: reasons.join("; "), value: off[0][1].value, ranks: ranks.length < ranksSeen ? ranks : null });
  }
  const byName = (a, b) => (a.kind || a).localeCompare(b.kind || b);
  return { fired: fired.sort(byName), clear: clear.sort(byName), notChecked: notChecked.sort(byName) };
}

// The kinds not checked, one group a reason, the largest group first (then by reason): each group's reason and its
// kinds, each kind with the ranks it holds for when not all of them.
export function groupNotChecked(notChecked) {
  const groups = new Map();
  for (const entry of notChecked) {
    const reason = entry.reason || "not checked";
    if (!groups.has(reason)) groups.set(reason, { reason, kinds: [] });
    groups.get(reason).kinds.push({ kind: entry.kind, ranks: entry.ranks || null });
  }
  return [...groups.values()]
    .map((group) => Object.assign(group, { kinds: group.kinds.sort((a, b) => a.kind.localeCompare(b.kind)) }))
    .sort((a, b) => b.kinds.length - a.kinds.length || a.reason.localeCompare(b.reason));
}
