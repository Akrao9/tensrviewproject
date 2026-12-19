import { formatStep, plural, rankList } from "./words.js";
import { CLASSES, classOf } from "./kinds.js";
import { earlierOf, hasCurrentReport, judgedThrough, omittedWords, unreportedRanks, withEarlier } from "./reports.js";

export function checkedShapes(fired) {
  return { fired: CLASSES.find((cls) => fired.some((entry) => entry.cls === cls)) || "unknown", clear: "clear", off: "not_checked" };
}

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
  else if (reading && reading.total > 0 && (reading.pending > 0 || failed.length || earlierOf(reading).length)) {
    qualifier = withEarlier(" on " + formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") +
      (reading.pending > 0 || !failed.length ? " read so far" : " read; " + (failed.length === 1 ? "the report of " : "the reports of ") + rankList(failed) + " could not be read"), reading);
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
  partial: "not judged whole",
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

const PARTIAL_KEYS = [
  ["modules_not_judged", "layers", "modules"],
  ["parameters_not_judged", "gradients", "parameters"],
  ["routers_not_judged", "starve_traffic", "routers"],
  ["reasons_not_judged", "data_hash", null],
];

const PARTIAL_SOURCE_OF_KIND = {
  moe_imbalance: { routers_not_judged: "imbalance_traffic" },
  attention_collapse: { modules_not_judged: "attention_not_read" },
  attention_uniform: { modules_not_judged: "attention_not_read" },
  attention_logit_growth: { modules_not_judged: "attention_not_read" },
};

const NOT_READ_AT_SOME_PROBE = { modules_not_judged: "not read at one probe or more" };

const PARTIAL_WORDS_OF_KIND = {
  attention_collapse: NOT_READ_AT_SOME_PROBE,
  attention_uniform: NOT_READ_AT_SOME_PROBE,
  attention_logit_growth: NOT_READ_AT_SOME_PROBE,
};

export function partialReason(check, notChecked, kind) {
  if (!check || typeof check !== "object") return "";
  for (const [key, shared, noun] of PARTIAL_KEYS) {
    const names = Array.isArray(check[key]) ? check[key].filter((name) => typeof name === "string" && name) : [];
    if (!names.length) continue;
    const own = Object.prototype.hasOwnProperty.call(PARTIAL_SOURCE_OF_KIND, kind) ? PARTIAL_SOURCE_OF_KIND[kind] : null;
    const from = own && own[key] ? own[key] : shared;
    const entry = (Array.isArray(notChecked) ? notChecked : []).find((item) => item && item.check === from && reasonOf(item));
    const said = Object.prototype.hasOwnProperty.call(PARTIAL_WORDS_OF_KIND, kind) ? PARTIAL_WORDS_OF_KIND[kind][key] : null;
    const what = noun ? noun + " " + names.join(", ") + " " + (said || "not judged") : names.join(", ") + " not looked for";
    return "not judged whole (" + what + ")" + (entry ? ": " + reasonOf(entry) : "");
  }
  return "";
}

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
      const part = value === "checked" ? partialReason(check, report.not_checked, kind) : "";
      if (part) note(kind, rank, "partial", part);
      else note(kind, rank, value, value === "checked" ? "" : reasonOf(check));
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
