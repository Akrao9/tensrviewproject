// The page's logic that can be wrong, as pure functions: no DOM, no fetch, no clock read here (the time is passed in).
// server/tests/page/logic.test.mjs holds them; the views only draw what these return.
//
// It gives every name the page's other modules and the tests import from it. The names of the modules under logic/ are
// given from here, one module a concern, each listed after every module it imports; the names those modules share
// among themselves only are not given here.

export { ago, formatNumber, formatStep, joinWords, plural, stepText } from "./logic/words.js";
export {
  CLASS_HEADINGS, CLASS_WORDS, CLASSES, classOf, classWords, countsByClass, fieldLabel, KIND_CLASS, KIND_WORDS,
  kindWords, PROVEN_LABELS, provenLabel, recordLabel,
} from "./logic/kinds.js";
export { parseRoute, routeHash } from "./logic/routes.js";
export { storeLabel, themeButton } from "./logic/top-bar.js";
export {
  isLive, LIVE_STATES, livenessLead, rankColumns, rankMark, rankNotes, ranksSentence, STATE_WORDS, stateWords,
} from "./logic/ranks.js";
export {
  capSentence, findIncident, incidentKey, incidentKeys, incidentSentence, incidentSpan, LIVENESS_KINDS, locate,
  locationText, mergeIncidents, rankText, rerunCommand, SENTENCE_CAP, stoppedRanks,
} from "./logic/incidents.js";
export { bandDrawn, seriesFor, seriesQuery, tickLabels } from "./logic/series.js";
export {
  earlierReports, firstStepRank, hasCurrentReport, joinRanks, judgedThrough, judgeHint, readingSentence, readingWhy,
  reportsReadNote, unreportedRanks,
} from "./logic/reports.js";
export {
  niceTicks, notchLabel, notchMarks, notchWords, resumeCaption, resumeNotches, ribbonCaptionText, ribbonJudged,
  ribbonLayout,
} from "./logic/ribbon.js";
export {
  incidentsNote, judgedFact, NOT_YET_TAKEN, runStanding, serverLines, serverStateSentence, verdictLines,
  verdictSentence,
} from "./logic/verdict.js";
export { checkedParts, checkedShapes, clearStanding, groupNotChecked } from "./logic/checked.js";
export {
  captionLastKnown, freshnessWords, isLastKnownText, lastKnown, lastKnownAge, retimeLastKnown, retryDelay, troubleText,
} from "./logic/freshness.js";
export { rowView, runsCounts, runsReadNote, runsSentence, sortRuns } from "./logic/runs.js";
export { HEATMAP_CLIP, HEATMAP_SCALE, heatmapColour } from "./logic/heatmap-colour.js";
export {
  canvasPoint, HEATMAP_FEATURED, HEATMAP_ROW_PIXELS, heatmapCellAt, heatmapFeatured, heatmapGeometry, heatmapMarks,
  heatmapPaintColumns, heatmapPaintRows, heatmapRowAt, heatmapRowLabels, heatmapRows,
} from "./logic/heatmap-layout.js";

import { finite, formatStep, joinWords, plural, stepText, trimZeros } from "./logic/words.js";
import { HEATMAP_CLIP, heatmapColour } from "./logic/heatmap-colour.js";
import { heatmapFeatured, rankedOf } from "./logic/heatmap-layout.js";

// --- a router's tokens per expert, drawn as a heatmap ---------------------------------------------------------

function expertNumbers(list) {
  return Array.isArray(list) ? list.filter((n) => Number.isInteger(n) && n >= 1) : [];
}

function sortedUnique(numbers) {
  return [...new Set(numbers)].sort((a, b) => a - b);
}

// The router whose counts show an incident, with the experts it names (numbered from 1, as the report numbers them),
// a note, or {none} with why no router can be read; null for a kind that has no router.
export function routerFor(incident) {
  const kind = incident && incident.kind;
  if (kind === "moe_imbalance") {
    if (typeof incident.router !== "string" || !incident.router) return { none: "The report names no router, so no router's counts can be read." };
    const overloaded = expertNumbers(incident.overloaded);
    const dead = sortedUnique(expertNumbers(incident.dead)).filter((e) => !overloaded.includes(e));
    return { router: incident.router, named: sortedUnique([...overloaded, ...dead]), note: null,
      ranked: [...overloaded.map((expert) => ({ expert, why: "overloaded" })), ...dead.map((expert) => ({ expert, why: "dead" }))] };
  }
  if (kind === "starved_experts") {
    const entries = Array.isArray(incident.experts) ? incident.experts.filter((e) => e && typeof e === "object") : [];
    const first = entries.find((e) => typeof e.router === "string" && e.router);
    if (!first) return { none: "The report names no router for its starved experts, so no router's counts can be read." };
    const here = entries.filter((e) => e.router === first.router);
    const elsewhere = entries.length - here.length;
    // The farthest from an even share first: the lowest share over the window.
    const byShare = here.filter((e) => Number.isInteger(e.expert) && e.expert >= 1)
      .sort((a, b) => (finite(a.window_share) ? a.window_share : 1) - (finite(b.window_share) ? b.window_share : 1) || a.expert - b.expert);
    const seen = new Set();
    const ranked = byShare.filter((e) => !seen.has(e.expert) && seen.add(e.expert)).map((e) => ({ expert: e.expert, why: "starved" }));
    return { router: first.router, named: sortedUnique(expertNumbers(here.map((e) => e.expert))), ranked,
      note: elsewhere ? plural(elsewhere, "starved expert", "starved experts") + " of other routers or of no named router are not drawn here; the record below lists them." : null };
  }
  if (kind === "routing_entropy_collapse") {
    if (typeof incident.router !== "string" || !incident.router) return { none: "The report names no router, so no router's counts can be read." };
    return { router: incident.router, named: [], ranked: [],
      note: "The heatmap shows how the router spread its tokens over its experts; the rule reads each token's routing entropy, the series below." };
  }
  return null;
}

// The heatmap's heading, its label for screen readers, and the line under it before the pointer is on a cell.
export function heatmapTitle(router) {
  return "Tokens per expert of " + router;
}

// The label says what a row is as the legend and the summary say it: `layout` is heatmapRows' (or heatmapGeometry's);
// without one it says nothing of the rows.
export function heatmapLabel(router, range, layout) {
  let rows = "";
  if (layout && layout.banded && layout.band > 1) {
    const featured = Array.isArray(layout.featured) ? layout.featured : [];
    rows = ", with more experts than rows: " + heatmapBandWords(layout.band) + "; " + (!featured.length ? "no expert has a row of its own"
      : featured.length === 1 ? "expert " + formatStep(featured[0]) + " has a row of its own"
        : "experts " + joinWords(featured.map(formatStep)) + " have rows of their own");
  } else if (layout) {
    rows = ", one row an expert";
  }
  return "Heatmap of the tokens each expert of router " + router + " took over " + stepText(range.first, range.last) + rows +
    "; the text below it says what it shows.";
}

// What a row is when rows are bands of `band` experts, in the same words in the legend, the summary and the label.
export function heatmapBandWords(band) {
  return "a row is a band of up to " + plural(band, "expert", "experts");
}

export const HEATMAP_HINT = "Point at a cell to read its shares.";

// The query string of a router read: the router, the step range (to_step exclusive) and the most columns.
export function routerQuery(router, range) {
  const pairs = [["name", router]];
  if (range && finite(range.from)) pairs.push(["from_step", String(Math.floor(range.from))]);
  if (range && finite(range.to)) pairs.push(["to_step", String(Math.ceil(range.to))]);
  pairs.push(["points", String(Math.max(5, Math.min(2000, Math.round(range && range.points ? range.points : 500))))]);
  return pairs.map(([key, value]) => encodeURIComponent(key) + "=" + encodeURIComponent(value)).join("&");
}

// What a cell shows. A column holds each expert's lowest and highest share of one step's tokens: the cell shows the
// one farther from an even share (1 / experts) on a log scale, so one starved or dominant step of a wide column is not
// averaged away; a share of 0 is the farthest of all (a step on which the expert took no token). `value` is that
// distance as -1 (8 times less or none) to 1 (8 times more). A row that is a band of experts (`expert` to `last`)
// keeps the band's lowest and highest share, as a column keeps its steps'. Where the lowest is at most half an even
// share and the highest at least twice one, both are drawn (`split`: the upper half fewer, the lower half more). A
// column with no step of the router is "absent", one whose steps routed no token "idle".
export function heatmapCell(column, expert, experts, last) {
  if (!column) return { state: "absent" };
  if (!Array.isArray(column.low) || !Array.isArray(column.high)) return { state: "idle" };
  let low = null;
  let high = null;
  for (let at = expert; at <= (last === undefined ? expert : last); at += 1) {
    const a = column.low[at];
    const b = column.high[at];
    if (!finite(a) || !finite(b)) continue;
    low = low === null ? a : Math.min(low, a);
    high = high === null ? b : Math.max(high, b);
  }
  if (low === null || !(experts > 0)) return { state: "absent" };
  const even = 1 / experts;
  const down = low > 0 ? Math.log2(low / even) : -Infinity;
  const up = high > 0 ? Math.log2(high / even) : -Infinity;
  const far = Math.abs(down) >= Math.abs(up) ? down : up;
  const scale = (distance) => Math.max(-1, Math.min(1, distance / HEATMAP_CLIP));
  const split = down <= -1 && up >= 1 ? { fewer: scale(down), more: scale(up) } : null;
  return { state: "read", value: scale(far), zero: far === -Infinity, low, high, split };
}

// How a cell with no share is drawn, so that neither reads as a colour of the scale: a column that routed no token
// hatched, one with no counts stored dotted.
export const HEATMAP_EMPTY = { idle: "hatch", absent: "dots" };

// The legend's swatches, fewest tokens first: each a colour (or a kind of empty cell) and its words; then a split
// cell, and when rows are bands (`band` experts or more a row, heatmapGeometry), what a row is.
export function heatmapLegend(dark, band, marked) {
  const at = (value) => heatmapColour(value, dark);
  const rows = band > 1 ? [{ band, label: heatmapBandWords(band) + ", its cell the band's lowest and highest share; " +
    "an expert shown on its own row is labelled" }] : [];
  if (marked) rows.push({ tick: true, label: "a mark at the left: the row holds an expert the report names that has no row of its own" });
  return [
    { colour: at(-1), label: "none on a step, or 8 times less than an even share" },
    { colour: at(-2 / 3), label: "4 times less" },
    { colour: at(-1 / 3), label: "2 times less" },
    { colour: at(0), label: "an even share" },
    { colour: at(1 / 3), label: "2 times more" },
    { colour: at(2 / 3), label: "4 times more" },
    { colour: at(1), label: "8 times more or above" },
    { empty: "idle", label: "no token routed in the column" },
    { empty: "absent", label: "no counts stored" },
    { split: { fewer: at(-1), more: at(1) }, label: "half an even share or less on one step and twice or more on another: upper half fewer, lower half more" },
    ...rows,
  ];
}

// A share of tokens in words, never rounded to 0 when it is not 0.
export function shareText(share) {
  if (!finite(share)) return "unknown";
  if (share === 0) return "0%";
  const percent = share * 100;
  if (percent < 0.1) return "under 0.1%";
  return trimZeros(percent.toPrecision(percent >= 10 ? 3 : 2)) + "%";
}

function columnSteps(matrix, at) {
  const first = matrix.from_step + at * matrix.width;
  return { first, last: Math.min(first + matrix.width, matrix.to_step) - 1 };
}

// Each expert's lowest and highest share over the columns read, with the column where it was found (the first).
function expertExtremes(matrix, expert) {
  let low = null;
  let high = null;
  const columns = Array.isArray(matrix.columns) ? matrix.columns : [];
  columns.forEach((column, at) => {
    if (!column || !Array.isArray(column.low) || !Array.isArray(column.high)) return;
    const a = column.low[expert];
    const b = column.high[expert];
    if (finite(a) && (low === null || a < low.share)) low = { share: a, at };
    if (finite(b) && (high === null || b > high.share)) high = { share: b, at };
  });
  return { low, high };
}

// The text beside the heatmap, for every reader and for screen readers: what it covers, how a cell is chosen, the
// named experts' lowest and highest shares, the most starved and most loaded expert, and what is not drawn.
export function heatmapSummary(matrix, spec, layout) {
  const router = spec.router;
  if (!matrix || !finite(matrix.experts) || !Array.isArray(matrix.columns)) {
    const byLayer = /^layer-\d+$/.test(router);
    return ["The store holds no counts of router " + router + " in these steps on this rank" +
      (byLayer ? "; the report names it by its layer's place, which is not a name the capture stores." : ".")];
  }
  const experts = matrix.experts;
  const shape = layout && typeof layout === "object" ? layout : { band: finite(layout) ? layout : 1, banded: finite(layout) && layout > 1 };
  const featured = Array.isArray(shape.featured) ? shape.featured : heatmapFeatured(spec, experts);
  const lines = [];
  const columns = matrix.columns.length;
  lines.push("Router " + router + ": " + plural(experts, "expert", "experts") + " over " + stepText(matrix.from_step, matrix.to_step - 1) + ", in " +
    (matrix.width > 1 ? plural(columns, "column", "columns") + " of " + plural(matrix.width, "step", "steps") +
      " each. A cell shows the step farthest from an even share in its column, so one starved or dominant step is not averaged away."
      : plural(columns, "column", "columns") + ", one a step."));
  lines.push("An even share is " + shareText(1 / experts) + " of a step's tokens.");
  if (shape.banded && shape.band > 1) {
    lines.push("There are more experts than rows: " + heatmapBandWords(shape.band) +
      ", whose cell keeps the band's lowest and highest share; each expert shown on its own row is labelled.");
  }
  const say = (expert, why) => {
    const { low, high } = expertExtremes(matrix, expert - 1);
    if (!low || !high) return "Expert " + expert + (why ? " (" + why + ")" : "") + " has no share in these steps.";
    const lowAt = columnSteps(matrix, low.at);
    const highAt = columnSteps(matrix, high.at);
    return "Expert " + expert + (why ? " (" + why + ")" : "") + ": " + (low.share === 0 ? "no token on a step" : "lowest " + shareText(low.share)) +
      ", first in " + stepText(lowAt.first, lowAt.last) + "; highest " + shareText(high.share) + ", first in " + stepText(highAt.first, highAt.last) + ".";
  };
  // The experts the report names, by what it says of them: how many are on rows of their own, and how many only
  // inside the rows marked at the left; the featured ones by name, in the report's order.
  const ranked = rankedOf(spec).filter((e) => e.expert >= 1 && e.expert <= experts);
  const roles = [];
  for (const entry of ranked) if (!roles.includes(entry.why)) roles.push(entry.why);
  const ROLE = { overloaded: ["overloaded expert", "overloaded experts"], dead: ["dead expert", "dead experts"],
    starved: ["starved expert", "starved experts"], named: ["expert named by the report", "experts named by the report"] };
  const where = shape.banded ? "inside the bands marked at the left" : "on rows marked at the left, unlabelled";
  for (const role of roles) {
    const of = ranked.filter((e) => e.why === role);
    const shown = of.filter((e) => featured.includes(e.expert)).length;
    const words = ROLE[role] || ROLE.named;
    const parts = [];
    if (shown) parts.push(formatStep(shown) + " shown on " + (shown === 1 ? "its own row" : "their own rows"));
    if (of.length - shown) parts.push(formatStep(of.length - shown) + " " + where);
    lines.push(plural(of.length, words[0], words[1]) + ": " + parts.join(", ") + ".");
  }
  const whyOf = new Map(ranked.map((e) => [e.expert, e.why]));
  for (const expert of featured) lines.push(say(expert, whyOf.get(expert) === "named" || !whyOf.has(expert) ? "named by the report" : whyOf.get(expert)));
  const outside = (spec.named || []).filter((n) => n > experts);
  if (outside.length) lines.push("The report names " + plural(outside.length, "expert", "experts") + " past the " + formatStep(experts) + " these counts hold: " + outside.slice(0, 8).join(", ") + (outside.length > 8 ? " and more" : "") + ".");
  const named = ranked.map((e) => e.expert);
  let fewest = null;
  let most = null;
  for (let expert = 1; expert <= experts; expert += 1) {
    const { low, high } = expertExtremes(matrix, expert - 1);
    if (low && (fewest === null || low.share < fewest.share)) fewest = { expert, share: low.share };
    if (high && (most === null || high.share > most.share)) most = { expert, share: high.share };
  }
  if (fewest && !named.includes(fewest.expert)) lines.push("Fewest tokens: " + say(fewest.expert, null));
  if (most && most.expert !== (fewest && fewest.expert) && !named.includes(most.expert)) lines.push("Most tokens: " + say(most.expert, null));
  let none = 0;
  let over = 0;
  let both = 0;
  for (let expert = 1; expert <= experts; expert += 1) {
    const { low, high } = expertExtremes(matrix, expert - 1);
    if (low && low.share === 0) none += 1;
    if (high && high.share > 4 / experts) over += 1;
    if (matrix.columns.some((column) => { const cell = heatmapCell(column, expert - 1, experts); return cell.state === "read" && cell.split; })) both += 1;
  }
  lines.push(plural(none, "expert", "experts") + " took no token on some step; " + plural(over, "expert", "experts") +
    " took more than 4 times an even share on some step.");
  if (both) {
    lines.push(plural(both, "expert", "experts") + " took half an even share or less on one step and twice or more on another of the same column" +
      " (drawn split: the upper half fewer, the lower half more).");
  }
  const absent = matrix.columns.filter((c) => !c).length;
  const idle = matrix.columns.filter((c) => c && (!Array.isArray(c.low) || !Array.isArray(c.high))).length;
  if (absent) lines.push(plural(absent, "column holds", "columns hold") + " no step of this router.");
  if (idle) lines.push(plural(idle, "column", "columns") + " routed no token.");
  if (matrix.left_out > 0) {
    lines.push(plural(matrix.left_out, "step's counts", "steps' counts") + " could not be drawn (another number of experts, or a count that is null or negative), the first at step " +
      formatStep(matrix.first_left_out) + ".");
  }
  if (spec.note) lines.push(spec.note);
  return lines;
}

// The words for the cell under the pointer: an expert's, or a band's (experts `expert` to `last`, from 0).
export function heatmapCellText(matrix, at, expert, last, holds) {
  const through = last === undefined ? expert : last;
  const held = holds > 0 ? " It holds " + plural(holds, "expert", "experts") + " the report names." : "";
  const column = matrix.columns[at];
  const steps = columnSteps(matrix, at);
  const who = through > expert ? "Experts " + (expert + 1) + " to " + (through + 1) : "Expert " + (expert + 1);
  const head = who + ", " + stepText(steps.first, steps.last) + ": ";
  const cell = heatmapCell(column, expert, matrix.experts, through);
  if (cell.state === "absent") return head + "no counts stored.";
  if (cell.state === "idle") return head + "no token routed.";
  const both = cell.split ? "; half an even share or less on one step and twice or more on another" : "";
  if (through > expert) {
    return head + "the lowest share of one of them " + shareText(cell.low) + " and the highest " + shareText(cell.high) + " of a step's tokens" + both +
      " (an even share is " + shareText(1 / matrix.experts) + ")." + held;
  }
  const total = column.tokens.reduce((sum, value) => sum + value, 0);
  const over = total > 0 ? "; " + shareText(column.tokens[expert] / total) + " over the column" : "";
  return head + (column.steps > 1 ? "lowest " + shareText(cell.low) + " and highest " + shareText(cell.high) + " of a step's tokens" + over + both
    : shareText(cell.low) + " of the step's tokens") + " (an even share is " + shareText(1 / matrix.experts) + ")." + held;
}
