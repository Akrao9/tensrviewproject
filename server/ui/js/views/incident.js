// An incident: its class in words, its sentence, its steps, rank and what it names; the ribbon with its span
// emphasised; the series that carries its evidence on the same x extent, zoomed by selecting a range (read again
// with from_step and to_step); the scalars logged at its step; its fields, and the raw record on request.

import { apiPath, read } from "../api.js";
import { command, h, on } from "../dom.js";
import {
  bandDrawn, CLASS_HEADINGS, classOf, fieldLabel, findIncident, incidentKeys, lastKnown, recordLabel, ribbonJudged, formatNumber, formatStep, incidentSentence, incidentSpan, isLive, locate,
  locationText, plural, provenLabel, rankText, routeHash, routerFor, seriesFor, seriesQuery, stepText, rerunCommand,
} from "../logic.js";
import { drawChart } from "../chart.js";
import { routerHeatmap } from "../heatmap.js";
import { drawRibbon } from "../ribbon.js";
import { loadRun } from "../run-data.js";
import { breakable, capital, drawFreshness, failed, freshness, loading, markLastKnown, markShape, unchanged } from "./common.js";
import { ribbonCaption, signature } from "./run.js";

const LIST_CAP = 20;
// What the page holds while one incident is shown (one owner, released when the route changes): the zoom and the open
// folds a reader set, the chart drawn, a count of the series reads (an answer to an older read is dropped) and the
// redraw a change of theme calls.
let mount = null;

function mountFor(key, ctx) {
  if (mount && mount.key === key && mount.ctx === ctx) return mount;
  release(mount);
  const own = { key, ctx, zoom: null, open: new Set(), plot: null, seq: 0, redraw: null };
  const onTheme = () => {
    if (own.redraw) own.redraw();
  };
  window.addEventListener("tensorquill-theme", onTheme);
  ctx.onTeardown(() => {
    window.removeEventListener("tensorquill-theme", onTheme);
    release(own);
    if (mount === own) mount = null;
  });
  mount = own;
  return own;
}

// Every read of the series in flight is dropped and the chart let go of (uPlot's own listeners removed).
function release(own) {
  if (!own) return;
  own.seq += 1;
  own.redraw = null;
  dropPlot(own);
  if (own.heat) {
    own.heat.release();
    own.heat = null;
  }
}

function dropPlot(own) {
  if (own && own.plot) {
    own.plot.stopObserving();
    own.plot.destroy();
    own.plot = null;
  }
}

export async function render(target, route, ctx, again) {
  const kept = mountFor(route.key, ctx);
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, href: routeHash({ view: "run", run: route.run }), title: route.run },
    { text: "Incident" }]);
  if (!again && !target.childElementCount) loading(target, "Reading the incident of run " + route.run + " ...");
  let data;
  try {
    data = await loadRun(route.run, { reports: false });
  } catch (error) {
    if (ctx.current() && !again) failed(target, "Run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const live = isLive(data.summary.state);
  const seen = unchanged(target, "incident/" + route.run + "/" + route.key, signature(data));
  if (again && seen) {
    ctx.read(live);
    return;
  }
  // The incident is found by its identity, never by its place in the list: when no incident has it now (its report
  // changed), the page says so and shows no other.
  const index = findIncident(data.incidents, route.key);
  const incident = index >= 0 ? data.incidents[index] : null;
  release(kept);
  if (!incident) {
    target.replaceChildren(freshness(data.summary.state, live),
      h("h1", { class: "headline" }, "No incident of this run has this identity now."),
      h("p", { class: "prose soft" }, "It was ", h("span", { class: "code" }, breakable(route.key)),
        ". The run's reports may have changed since this address was made; this page shows no other incident in its place."),
      h("p", { class: "prose" }, h("a", { href: routeHash({ view: "run", run: route.run }) }, "The run's incidents (" + plural(data.incidents.length, "incident", "incidents") + ")")));
    ctx.read(live);
    return;
  }
  const cls = classOf(incident);
  const span = incidentSpan(incident);
  const where = locate(incident);
  const rank = typeof incident.rank === "number" ? incident.rank : firstRank(incident, data);
  let spec = seriesFor(incident);
  const view = [
    freshness(data.summary.state, live),
    kicker(incident, cls, lastKnown(null, 0)),
    h("h1", { class: "headline" }, breakable(incidentSentence(incident))),
    h("p", { class: "incident-meta" },
      h("span", null, capital(stepText(span.first, span.last))),
      rankText(incident) ? h("span", null, capital(rankText(incident))) : null,
      where ? h("span", { class: "code" }, breakable(locationText(where))) : null),
    h("div", { class: "ribbon-wrap" }, h("div", { class: "ribbon-holder" }), h("p", { class: "ribbon-caption", "aria-live": "polite" })),
  ];
  // A router's kinds: its tokens per expert as a heatmap above the series (heatmap.js), or why no router can be read.
  const router = routerFor(incident);
  const heatPart = router ? h("section", { class: "chart-part heatmap-part", "aria-label": "The router's experts" }) : null;
  if (router && router.none) heatPart.append(h("p", { class: "no-series" }, router.none));
  if (heatPart) view.push(heatPart);
  const chartPart = h("section", { class: "chart-part", "aria-label": "The series" });
  view.push(chartPart);
  view.push(rerunPart(route.run, rank, incident, span));
  view.push(atStep(incident));
  view.push(fieldsPart(incident));
  target.replaceChildren(...view);
  const caption = ribbonCaption(target, data, lastKnown(null, 0));
  lastDrawn = { data };
  const ribbon = (zoom) => drawRibbon(target.querySelector(".ribbon-holder"), {
    run: route.run, first: data.first, last: data.last, judged: ribbonJudged(data),
    incidents: data.incidents, keys: incidentKeys(data.incidents), emphasis: index, caption, zoom });
  ribbon(kept.zoom);
  for (const fold of target.querySelectorAll("details[data-fold]")) {
    if (kept.open.has(fold.getAttribute("data-fold"))) fold.open = true;
    on(fold, "toggle", () => (fold.open ? kept.open.add(fold.getAttribute("data-fold")) : kept.open.delete(fold.getAttribute("data-fold"))));
  }
  // The report calls both totals grad_norm. seriesFor picks the pre-clipping series from the row at the spike.
  const needsGradientRow = incident.kind === "grad_spike" && spec.kind === "grad_norm";
  const stepRow = fillScalars(target, route.run, rank, incident, needsGradientRow);
  if (needsGradientRow) {
    const row = await stepRow;
    if (!ctx.current() || !target.contains(chartPart)) return;
    if (row) spec = seriesFor(incident, row);
  }
  if (router && !router.none) {
    kept.heat = routerHeatmap(heatPart, { run: route.run, rank, spec: router, extent: { first: data.first, last: data.last }, span, cls,
      step: incident.step, ctx });
  }
  await chart(chartPart, { route, data, incident, cls, span, spec, rank, ribbon, ctx, kept });
  ctx.read(live);
}

// The line above the sentence: the class's mark (through the view's logic.lastKnown) and heading, the kind, and the
// label of how the kind's rule has been proven where the incident's report gives it (logic.provenLabel). The label
// says nothing of the run's health, so it is drawn the same when the view is last known.
export function kicker(incident, cls, known) {
  const proven = provenLabel(incident);
  return h("p", { class: "kicker" }, markShape(known, cls, null), h("span", null, CLASS_HEADINGS[cls] + ", "), h("span", { class: "code" }, incident.kind),
    proven ? h("span", { class: "proven-label" }, proven) : null);
}

function firstRank(incident, data) {
  for (const key of ["group", "ranks"]) {
    if (Array.isArray(incident[key]) && typeof incident[key][0] === "number") return incident[key][0];
  }
  return data.ranks.length ? data.ranks[0].rank : 0;
}

async function chart(part, state) {
  const { route, data, incident, cls, span, spec, rank, ribbon, ctx, kept } = state;
  if (spec.none) {
    part.replaceChildren(h("p", { class: "no-series" }, "No series is stored for this kind. ", spec.none));
    if (kept.heat) {
      const heat = kept.heat;
      kept.redraw = () => heat.draw(kept.zoom);
      await heat.draw(kept.zoom);
    }
    return;
  }
  const head = h("div", { class: "chart-head" }, h("h2", { class: "label" }, breakable(spec.label), h("span", { class: "soft small" }, " rank " + rank)));
  const reset = h("button", { type: "button", class: "quiet-button" }, "Reset");
  const holder = h("div", { class: "chart", role: "img" });
  const note = h("p", { class: "chart-note" });
  const table = h("details", { class: "points", "data-fold": "points" }, h("summary", null, "Show the points as a table"));
  part.replaceChildren(head, holder, note, table);
  const drawWith = async (zoom) => {
    const seq = ++kept.seq;
    const heatDrawn = kept.heat ? kept.heat.draw(zoom) : null;
    const range = zoom ? { first: zoom.from, last: zoom.to } : { first: data.first, last: data.last };
    const width = holder.clientWidth || 800;
    const query = seriesQuery(spec, { from: range.first, to: range.last + 1, points: Math.max(50, Math.min(2000, Math.round(width))) });
    let series;
    try {
      series = await read(apiPath("runs", route.run, "ranks", rank, "series") + "?" + query);
    } catch (error) {
      if (seq !== kept.seq || !ctx.current()) return;
      holder.replaceChildren(h("div", { class: "error" }, h("p", null, h("span", { class: "code" }, error.path || "the series"),
        " " + (error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer") + "."),
        error.message ? h("p", { class: "soft" }, error.message) : null));
      return;
    }
    if (seq !== kept.seq || !ctx.current()) return;
    const points = Array.isArray(series.points) ? series.points : [];
    dropPlot(kept);
    if (!points.length) {
      holder.replaceChildren(h("p", { class: "no-series" }, "The store holds no value of this series in " + stepText(range.first, range.last) + " on rank " + rank +
        ": the capture did not record it for this run."));
      note.hidden = true;
      table.hidden = true;
    } else {
      note.hidden = false;
      table.hidden = false;
      kept.plot = drawChart(holder, { points, range, extent: { first: data.first, last: data.last }, span, cls, rule: spec.rule,
        step: incident.step, onZoom: (from, to) => { kept.zoom = { from, to }; ribbon(kept.zoom); drawWith(kept.zoom); } });
    }
    holder.setAttribute("aria-label", spec.label + ", " + plural(points.length, "point", "points") + " over " + stepText(range.first, range.last) + "; the table below gives them.");
    reset.hidden = !zoom;
    if (zoom) head.append(reset);
    note.replaceChildren(...noteWords(series, spec, span, incident, data, zoom));
    pointsTable(table, points);
    await heatDrawn;
  };
  on(reset, "click", () => { kept.zoom = null; ribbon(null); drawWith(null); });
  // The chart's colours are read when it is drawn: a change of theme draws it again (the mount's one listener).
  kept.redraw = () => drawWith(kept.zoom);
  await drawWith(kept.zoom);
}

function noteWords(series, spec, span, incident, data, zoom) {
  const words = [];
  words.push(bandDrawn(span, { first: data.first, last: data.last }) ? "The shaded band is the incident's " + stepText(span.first, span.last) + "; " : "The incident covers most of the run, so no band is drawn; ");
  words.push("the mark at the top is step " + formatStep(incident.step) + ".");
  if (spec.rule) words.push(" The dashed rule is the " + spec.rule.label + " the report gives, " + formatNumber(spec.rule.value) + ".");
  if (series.downsampled) {
    words.push(" " + plural(series.points.length, "point", "points") + " of " + formatStep(series.of) +
      ": each bucket keeps its lowest and highest value, so a spike is not lost.");
  }
  words.push(zoom ? " Showing " + stepText(zoom.from, zoom.to) + "." : " Select a range on the chart to read it closer.");
  return [words.join("")];
}

function pointsTable(details, points) {
  const body = h("tbody", null, points.map((point) =>
    h("tr", null, h("td", { class: "num-cell" }, formatStep(point[0])), h("td", { class: "num-cell" }, formatNumber(point[1])))));
  const table = h("div", { class: "points-table" }, h("table", { class: "plain" },
    h("thead", null, h("tr", null, h("th", { class: "num-cell", scope: "col" }, "Step"), h("th", { class: "num-cell", scope: "col" }, "Value"))), body));
  const summary = details.querySelector("summary");
  details.replaceChildren(summary, table);
}

function atStep(incident) {
  return h("section", { class: "part", "aria-labelledby": "at-step-head" },
    h("h2", { id: "at-step-head" }, "At step " + formatStep(incident.step)),
    h("div", { class: "at-step" }, h("p", { class: "soft" }, "Reading the scalars logged at this step ...")));
}

// The scalars logged at the incident's step (a page of one row), beside each one's median before as the report gives it.
async function fillScalars(target, run, rank, incident, needsGradientRow) {
  const place = target.querySelector(".at-step");
  const reported = incident.scalars && typeof incident.scalars === "object" ? incident.scalars : {};
  let logged = {};
  let failure = null;
  let row = null;
  try {
    const columns = needsGradientRow ? "scalars,clip_grad_norm" : "scalars";
    const page = await read(apiPath("runs", run, "ranks", rank, "rows") + "?columns=" + columns + "&page_size=1&from_step=" + incident.step + "&to_step=" + (incident.step + 1), { missing: true });
    row = page && Array.isArray(page.rows) ? page.rows[0] : null;
    if (row && row.scalars && typeof row.scalars === "object") logged = row.scalars;
  } catch (error) {
    failure = error;
  }
  const names = [...new Set([...Object.keys(logged), ...Object.keys(reported)])].sort();
  if (!place.isConnected) return;
  if (!names.length) {
    if (failure) {
      place.replaceChildren(h("p", { class: "soft prose" }, "The scalars at step " + formatStep(incident.step) + " on rank " + rank + " could not be read (" +
        (failure.path || "the read") + (failure.status ? " answered " + failure.status : " had no answer") + ")."));
      return;
    }
    place.replaceChildren(h("p", { class: "soft prose" }, "No scalar was logged at step " + formatStep(incident.step) + " on rank " + rank + "."));
    return row;
  }
  const value = (name) => {
    if (typeof logged[name] === "number") return formatNumber(logged[name]);
    const entry = reported[name];
    return entry && typeof entry.value === "number" ? formatNumber(entry.value) : "";
  };
  const before = (name) => {
    const entry = reported[name];
    return entry && typeof entry.median_before === "number" ? formatNumber(entry.median_before) : "";
  };
  const medians = names.some((name) => before(name) !== "");
  place.replaceChildren(h("table", { class: "plain" },
    h("thead", null, h("tr", null, h("th", { scope: "col" }, "Scalar"), h("th", { scope: "col", class: "num-cell" }, "At step " + formatStep(incident.step)),
      medians ? h("th", { scope: "col", class: "num-cell" }, "Median before") : null)),
    h("tbody", null, names.map((name) => h("tr", null, h("td", { class: "code" }, name), h("td", { class: "num-cell" }, value(name)),
      medians ? h("td", { class: "num-cell" }, before(name)) : null)))));
  return row;
}

// The command that writes the incident's rank to a Rerun recording (logic.rerunCommand), as text with a copy button.
export function rerunPart(run, rank, incident, span) {
  const ranks = Array.isArray(incident.ranks) ? incident.ranks : Array.isArray(incident.group) ? incident.group : null;
  const said = rerunCommand({ run, rank, span, ranks });
  const section = h("section", { class: "part rerun", "aria-labelledby": "rerun-head" }, h("h2", { id: "rerun-head" }, "In Rerun"));
  if (said.none) {
    section.append(h("p", { class: "soft prose" }, said.none));
    return section;
  }
  section.append(h("div", { class: "commands" }, command(said.caption, said.text)));
  section.append(h("div", { class: "soft small prose rerun-notes" }, said.notes.map((note) => h("p", null, note))));
  return section;
}

const LEFT_OUT = new Set(["kind", "class", "sentence", "scalars"]);

export function fieldsPart(incident) {
  const list = h("dl", { class: "fields" });
  for (const [key, value] of Object.entries(incident)) {
    if (LEFT_OUT.has(key) || (key === "proven" && provenLabel(incident))) continue;
    list.append(h("dt", null, recordLabel(incident.kind, key)), h("dd", null, valueOf(value, 0)));
  }
  const raw = h("details", { class: "raw", "data-fold": "raw" }, h("summary", null, "Show the raw record"),
    h("pre", { class: "raw-json" }, JSON.stringify(incident, null, 2)));
  return h("section", { class: "part", "aria-labelledby": "record-head" }, h("h2", { id: "record-head" }, "The record"), list, raw);
}

function valueOf(value, depth) {
  if (value === null || value === undefined) return h("span", { class: "soft" }, "none");
  if (typeof value === "number") return h("span", { class: "num" }, formatNumber(value));
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "string") return h("span", { class: /[._]/.test(value) && !/\s/.test(value) ? "code" : null }, value);
  if (Array.isArray(value)) {
    if (!value.length) return h("span", { class: "soft" }, "none");
    if (value.every((item) => item === null || typeof item !== "object")) {
      const shown = value.slice(0, LIST_CAP).map((item) => (typeof item === "number" ? formatNumber(item) : String(item)));
      return h("span", { class: value.some((item) => typeof item === "string") ? "code" : "num" }, shown.join(", "),
        value.length > LIST_CAP ? h("span", { class: "list-more" }, " and " + plural(value.length - LIST_CAP, "more", "more")) : null);
    }
    if (depth < 1 && value.every((item) => item && typeof item === "object" && !Array.isArray(item))) return objectTable(value);
  }
  if (typeof value === "object" && depth < 2 && !Array.isArray(value)) {
    const inner = h("dl", { class: "fields" });
    for (const [key, item] of Object.entries(value).slice(0, LIST_CAP)) inner.append(h("dt", null, fieldLabel(key)), h("dd", null, valueOf(item, depth + 1)));
    return inner;
  }
  return h("span", { class: "code" }, JSON.stringify(value));
}

function objectTable(rows) {
  const columns = [...new Set(rows.flatMap((row) => Object.keys(row)))].slice(0, 8);
  const cell = (value) => {
    if (typeof value === "number") return h("td", { class: "num-cell" }, formatNumber(value));
    if (value === null || value === undefined) return h("td", null, "");
    if (typeof value === "object") return h("td", { class: "code" }, JSON.stringify(value));
    return h("td", { class: "code" }, String(value));
  };
  const table = h("table", { class: "plain" },
    h("thead", null, h("tr", null, columns.map((column) => h("th", { scope: "col" }, fieldLabel(column))))),
    h("tbody", null, rows.slice(0, LIST_CAP).map((row) => h("tr", null, columns.map((column) => cell(row[column]))))));
  return h("div", { class: "object-table" }, table,
    rows.length > LIST_CAP ? h("p", { class: "list-more small" }, "and " + plural(rows.length - LIST_CAP, "more row", "more rows")) : null);
}


// What was drawn last, so that a failed read can say it is last known.
let lastDrawn = null;

// After a failed read: the incident's own record and chart stay as read; what is said of the run's judging (the
// ribbon's caption) is said as last known (logic.lastKnown). The shell draws the read line.
export function stale(target, info) {
  if (!lastDrawn) return;
  const known = lastKnown(info, Date.now());
  ribbonCaption(target, lastDrawn.data, known);
  // The router's heatmap and the series' note say they are what was last read.
  if (mount && mount.heat) mount.heat.stale(known);
  for (const note of target.querySelectorAll(".chart-note")) {
    if (!note.hasAttribute("data-fresh")) note.setAttribute("data-fresh", note.textContent);
    note.replaceChildren(known.lead(note.getAttribute("data-fresh")));
  }
  markLastKnown(target);
  for (const line of target.querySelectorAll(".freshness")) drawFreshness(line, { failing: true, lastGood: info && info.lastGood });
}
