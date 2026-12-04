// A router's tokens per expert over steps (the read API's `router` read), drawn on a canvas below the ribbon and on
// its x extent: one row an expert, expert 1 at the top, one column a run of steps. Every colour, word and position comes
// from logic.js (heatmapCell, heatmapColour, heatmapGeometry, heatmapSummary and the rest); this file only reads and
// draws. The text summary, the legend and the line under the pointer are text, so the heatmap is never told by colour
// alone and a screen reader reads the same facts.

import { apiPath, read } from "./api.js";
import { h, on } from "./dom.js";
import {
  formatStep, HEATMAP_EMPTY, HEATMAP_HINT, heatmapCell, heatmapCellText, heatmapColour, heatmapGeometry, heatmapLabel, heatmapLegend,
  heatmapRowLabels, heatmapSummary, heatmapTitle, niceTicks, routerQuery,
} from "./logic.js";
import { gutter, RIGHT } from "./ribbon.js";

const TALLEST = 360;
const TOP = 12;
const AXIS = 22;

function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function dark() {
  return token("color-scheme").includes("dark");
}

// A swatch of the legend: a small canvas filled with its colour, or hatched for a column that routed no token.
function swatch(item) {
  const canvas = h("canvas", { class: "heatmap-swatch", width: 14, height: 14, "aria-hidden": "true" });
  const ctx = canvas.getContext ? canvas.getContext("2d") : null;
  if (!ctx) return canvas;
  if (item.colour) {
    ctx.fillStyle = item.colour;
    ctx.fillRect(0, 0, 14, 14);
  } else if (item.empty) {
    empty(ctx, HEATMAP_EMPTY[item.empty], 0, 0, 14, 14);
  }
  ctx.strokeStyle = token("--rule");
  ctx.strokeRect(0.5, 0.5, 13, 13);
  return canvas;
}

function empty(ctx, pattern, x, y, width, height) {
  if (pattern === "hatch") hatch(ctx, x, y, width, height);
  else if (pattern === "dots") dots(ctx, x, y, width, height);
}

function dots(ctx, x, y, width, height) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, width, height);
  ctx.clip();
  ctx.fillStyle = token("--soft");
  for (let across = Math.floor(x / 4) * 4 + 1; across < x + width; across += 4) {
    for (let down = Math.floor(y / 4) * 4 + 1; down < y + height; down += 4) ctx.fillRect(across, down, 1, 1);
  }
  ctx.restore();
}

function hatch(ctx, x, y, width, height) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, width, height);
  ctx.clip();
  ctx.strokeStyle = token("--soft");
  ctx.lineWidth = 1;
  for (let at = -height; at < width; at += 4) {
    ctx.beginPath();
    ctx.moveTo(x + at, y + height);
    ctx.lineTo(x + at + height, y);
    ctx.stroke();
  }
  ctx.restore();
}

// Builds the heatmap's part in `part` and gives {draw(zoom), release()}. `options`: run, rank, spec (logic.routerFor's),
// extent ({first, last}: the run's steps), span (the incident's steps), cls (its class), step (its firing step), ctx.
export function routerHeatmap(part, options) {
  const { run, rank, spec, extent, span, cls, step, ctx } = options;
  const holder = h("div", { class: "heatmap" });
  const canvas = h("canvas", { class: "heatmap-canvas", role: "img" });
  const hover = h("p", { class: "heatmap-hover", "aria-live": "polite" }, HEATMAP_HINT);
  const legend = h("ul", { class: "heatmap-legend" });
  const summary = h("ul", { class: "heatmap-summary" });
  holder.append(canvas);
  part.replaceChildren(h("div", { class: "chart-head" }, h("h2", { class: "label" }, heatmapTitle(spec.router)),
    h("span", { class: "soft small" }, " rank " + rank)), holder, hover, legend, summary);
  let seq = 0;
  let matrix = null;
  let range = { first: extent.first, last: extent.last };
  let geometry = null;
  let lastWidth = 0;
  // While the page's latest read failed: the view's logic.lastKnown, through which the summary and the label are said.
  let known = null;

  function paint() {
    if (!matrix || !Number.isFinite(matrix.experts) || !canvas.getContext) return;
    const width = Math.max(260, holder.clientWidth || 800);
    lastWidth = width;
    const x0 = gutter();
    const x1 = width - RIGHT;
    geometry = heatmapGeometry(matrix, range, x0, x1, TALLEST);
    const height = TOP + geometry.height + AXIS;
    const ratio = window.devicePixelRatio || 1;
    // The canvas is drawn at the screen's pixels; the style sheet sets its width to the holder's, and its height
    // follows from its own proportions.
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const g = canvas.getContext("2d");
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, width, height);
    const isDark = dark();
    const row = geometry.rowHeight;
    // Each cell's edges on whole screen pixels, so that cells side by side leave no seam between them.
    const snap = (value) => Math.round(value * ratio) / ratio;
    for (const place of geometry.columns) {
      const column = matrix.columns[place.at];
      const left = snap(place.x);
      const wide = Math.max(1 / ratio, snap(place.x + place.width) - left);
      for (let expert = 0; expert < matrix.experts; expert += 1) {
        const cell = heatmapCell(column, expert, matrix.experts);
        const top = snap(TOP + expert * row);
        const tall = Math.max(1 / ratio, snap(TOP + (expert + 1) * row) - top);
        if (cell.state === "read") {
          g.fillStyle = heatmapColour(cell.value, isDark);
          g.fillRect(left, top, wide, tall);
        } else {
          empty(g, HEATMAP_EMPTY[cell.state], left, top, wide, tall);
        }
      }
    }
    const ink = token("--ink");
    const soft = token("--soft");
    const font = token("--font");
    g.strokeStyle = token("--rule");
    g.lineWidth = 1;
    g.strokeRect(x0 + 0.5, TOP + 0.5, Math.max(0, x1 - x0 - 1), geometry.height);
    // The experts the report names, then the first and the last, labelled in the gutter.
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (const label of heatmapRowLabels(matrix.experts, spec.named, row, 12)) {
      const y = TOP + label.y;
      g.fillStyle = label.named ? ink : soft;
      g.font = (label.named ? "600 " : "") + "11px " + font;
      g.fillText(String(label.expert), x0 - 8, y);
      g.fillRect(x0 - 5, Math.round(y) - 0.5, 4, 1);
    }
    // The incident's steps: a line at each end, in its class's colour, and the firing step marked at the top.
    const colour = token("--" + (cls === "unknown" ? "soft" : cls));
    g.strokeStyle = colour;
    g.lineWidth = 1.5;
    g.setLineDash([4, 3]);
    for (const edge of [span.first, span.last + 1]) {
      if (edge < range.first || edge > range.last + 1) continue;
      const x = Math.round(geometry.x(edge)) + 0.5;
      g.beginPath();
      g.moveTo(x, TOP);
      g.lineTo(x, TOP + geometry.height);
      g.stroke();
    }
    g.setLineDash([]);
    if (Number.isFinite(step) && step >= range.first && step <= range.last) {
      const x = geometry.x(step + 0.5);
      g.fillStyle = colour;
      g.beginPath();
      g.moveTo(x - 5, 0);
      g.lineTo(x + 5, 0);
      g.lineTo(x, TOP - 2);
      g.closePath();
      g.fill();
    }
    // The steps along the bottom, as on the chart.
    g.fillStyle = soft;
    g.font = "11px " + font;
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const tick of niceTicks(range.first, range.last, Math.max(2, Math.floor((x1 - x0) / 110)))) {
      const x = geometry.x(tick + 0.5);
      g.fillRect(Math.round(x), TOP + geometry.height, 1, 4);
      g.fillText(formatStep(tick), x, TOP + geometry.height + 6);
    }
  }

  function words() {
    legend.replaceChildren(...heatmapLegend(dark()).map((item) => h("li", null, swatch(item), h("span", null, item.label))));
    const lines = heatmapSummary(matrix, spec);
    if (known) lines[0] = known.lead(lines[0]);
    summary.replaceChildren(...lines.map((line) => h("li", null, line)));
    canvas.setAttribute("aria-label", known ? known.lead(heatmapLabel(spec.router, range)) : heatmapLabel(spec.router, range));
  }

  on(canvas, "mousemove", (event) => {
    if (!geometry || !matrix || !Number.isFinite(matrix.experts)) return;
    const expert = Math.floor((event.offsetY - TOP) / geometry.rowHeight);
    const place = geometry.columns.find((c) => event.offsetX >= c.x && event.offsetX < c.x + c.width);
    if (!place || expert < 0 || expert >= matrix.experts) return;
    hover.textContent = heatmapCellText(matrix, place.at, expert);
  });
  on(canvas, "mouseleave", () => { hover.textContent = HEATMAP_HINT; });

  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(() => {
    if (matrix && Math.max(260, holder.clientWidth || 800) !== lastWidth) paint();
  }) : null;
  if (observer) observer.observe(holder);

  async function draw(zoom) {
    const mine = ++seq;
    range = zoom ? { first: zoom.from, last: zoom.to } : { first: extent.first, last: extent.last };
    const points = Math.round((holder.clientWidth || 800) - gutter() - RIGHT);
    let answer;
    try {
      answer = await read(apiPath("runs", run, "ranks", rank, "router") + "?" + routerQuery(spec.router, { from: range.first, to: range.last + 1, points }));
    } catch (error) {
      if (mine !== seq || !ctx.current()) return;
      matrix = null;
      geometry = null;
      legend.replaceChildren();
      summary.replaceChildren();
      hover.hidden = true;
      holder.replaceChildren(h("div", { class: "error" }, h("p", null, h("span", { class: "code" }, error.path || "the router's counts"),
        " " + (error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer") + "."),
        error.message ? h("p", { class: "soft" }, error.message) : null));
      return;
    }
    if (mine !== seq || !ctx.current()) return;
    matrix = answer;
    if (!holder.contains(canvas)) holder.replaceChildren(canvas);
    canvas.hidden = !Number.isFinite(matrix && matrix.experts);
    if (canvas.hidden) geometry = null;
    hover.hidden = canvas.hidden;
    legend.hidden = canvas.hidden;
    hover.textContent = HEATMAP_HINT;
    paint();
    words();
  }

  return {
    draw,
    // Says what is drawn as last known (the view's logic.lastKnown), until the view is drawn again.
    stale(lastKnownOf) {
      known = lastKnownOf;
      if (matrix) words();
    },
    release() {
      seq += 1;
      if (observer) observer.disconnect();
    },
  };
}
