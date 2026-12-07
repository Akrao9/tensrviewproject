// The heatmap's geometry: its rows (an expert a row, featured experts and bands), the rows and columns painted on the
// screen's pixels, the step marks, which row and cell a pointer is over, and the rows' labels.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js only, and must import neither heatmap.js nor heatmap-colour.js.

import { finite } from "./words.js";

// The least height a row is drawn at, in screen pixels; the height of a featured expert's row, and how many experts the
// report names have one (HEATMAP_FEATURED, chosen in the report's order: the overloaded first, then the farthest from an
// even share); and the least height, in CSS pixels, at which a row is drawn one expert a row when the report names some.
export const HEATMAP_ROW_PIXELS = 2;
export const HEATMAP_FEATURED = 8;
const FEATURED_ROW = 12;
const LEGIBLE_ROW = 6;

// The experts the report names, ranked: [{expert, why}], from routerFor's `ranked`, or from a plain list of numbers.
function rankedOf(named) {
  if (!named) return [];
  if (Array.isArray(named)) return named.filter((e) => Number.isInteger(e)).map((expert) => ({ expert, why: "named" }));
  return Array.isArray(named.ranked) ? named.ranked : rankedOf(named.named);
}

// The experts with a labelled row of their own: the first HEATMAP_FEATURED the report ranks, within the router.
export function heatmapFeatured(named, experts) {
  const out = [];
  for (const entry of rankedOf(named)) {
    if (entry.expert >= 1 && entry.expert <= experts && !out.includes(entry.expert)) out.push(entry.expert);
    if (out.length === HEATMAP_FEATURED) break;
  }
  return out;
}

// The heatmap's rows, top to bottom, never more than `tallest` CSS pixels in all, on a screen of `ratio` pixels a CSS
// pixel. `named` is routerFor's spec (or a list of expert numbers). One row an expert while each is at least
// HEATMAP_ROW_PIXELS screen pixels tall and, when the report names experts, LEGIBLE_ROW CSS pixels. Otherwise each
// featured expert (heatmapFeatured) has a row of its own FEATURED_ROW tall, and every other expert is in a band of up
// to `band` experts in order (a band's cell keeps its lowest and highest share), each band at least HEATMAP_ROW_PIXELS
// screen pixels. Each row: {first, last} (experts from 0), y and height (CSS pixels), `own` (a featured expert's), and
// `holds`, the experts in it the report names that have no row of their own (marked at the left).
export function heatmapRows(experts, named, tallest, ratio) {
  const n = Math.max(1, experts);
  const room = tallest || 360;
  const pixels = Math.max(1, ratio || 1);
  const all = new Set(rankedOf(named).map((e) => e.expert).filter((e) => e >= 1 && e <= n));
  const featured = heatmapFeatured(named, n);
  const natural = Math.min(14, room / n);
  const holdsOf = (first, last) => {
    let count = 0;
    for (let at = first; at <= last; at += 1) if (all.has(at + 1) && !featured.includes(at + 1)) count += 1;
    return count;
  };
  if (natural * pixels >= HEATMAP_ROW_PIXELS && (!all.size || natural >= LEGIBLE_ROW)) {
    const height = natural >= 2 ? Math.floor(natural) : natural;
    const rows = [];
    for (let at = 0; at < n; at += 1) {
      rows.push({ first: at, last: at, y: at * height, height, own: featured.includes(at + 1), holds: holdsOf(at, at) });
    }
    return { rows, band: 1, banded: false, featured, height: height * n };
  }
  const least = HEATMAP_ROW_PIXELS / pixels;
  const own = Math.min(FEATURED_ROW, Math.floor((room * 0.3) / Math.max(1, featured.length)));
  const rest = room - own * featured.length;
  // The runs of experts between the featured ones, and the fewest experts a band holds so that they fit in the rest.
  const marks = featured.slice().sort((a, b) => a - b);
  const runs = [];
  let start = 0;
  for (const expert of marks) {
    if (expert - 1 > start) runs.push([start, expert - 2]);
    start = expert;
  }
  if (start < n) runs.push([start, n - 1]);
  let band = 1;
  const count = (size) => runs.reduce((sum, [first, last]) => sum + Math.ceil((last - first + 1) / size), 0);
  while (count(band) * least > rest && band < n) band += 1;
  const bands = Math.max(1, count(band));
  // Rounded down a little, so that the rows' sum never passes the height for want of a float's last digit.
  const tall = Math.min(14, Math.floor((rest / bands) * 1e6) / 1e6);
  const rows = [];
  let y = 0;
  const push = (first, last, isOwn) => {
    const height = isOwn ? own : tall;
    rows.push({ first, last, y, height, own: isOwn, holds: isOwn ? 0 : holdsOf(first, last) });
    y += height;
  };
  start = 0;
  const flush = (end) => {
    for (let at = start; at < end; at += band) push(at, Math.min(end, at + band) - 1, false);
  };
  for (const expert of marks) {
    flush(expert - 1);
    push(expert - 1, expert - 1, true);
    start = expert;
  }
  flush(n);
  return { rows, band, banded: true, featured, height: y };
}

// Where a heatmap's cells go: each column's x from its steps on the same extent as the ribbon (a step takes
// [step, step + 1) of the width between x0 and x1), and its rows (heatmapRows) and where they are painted
// (heatmapPaintRows, `top` CSS pixels down the canvas). Columns outside the range are left out.
export function heatmapGeometry(matrix, range, x0, x1, tallest, named, ratio, top) {
  const span = Math.max(1, range.last + 1 - range.first);
  const x = (step) => x0 + ((step - range.first) / span) * (x1 - x0);
  const columns = [];
  (matrix.columns || []).forEach((column, at) => {
    const first = Math.max(range.first, matrix.from_step + at * matrix.width);
    const end = Math.min(range.last + 1, matrix.from_step + (at + 1) * matrix.width, matrix.to_step);
    if (end <= first) return;
    columns.push({ at, x: x(first), width: Math.max(1, x(end) - x(first)) });
  });
  const laid = heatmapRows(matrix.experts, named, tallest, ratio);
  return { columns, ...laid, painted: heatmapPaintRows(laid.rows, top || 0, ratio), paintedColumns: heatmapPaintColumns(columns, ratio), ratio: ratio || 1, x };
}

// Where each row is painted, `top` CSS pixels down the canvas on a screen of `ratio`: its edges on whole screen
// pixels (no seam between rows, none painted over another), in CSS pixels. The paint and the pointer read the same.
export function heatmapPaintRows(rows, top, ratio) {
  const pixels = ratio || 1;
  const snap = (value) => Math.round(value * pixels) / pixels;
  return (rows || []).map((row) => {
    const from = snap(top + row.y);
    return { row, top: from, bottom: Math.max(from + 1 / pixels, snap(top + row.y + row.height)) };
  });
}

// Where each column is painted on a screen of `ratio`: its left and right edges on whole screen pixels and at least one
// screen pixel wide, in CSS pixels, so that columns side by side leave no seam. The paint and the pointer read the same.
export function heatmapPaintColumns(columns, ratio) {
  const pixels = ratio || 1;
  const snap = (value) => Math.round(value * pixels) / pixels;
  return (columns || []).map((place) => {
    const left = snap(place.x);
    return { at: place.at, left, right: left + Math.max(1 / pixels, snap(place.x + place.width) - left) };
  });
}

// Where the incident's steps are marked on the heatmap: a bracket from its first step to the end of its last, drawn
// above the rows and below them, never over a cell, and the firing step's tip above; each null when outside the range.
// `above` and `below` are the brackets' tops, 2 pixels thick, from the rows' top; `height` is the rows'.
export function heatmapMarks(span, step, range, x, height) {
  const first = Math.max(span.first, range.first);
  const end = Math.min(span.last + 1, range.last + 1);
  return {
    bracket: end > first ? { from: x(first), to: Math.max(x(first) + 1, x(end)), above: -4, below: height + 2 } : null,
    tip: finite(step) && step >= range.first && step <= range.last ? x(step + 0.5) : null,
  };
}

// The row under the pointer, `y` CSS pixels down the canvas, from heatmapPaintRows: the row painted there, or null.
export function heatmapRowAt(painted, y) {
  const found = (painted || []).find((place) => y >= place.top && y < place.bottom);
  return found ? found.row : null;
}

// The pointer's place on a canvas, in the CSS pixels the canvas is drawn in (`drawn`: its width, height and screen
// pixels a CSS pixel there), from its client position and the canvas's box (getBoundingClientRect). A pointer event's
// client position keeps fractions of a CSS pixel, which a mouse event's offsetX and offsetY do not: at 2 screen pixels a
// CSS pixel a row's edge can lie at 100.5, which they report as 100 or 101. The place is the middle of the screen pixel
// the pointer is on, counted from the screen pixel the canvas begins on: a box can begin part way into a screen pixel
// (40.39 CSS pixels down is 80.78 screen pixels at 2), and Chrome paints the canvas from the nearest whole one (81), as
// it did at screen ratios 1, 1.5, 2 and 3 in headless Chrome on Dec 4, 2026. (Chrome's device emulation, which scales a
// page laid out at ratio 1, began the canvas at the nearest whole CSS pixel instead, 80 there.) The box's size and the
// drawn size differ only where the holder's width is not a whole CSS pixel.
export function canvasPoint(clientX, clientY, box, drawn) {
  const pixels = (drawn && drawn.ratio) || 1;
  const along = (client, start, size, full) => {
    const pixel = Math.floor(client * pixels + 1e-6) - Math.round(start * pixels);
    return ((pixel + 0.5) / pixels) * (size > 0 && full > 0 ? full / size : 1);
  };
  return { x: along(clientX, box ? box.left : 0, box && box.width, drawn && drawn.width),
    y: along(clientY, box ? box.top : 0, box && box.height, drawn && drawn.height) };
}

// The cell painted under the pointer, `x` and `y` CSS pixels on the canvas (canvasPoint), on the edges the paint uses
// (heatmapGeometry's paintedColumns and painted): {at, row}, the column's index in the read and the row, or null. It
// is read in whole screen pixels, as the paint fills them: the pointer is on the screen pixel its place falls in, give
// or take a millionth of one, which keeps a place computed as an edge less a box's top from falling a float's last
// digit short of the edge.
export function heatmapCellAt(geometry, x, y) {
  if (!geometry) return null;
  const pixels = geometry.ratio || 1;
  const on = (value) => Math.floor(value * pixels + 1e-6);
  const inside = (at, from, to) => at >= Math.round(from * pixels) && at < Math.round(to * pixels);
  const column = (geometry.paintedColumns || []).find((place) => inside(on(x), place.left, place.right));
  const row = (geometry.painted || []).find((place) => inside(on(y), place.top, place.bottom));
  return column && row ? { at: column.at, row: row.row } : null;
}

// The rows labelled: each featured expert's in the report's order, then the first expert's and the last's; a label
// that would come closer than `gap` pixels to one kept is left out (`unlabelled` names the featured ones, which the
// summary names in words). `rows` and `featured` are heatmapRows'. Two labels exactly `gap` apart are both kept:
// a row's y is a sum of fractional heights, so two adjacent rows 12 pixels tall can be 11.999999999 apart (512 experts
// at a ratio of 1.5 or more), and LABEL_SLACK, far under a screen pixel, keeps that from dropping a label.
const LABEL_SLACK = 1e-6;

export function heatmapRowLabels(rows, featured, gap) {
  const labels = [];
  const unlabelled = [];
  const all = rows || [];
  const experts = all.length ? all[all.length - 1].last + 1 : 0;
  const want = [...(featured || []).map((expert) => ({ expert, own: true })), { expert: 1, own: false }, { expert: experts, own: false }];
  for (const { expert, own } of want) {
    const row = all.find((r) => expert - 1 >= r.first && expert - 1 <= r.last);
    if (!row || labels.some((k) => k.expert === expert)) continue;
    const y = row.y + row.height / 2;
    if (labels.some((k) => Math.abs(k.y - y) < gap - LABEL_SLACK)) {
      if (own) unlabelled.push(expert);
      continue;
    }
    labels.push({ expert, y, named: own });
  }
  return { labels: labels.sort((a, b) => a.expert - b.expert), unlabelled };
}

// Shared with the other modules under logic/ only: logic.js does not give these names.
export { rankedOf };
