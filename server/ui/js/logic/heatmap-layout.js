import { finite } from "./words.js";

export const HEATMAP_ROW_PIXELS = 2;
export const HEATMAP_FEATURED = 8;
const FEATURED_ROW = 12;
const LEGIBLE_ROW = 6;

function rankedOf(named) {
  if (!named) return [];
  if (Array.isArray(named)) return named.filter((e) => Number.isInteger(e)).map((expert) => ({ expert, why: "named" }));
  return Array.isArray(named.ranked) ? named.ranked : rankedOf(named.named);
}

export function heatmapFeatured(named, experts) {
  const out = [];
  for (const entry of rankedOf(named)) {
    if (entry.expert >= 1 && entry.expert <= experts && !out.includes(entry.expert)) out.push(entry.expert);
    if (out.length === HEATMAP_FEATURED) break;
  }
  return out;
}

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

export function heatmapPaintRows(rows, top, ratio) {
  const pixels = ratio || 1;
  const snap = (value) => Math.round(value * pixels) / pixels;
  return (rows || []).map((row) => {
    const from = snap(top + row.y);
    return { row, top: from, bottom: Math.max(from + 1 / pixels, snap(top + row.y + row.height)) };
  });
}

export function heatmapPaintColumns(columns, ratio) {
  const pixels = ratio || 1;
  const snap = (value) => Math.round(value * pixels) / pixels;
  return (columns || []).map((place) => {
    const left = snap(place.x);
    return { at: place.at, left, right: left + Math.max(1 / pixels, snap(place.x + place.width) - left) };
  });
}

export function heatmapMarks(span, step, range, x, height) {
  const first = Math.max(span.first, range.first);
  const end = Math.min(span.last + 1, range.last + 1);
  return {
    bracket: end > first ? { from: x(first), to: Math.max(x(first) + 1, x(end)), above: -4, below: height + 2 } : null,
    tip: finite(step) && step >= range.first && step <= range.last ? x(step + 0.5) : null,
  };
}

export function heatmapRowAt(painted, y) {
  const found = (painted || []).find((place) => y >= place.top && y < place.bottom);
  return found ? found.row : null;
}

export function canvasPoint(clientX, clientY, box, drawn) {
  const pixels = (drawn && drawn.ratio) || 1;
  const along = (client, start, size, full) => {
    const pixel = Math.floor(client * pixels + 1e-6) - Math.round(start * pixels);
    return ((pixel + 0.5) / pixels) * (size > 0 && full > 0 ? full / size : 1);
  };
  return { x: along(clientX, box ? box.left : 0, box && box.width, drawn && drawn.width),
    y: along(clientY, box ? box.top : 0, box && box.height, drawn && drawn.height) };
}

export function heatmapCellAt(geometry, x, y) {
  if (!geometry) return null;
  const pixels = geometry.ratio || 1;
  const on = (value) => Math.floor(value * pixels + 1e-6);
  const inside = (at, from, to) => at >= Math.round(from * pixels) && at < Math.round(to * pixels);
  const column = (geometry.paintedColumns || []).find((place) => inside(on(x), place.left, place.right));
  const row = (geometry.painted || []).find((place) => inside(on(y), place.top, place.bottom));
  return column && row ? { at: column.at, row: row.row } : null;
}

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

export { rankedOf };
