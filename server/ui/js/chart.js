// An incident's series, drawn with the vendored uPlot (window.uPlot, loaded by index.html) on the same x extent as
// the ribbon above it: the plot's left edge is the gutter's width in, its right edge RIGHT in, and step s sits at the
// middle of its column [s, s + 1), as on the ribbon. The incident's steps are a shaded band (unless that covers more
// than 90% of the run), the report's baseline or threshold a dashed rule named with its value, the firing step a mark.

import { bandDrawn, formatNumber, formatStep, niceTicks, tickLabels } from "./logic.js";
import { gutter, RIGHT } from "./ribbon.js";

function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

const HEIGHT = 280;

// `options`: points ([step, value] pairs), range ({first, last}: the x extent), span ({first, last}: the band), cls (the
// incident's class), rule ({value, label} or null), step (the firing step), onZoom(from, to).
export function drawChart(holder, options) {
  if (typeof window.uPlot !== "function") {
    holder.textContent = "The chart's library did not load; the points are in the table below.";
    return null;
  }
  const { points, range, span, cls, rule, step, onZoom, extent } = options;
  const xs = points.map((point) => point[0] + 0.5);
  const ys = points.map((point) => (typeof point[1] === "number" && Number.isFinite(point[1]) ? point[1] : null));
  const ink = token("--ink");
  const soft = token("--soft");
  const line = token("--rule");
  const classColour = token("--" + (cls === "unknown" ? "soft" : cls));
  const bandColour = token("--band");
  const font = "11px " + token("--font");
  const left = gutter();
  const values = ys.filter((value) => value !== null);
  if (rule && Number.isFinite(rule.value)) values.push(rule.value);
  const low = values.length ? Math.min(...values) : 0;
  const high = values.length ? Math.max(...values) : 1;
  const pad = (high - low) * 0.08 || Math.abs(high) * 0.1 || 1;
  const width = Math.max(260, holder.clientWidth);
  const opts = {
    width,
    height: HEIGHT,
    padding: [14, RIGHT, 0, 0],
    legend: { show: false },
    cursor: { drag: { x: true, y: false, setScale: false }, points: { show: false }, y: false },
    scales: {
      x: { time: false, range: () => [range.first, range.last + 1] },
      y: { range: () => [low - pad, high + pad] },
    },
    axes: [
      {
        stroke: soft, font, size: 28, gap: 4,
        grid: { show: false },
        ticks: { stroke: line, width: 1, size: 4 },
        splits: () => niceTicks(range.first, range.last, Math.max(2, Math.floor((width - left) / 110))).map((s) => s + 0.5),
        values: (u, splits) => splits.map((s) => formatStep(s - 0.5)),
      },
      {
        stroke: soft, font, size: left, gap: 6,
        grid: { stroke: line, width: 1 },
        ticks: { show: false },
        values: (u, splits) => tickLabels(splits),
      },
    ],
    series: [{}, { stroke: ink, width: 1.5, points: { show: points.length < 60, size: 4, fill: ink, stroke: ink } }],
    hooks: {
      drawClear: [(u) => {
        if (!bandDrawn(span, extent)) return;
        const ctx = u.ctx;
        const a = u.valToPos(span.first, "x", true);
        const b = u.valToPos(span.last + 1, "x", true);
        ctx.save();
        ctx.fillStyle = bandColour;
        ctx.fillRect(Math.max(u.bbox.left, a), u.bbox.top, Math.max(1, Math.min(b, u.bbox.left + u.bbox.width) - Math.max(u.bbox.left, a)), u.bbox.height);
        ctx.restore();
      }],
      draw: [(u) => {
        const ctx = u.ctx;
        const ratio = window.devicePixelRatio || 1;
        ctx.save();
        if (rule && Number.isFinite(rule.value)) {
          const y = Math.round(u.valToPos(rule.value, "y", true)) + 0.5;
          ctx.strokeStyle = soft;
          ctx.lineWidth = ratio;
          ctx.setLineDash([4 * ratio, 3 * ratio]);
          ctx.beginPath();
          ctx.moveTo(u.bbox.left, y);
          ctx.lineTo(u.bbox.left + u.bbox.width, y);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = soft;
          ctx.font = (11 * ratio) + "px " + token("--font");
          ctx.textAlign = "right";
          ctx.textBaseline = "bottom";
          ctx.fillText(rule.label + " " + formatNumber(rule.value), u.bbox.left + u.bbox.width - 4 * ratio, y - 3 * ratio);
        }
        if (Number.isFinite(step) && step >= range.first && step <= range.last) {
          const x = Math.round(u.valToPos(step + 0.5, "x", true)) + 0.5;
          ctx.strokeStyle = classColour;
          ctx.lineWidth = 1.5 * ratio;
          ctx.beginPath();
          ctx.moveTo(x, u.bbox.top);
          ctx.lineTo(x, u.bbox.top + u.bbox.height);
          ctx.stroke();
          ctx.fillStyle = classColour;
          ctx.beginPath();
          ctx.moveTo(x - 5 * ratio, u.bbox.top - 1);
          ctx.lineTo(x + 5 * ratio, u.bbox.top - 1);
          ctx.lineTo(x, u.bbox.top + 7 * ratio);
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      }],
      setSelect: [(u) => {
        if (!onZoom || u.select.width < 4) return;
        const from = Math.max(range.first, Math.floor(u.posToVal(u.select.left, "x")));
        const to = Math.min(range.last, Math.floor(u.posToVal(u.select.left + u.select.width, "x")));
        u.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
        if (to > from) onZoom(from, to);
      }],
    },
  };
  holder.replaceChildren();
  const plot = new window.uPlot(opts, [xs, ys], holder);
  const observer = new ResizeObserver(() => {
    const next = Math.max(260, holder.clientWidth);
    if (next !== plot.width) plot.setSize({ width: next, height: HEIGHT });
  });
  observer.observe(holder);
  plot.stopObserving = () => observer.disconnect();
  return plot;
}
