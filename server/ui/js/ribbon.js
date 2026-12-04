// The step ribbon: a run from its first step to its last, each incident a span at its steps in its class's row, the
// steps not judged yet an open stretch at the right end. Its left edge is the gutter's width in from the content's
// edge and its right edge RIGHT in from the other, as the chart's plot is, so a span and its curve line up.

import { on, s, shape, SHAPE_WORDS } from "./dom.js";
import { formatStep, incidentSentence, niceTicks, notchLabel, notchMarks, plural, ribbonLayout, routeHash, stepText } from "./logic.js";

export const RIGHT = 8;
const AXIS = 24;

export function gutter() {
  const value = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--gutter"));
  return Number.isFinite(value) ? value : 64;
}

// Draws the ribbon into `holder` at its width, and again when that width changes. `options`: run (its ID), first,
// last, judged (the last step judged, or null), incidents, keys (each incident's key, logic.incidentKeys), emphasis (an index or
// null), caption (the element that says the span under the pointer or the focus), zoom ({from, to} or null), notches (the
// resumes, logic.resumeNotches, or none), say (what a notch's words go through, or none).
export function drawRibbon(holder, options) {
  const draw = () => {
    const width = Math.max(240, holder.clientWidth);
    holder.replaceChildren(ribbonSvg(width, options));
  };
  draw();
  if (holder._ribbonObserver) holder._ribbonObserver.disconnect();
  let last = holder.clientWidth;
  holder._ribbonObserver = new ResizeObserver(() => {
    if (holder.clientWidth !== last) {
      last = holder.clientWidth;
      draw();
    }
  });
  holder._ribbonObserver.observe(holder);
}

function ribbonSvg(width, options) {
  const { run, first, last, judged, incidents, keys, emphasis, caption, zoom } = options;
  const x0 = gutter();
  const x1 = width - RIGHT;
  const layout = ribbonLayout({ first, last, judged, incidents, x0, x1, rowHeight: 18, rowGap: 6, pad: 8, minWidth: 3 });
  // A notch's words go through `say` (the view's logic.lastKnown fact: "(last known, read N s ago)" while it is).
  const say = typeof options.say === "function" ? options.say : (words) => words;
  const notches = notchMarks(options.notches || [], layout, first, last).map((notch) => Object.assign(notch, { words: say(notch.words) }));
  const height = layout.height + AXIS;
  const label = "The run's steps " + formatStep(first) + " to " + formatStep(last) + ", with " +
    plural(incidents.length, "incident", "incidents") + (layout.open ? "; steps " + formatStep(layout.open.first) + " on are not judged yet" : "") +
    notchLabel(notches.length) + ". The list of incidents below says each.";
  const svg = s("svg", { class: "ribbon" + (emphasis !== null && emphasis !== undefined ? " has-emphasis" : ""), width, height,
    viewBox: "0 0 " + width + " " + height, role: "group", "aria-label": label });
  svg.append(s("rect", { class: "track", x: x0 + 0.5, y: 0.5, width: Math.max(0, x1 - x0 - 1), height: layout.height - 1 }));
  layout.rows.forEach((cls, row) => {
    const y = layout.pad + row * (layout.rowHeight + layout.rowGap) + layout.rowHeight / 2;
    svg.append(s("line", { class: "row-line", x1: x0 + 4, x2: x1 - 4, y1: y, y2: y }));
    if (cls) {
      const mark = shape(cls, null);
      mark.setAttribute("x", String(x0 - 22));
      mark.setAttribute("y", String(y - 6));
      const title = s("title", null, SHAPE_WORDS[cls] || "");
      mark.append(title);
      svg.append(mark);
    }
  });
  // The steps judged, under the rows: a thin rule in the colour of checked and clear, never drawn under steps not
  // judged (those are the open stretch).
  if (typeof judged === "number" && judged >= first) {
    const end = layout.open ? layout.open.x : x1;
    svg.append(s("rect", { class: "judged", x: x0 + 1, y: layout.height - 3, width: Math.max(0, end - x0 - 2), height: 2 }));
  }
  if (zoom && Number.isFinite(zoom.from) && Number.isFinite(zoom.to)) {
    const left = x0 + (zoom.from - first) * layout.scale;
    const right = x0 + (zoom.to - first + 1) * layout.scale;
    svg.append(s("rect", { class: "zoom-mark", x: left, y: 0, width: Math.max(1, right - left), height: layout.height }));
  }
  if (layout.open) {
    svg.append(s("rect", { class: "open", x: layout.open.x + 0.5, y: 2.5, width: Math.max(1, layout.open.w - 1), height: layout.height - 5 },
      s("title", null, "Not judged yet: " + stepText(layout.open.first, layout.open.last))));
  }
  const tell = (element, words) => {
    if (!caption) return;
    const say = () => { caption.textContent = words; };
    const unsay = () => { caption.textContent = caption.getAttribute("data-rest") || ""; };
    on(element, "mouseenter", say);
    on(element, "focus", say);
    on(element, "mouseleave", unsay);
    on(element, "blur", unsay);
  };
  // A resume: a place to point at and to tab to under the spans (a span over it keeps the pointer), and its mark,
  // drawn over them, that takes no pointer.
  for (const notch of notches) {
    const place = s("g", { class: "notch", tabindex: "0", role: "img", "aria-label": notch.words }, s("title", null, notch.words),
      s("rect", { class: "notch-hit", x: notch.x - 5, y: 0, width: 10, height: layout.height }));
    tell(place, notch.words);
    svg.append(place);
  }
  for (const span of layout.spans) {
    const incident = incidents[span.index];
    const sentence = incidentSentence(incident);
    const words = stepText(span.first, span.last) + ": " + sentence;
    const link = s("a", { href: routeHash({ view: "incident", run, key: keys[span.index] }), "aria-label": "Incident " + (span.index + 1) + ", " + words });
    if (span.index === emphasis) link.setAttribute("class", "em");
    link.append(s("title", null, words));
    const hitWidth = Math.max(span.w, 9);
    link.append(s("rect", { class: "span-hit", x: span.x - (hitWidth - span.w) / 2, y: span.y - 2, width: hitWidth, height: span.h + 4 }));
    link.append(s("rect", { class: "span span-" + span.cls, x: span.x, y: span.y, width: span.w, height: span.h, rx: span.tick ? 0 : 1 }));
    if (span.index === emphasis) {
      link.append(s("rect", { class: "em-mark", x: span.x - 3, y: span.y - 3, width: span.w + 6, height: span.h + 6, rx: 2 }));
    }
    if (caption) {
      const say = () => { caption.textContent = words; };
      // What the caption said before the pointer came is read again when it leaves (the view may have changed it).
      const unsay = () => { caption.textContent = caption.getAttribute("data-rest") || ""; };
      on(link, "mouseenter", say);
      on(link, "focus", say);
      on(link, "mouseleave", unsay);
      on(link, "blur", unsay);
    }
    svg.append(link);
  }
  for (const notch of notches) {
    svg.append(s("g", { class: "notch-mark", "aria-hidden": "true" },
      s("line", { class: "notch-line", x1: notch.x, x2: notch.x, y1: 0, y2: layout.height }),
      s("path", { class: "notch-cap", d: "M" + (notch.x - 4) + " -2 L" + notch.x + " 3 L" + (notch.x + 4) + " -2" })));
  }
  const axisY = layout.height + 0.5;
  const ticks = niceTicks(first, last, Math.max(2, Math.floor((x1 - x0) / 110)));
  for (const step of ticks) {
    const x = x0 + (step - first + 0.5) * layout.scale;
    svg.append(s("line", { class: "tick", x1: x, x2: x, y1: axisY, y2: axisY + 4 }));
    const near = Math.abs(x - x0) < 30 || Math.abs(x1 - x) < 44;
    if (!near) svg.append(s("text", { class: "tick-label", x, y: axisY + 17, "text-anchor": "middle" }, formatStep(step)));
  }
  svg.append(s("text", { class: "tick-label", x: x0, y: axisY + 17, "text-anchor": "start" }, formatStep(first)));
  svg.append(s("text", { class: "tick-label", x: x1, y: axisY + 17, "text-anchor": "end" }, formatStep(last)));
  return svg;
}

// The small ribbon of a row of the runs list: the same spans in three thin rows, no axis and no links (the row is
// the link). Drawn at a fixed width.
export function miniRibbon(options) {
  const width = 160;
  const { first, last, judged, incidents } = options;
  const layout = ribbonLayout({ first, last, judged, incidents, x0: 0, x1: width, rowHeight: 5, rowGap: 2, pad: 3, minWidth: 2 });
  const height = Math.max(22, layout.height);
  const svg = s("svg", { class: "mini-ribbon", viewBox: "0 0 " + width + " " + height, preserveAspectRatio: "none", "aria-hidden": "true" });
  const top = (height - layout.height) / 2;
  svg.append(s("rect", { class: "track", x: 0.5, y: top + 0.5, width: width - 1, height: layout.height - 1 }));
  if (layout.open) svg.append(s("rect", { class: "open", x: layout.open.x + 0.5, y: top + 1.5, width: Math.max(1, layout.open.w - 1.5), height: layout.height - 3 }));
  for (const span of layout.spans) {
    svg.append(s("rect", { class: "span-" + span.cls, x: span.x, y: top + span.y, width: span.w, height: span.h }));
  }
  return svg;
}
