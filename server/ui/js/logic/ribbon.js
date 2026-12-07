// The ribbon: its ticks and layout, the step through which it draws the run as judged, its caption, and the notches of
// the resumes on it.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js, kinds.js, incidents.js and reports.js, and must import no module listed after it in logic.js.

import { formatStep, joinWords, plural, rankList, stepText } from "./words.js";
import { CLASSES, classOf } from "./kinds.js";
import { incidentSpan } from "./incidents.js";
import { earlierReports, hasCurrentReport, omittedWords, unreportedRanks } from "./reports.js";

// --- the ribbon -----------------------------------------------------------------------------------------------

// Up to about `count` evenly spaced steps inside [first, last].
export function niceTicks(first, last, count) {
  if (!(last > first) || count < 1) return [first];
  const raw = (last - first) / count;
  const power = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * power).find((size) => size >= raw) || 10 * power;
  const ticks = [];
  for (let at = Math.ceil(first / step) * step; at <= last; at += step) ticks.push(Math.round(at));
  return ticks;
}

// Where everything of a ribbon is drawn. A step takes [step, step + 1) of the width between x0 and x1, so the first
// step starts at x0 and the last ends at x1 (a chart below with the same x0 and x1 lines up with it). Each incident is
// a span in its class's row (rows only for the classes present, at most three, in the order invariant, anomaly,
// observation; an incident of no known class shares the last row), at least `minWidth` wide; one of a single step
// is a tick. Steps after `judged` are an open stretch at the right end.
export function ribbonLayout(options) {
  const { first, last, judged, incidents, x0, x1 } = options;
  const rowHeight = options.rowHeight || 12;
  const rowGap = options.rowGap === undefined ? 4 : options.rowGap;
  const pad = options.pad === undefined ? 6 : options.pad;
  const minWidth = options.minWidth || 2;
  const steps = Math.max(1, last - first + 1);
  const scale = (x1 - x0) / steps;
  const x = (step) => x0 + (Math.min(Math.max(step, first), last + 1) - first) * scale;
  const classes = incidents.map((incident) => classOf(incident));
  const present = CLASSES.filter((cls) => classes.includes(cls));
  if (classes.includes("unknown") && present.length < 3) present.push("unknown");
  const rows = present.length ? present : [null];
  const rowOf = (cls) => {
    const at = rows.indexOf(cls);
    return at >= 0 ? at : rows.length - 1;
  };
  const height = pad * 2 + rows.length * rowHeight + (rows.length - 1) * rowGap;
  const spans = incidents.map((incident, index) => {
    const span = incidentSpan(incident);
    const row = rowOf(classes[index]);
    const left = x(span.first);
    const right = x(span.last + 1);
    const tick = span.last === span.first;
    const width = Math.max(minWidth, right - left);
    return {
      index,
      cls: classes[index],
      row,
      tick,
      first: span.first,
      last: span.last,
      x: Math.min(left, x1 - width),
      w: width,
      y: pad + row * (rowHeight + rowGap),
      h: rowHeight,
    };
  });
  let open = null;
  if (typeof judged === "number" && judged < last) {
    const from = Math.max(first, judged + 1);
    open = { first: from, last, x: x(from), w: x1 - x(from) };
  }
  return { rows, spans, open, height, x0, x1, scale, rowHeight, rowGap, pad };
}

// The step through which the ribbon draws the run as judged: one before the first step when no step is judged.
export function ribbonJudged(options) {
  return options.judged === null || options.judged === undefined ? options.first - 1 : options.judged;
}

// The ribbon's caption until a span is pointed at or focused.
export function ribbonCaptionText(options) {
  const { ranks, judged, last, incidents } = options;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const unreported = unreportedRanks(ranks);
  let text;
  if (!(ranks || []).some(hasCurrentReport)) text = earlierReports(ranks).length
    ? "No step judged for the ranks' latest attempts (the dashed outline)." : "No step judged yet (the dashed outline).";
  else if (unreported.length) text = "No step is judged for every rank: " + rankList(unreported) + " " + (unreported.length === 1 ? "has" : "have") +
    " no current report (the dashed outline).";
  else if (judged !== null && judged < last) text = "Judged through step " + formatStep(judged) + "; the dashed outline is not judged yet.";
  else if (omitted) text = "Judged through step " + formatStep(judged === null ? last : judged) + " on the ranks read; " + omittedWords(omitted) + ".";
  else text = "Every stored step judged.";
  const resumes = options.resumes ? resumeCaption(options.resumes.notches, options.resumes.reading) : "";
  if (resumes) text += " " + resumes;
  const notched = Boolean(options.resumes && options.resumes.notches && options.resumes.notches.length);
  if (incidents && incidents.length) return text + (notched ? " Point at or tab to a span or a notch to read it." : " Point at or tab to a span to read it.");
  return notched ? text + " Point at or tab to a notch to read it." : text;
}

// --- resumes on the ribbon --------------------------------------------------------------------------------------
//
// A rank's stored attempts come from run-data.js (rankAttempts): its segments in the order the server keeps its attempts,
// each {attempt, first, replaced}, where `first` is the step from which that attempt's steps are the ones the store
// serves and `replaced` ({first, last} or null) the steps an earlier attempt had stored there and this one replaced.

// The ribbon's notches: one for each step where a later attempt begins on some rank (a resume), the ranks with the same
// step and the same replaced steps together. The first segment makes a notch only when it replaced an earlier
// attempt's steps (the job started again from its first stored step). `ranks` are [{rank, segments}].
export function resumeNotches(ranks) {
  const found = new Map();
  for (const entry of ranks || []) {
    if (!entry || !Array.isArray(entry.segments)) continue;
    entry.segments.forEach((segment, at) => {
      if (!segment || typeof segment.first !== "number") return;
      if (at === 0 && !segment.replaced) return;
      const replaced = segment.replaced && typeof segment.replaced.first === "number" ? { first: segment.replaced.first, last: segment.replaced.last } : null;
      const key = segment.first + "|" + (replaced ? replaced.first + "-" + replaced.last : "");
      if (!found.has(key)) found.set(key, { step: segment.first, replaced, ranks: [] });
      found.get(key).ranks.push(entry.rank);
    });
  }
  return [...found.values()]
    .map((notch) => Object.assign(notch, { ranks: notch.ranks.slice().sort((a, b) => a - b) }))
    .sort((a, b) => a.step - b.step || (a.replaced ? a.replaced.last : -1) - (b.replaced ? b.replaced.last : -1));
}

// The words the ribbon's label adds for its notches.
export function notchLabel(count) {
  return count ? "; " + plural(count, "resume is", "resumes are") + " marked with a notch" : "";
}

// What a notch says on point and on tab: where the later attempt begins, on which ranks, and the steps it replaced.
export function notchWords(notch) {
  const who = rankList(notch.ranks);
  let text = "Step " + formatStep(notch.step) + ": a later attempt begins here on " + who + " (a resume)";
  if (notch.replaced) {
    const one = notch.replaced.first === notch.replaced.last;
    text += "; " + stepText(notch.replaced.first, notch.replaced.last) + " stored by an earlier attempt " + (one ? "was" : "were") +
      " replaced by this one, so the ribbon shows the later attempt's";
  }
  return text + ".";
}

// Where each notch is drawn on a ribbon laid out by ribbonLayout (the same scale: a step takes [step, step + 1)), with
// its words; a notch outside the ribbon's steps is left out.
export function notchMarks(notches, layout, first, last) {
  return (notches || []).filter((notch) => notch.step >= first && notch.step <= last)
    .map((notch) => ({ step: notch.step, x: layout.x0 + (notch.step - first) * layout.scale, words: notchWords(notch) }));
}

// The sentence the ribbon's caption adds for resumes: the notches there are, and how far the ranks' attempts were
// read. A rank whose attempts are not read yet, or could not be read, is said: no notch there is not "no resume".
// `reading` is {total, read, failed (ranks), pending}.
export function resumeCaption(notches, reading) {
  const parts = [];
  const steps = [...new Set((notches || []).map((notch) => notch.step))];
  if (steps.length === 1) parts.push("A later attempt begins at step " + formatStep(steps[0]) + " (the notch).");
  else if (steps.length > 1 && steps.length <= 3) parts.push("Later attempts begin at steps " + joinWords(steps.map(formatStep)) + " (the notches).");
  else if (steps.length > 3) parts.push("Later attempts begin at " + formatStep(steps.length) + " steps (the notches).");
  if (reading && reading.total > 0) {
    const failed = Array.isArray(reading.failed) ? reading.failed : [];
    if (reading.pending > 0) {
      parts.push("Attempts read for " + formatStep(reading.read) + " of " + plural(reading.total, "rank", "ranks") + " so far; a resume on the others is not shown yet.");
    }
    if (failed.length) {
      parts.push("The attempts of " + rankList(failed) + " could not be read, so a resume there is not shown.");
    }
  }
  if (reading && reading.omitted > 0) parts.push("The run's summary leaves out " + plural(reading.omitted, "rank", "ranks") + ", whose attempts were not read.");
  return parts.join(" ");
}
