// A run's verdict: one sentence, the ribbon, the incidents earliest first, what was checked and the run's facts.

import { command, h, on, s, SHAPE_WORDS } from "../dom.js";
import {
  checkedParts, checkedShapes, clearStanding, classOf, CLASSES, formatStep, groupNotChecked, incidentKeys, incidentsNote, incidentSentence,
  incidentSpan, isLive, judgedFact, LIVENESS_KINDS, locate, locationText, plural, provenLabel, rankText, ribbonCaptionText, routeHash, serverLines,
  stepText, verdictLines, judgeHint, lastKnown, ribbonJudged, reportsReadNote, resumeNotches, captionLastKnown,
} from "../logic.js";
import { drawRibbon } from "../ribbon.js";
import { listenReads, loadRun, withReads } from "../run-data.js";
import { breakable, capital, drawFreshness, failed, freshness, loading, markLastKnown, markShape, unchanged } from "./common.js";

const FIRST_ROWS = 10;
const opened = new Set();

export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, title: route.run }]);
  if (!again && !target.childElementCount) loading(target, "Reading run " + route.run + " ...");
  follow(target, route, ctx);
  let data;
  try {
    data = await loadRun(route.run, { attempts: true });
  } catch (error) {
    if (ctx.current() && !again) failed(target, "Run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const live = isLive(data.summary.state);
  if (again && unchanged(target, "run/" + route.run, signature(data))) {
    ctx.read(live);
    return;
  }
  if (!again) unchanged(target, "run/" + route.run, signature(data));
  draw(target, data, route, null);
  ctx.read(live);
}

// What was drawn last, so that a failed read can draw it again as last known.
let lastDrawn = null;
const following = new WeakSet();

// The ranks' reports and attempts come a page of ranks at a time (run-data.js): after each page the view is drawn
// again from what was read, as last known when its latest read failed. Once a view's owner (ctx), released with it.
function follow(target, route, ctx) {
  if (following.has(ctx)) return;
  following.add(ctx);
  ctx.onTeardown(listenReads(route.run, () => {
    // A view drawn as last known is drawn once; the next good read draws it whole with what the reader holds then.
    if (!ctx.current() || !lastDrawn || lastDrawn.data.runId !== route.run || lastDrawn.stale) return;
    // Compared here, not with `unchanged`, which would also say the view was read just now.
    const data = withReads(lastDrawn.data);
    if (JSON.stringify(signature(data)) === lastDrawn.signature) return;
    draw(target, data, route, lastDrawn.stale);
  }));
}

// Draws a run's view from what was read (loadRun's data); `stale` ({lastGood}) when the latest read failed, and then
// the view says what was last known as last known (logic.lastKnown): its lead and caption with their age, no live dot.
export function draw(target, data, route, stale) {
  lastDrawn = { data, route, stale, signature: JSON.stringify(signature(data)) };
  const known = lastKnown(stale, Date.now());
  const live = known.live(isLive(data.summary.state));
  target.replaceChildren(...build(data, route, live, known));
  // The read line says when the run was read, also when the view is drawn again from the reader's pages.
  if (typeof data.readAt === "number") {
    for (const line of target.querySelectorAll(".freshness")) {
      line.setAttribute("data-read-ms", String(data.readAt));
      drawFreshness(line, known.stale ? { failing: true, lastGood: known.info.lastGood } : null);
    }
  }
  const holder = target.querySelector(".ribbon-holder");
  if (holder) {
    drawRibbon(holder, { run: route.run, first: data.first, last: data.last, judged: ribbonJudged(data),
      incidents: data.incidents, keys: incidentKeys(data.incidents), emphasis: null, caption: ribbonCaption(target, data, known),
      notches: resumeNotches(data.attempts), say: known.fact });
  }
  if (known.stale) markLastKnown(target);
}

export function stale(target, info) {
  if (lastDrawn) draw(target, lastDrawn.data, lastDrawn.route, info);
}

// What the view shows of a run's reads; the times the server wrote them are left out, so a live run that has not
// moved is not drawn again.
export function signature(data) {
  const state = data.status && data.status.run_state;
  return [data.summary.state, data.first, data.last, data.judged, data.incidents, state, data.reports.map((report) => report && report.kind_checks),
    data.ranks.map((rank) => [rank.rank, rank.state, rank.last_step, rank.attempt]), data.reading, data.attempts, data.attemptsReading];
}

function build(data, route, live, known) {
  const parts = checkedParts(data.reports, data.incidents);
  const out = [freshness(data.summary.state, live, "", known.stale ? known.info : null)];
  // One rule for the verdict and the runs list's mark (logic.runStanding): liveness leads when the job stalled or a
  // rank stopped, the server's run state is never contradicted, and the detectors' range is the judged one.
  const verdict = verdictLines({ incidents: data.incidents, parts, first: data.first, last: data.last, ranks: data.ranks,
    status: data.status, omitted: data.summary.ranks_omitted, reading: data.reading });
  out.push(h("h1", { class: "verdict" }, known.lead(verdict.lead)));
  if (verdict.second) out.push(h("p", { class: "verdict-next" }, verdict.second));
  const hint = judgeHint(data.ranks);
  if (hint && hint.command) out.push(h("div", { class: "commands" }, command(hint.text, "python -m tensorquill serve --ui <this server's flags>")));
  else if (hint) out.push(h("p", { class: "under-verdict small" }, hint.text));
  // The server's lines that add to the verdict and do not contradict the reports read (logic.serverLines).
  const notes = serverLines({ status: data.status, ranks: data.ranks, shown: [verdict.lead, verdict.second], stopped: Boolean(verdict.standing.stopped) });
  if (notes.length) out.push(h("div", { class: "under-verdict small" }, notes.map((note) => h("p", null, note))));
  out.push(h("div", { class: "ribbon-wrap" }, h("div", { class: "ribbon-holder" }),
    h("p", { class: "ribbon-caption", "aria-live": "polite" })));
  out.push(incidentsPart(data, route, known));
  if (data.hasJudge) out.push(checkedPart(parts, data, known));
  out.push(factsPart(data, route, known));
  return out;
}



// The ribbon's caption says what it shows until a span is pointed at or focused.
export function ribbonCaption(target, data, known) {
  const caption = target.querySelector(".ribbon-caption");
  if (!caption) return null;
  const resumes = data.attemptsReading ? { notches: resumeNotches(data.attempts), reading: data.attemptsReading } : null;
  const text = ribbonCaptionText({ ranks: data.ranks, judged: data.judged, last: data.last, incidents: data.incidents, omitted: data.summary.ranks_omitted, resumes });
  // The caption is an aria-live region, announced once: while last known it says so without an age, and the age that
  // counts on each second is in an element beside it, outside the region (logic.captionLastKnown).
  const words = captionLastKnown(text, known || lastKnown(null, 0));
  caption.textContent = words.caption;
  caption.setAttribute("data-rest", caption.textContent);
  const wrap = caption.parentNode;
  const old = wrap ? wrap.querySelector(".ribbon-age") : null;
  if (old) old.remove();
  if (wrap && words.age) wrap.append(h("p", { class: "ribbon-age soft small", "data-last-known": "" }, words.age));
  return caption;
}

function incidentsPart(data, route, known) {
  const section = h("section", { class: "part", "aria-labelledby": "incidents-head" },
    h("h2", { id: "incidents-head" }, "Incidents", h("span", { class: "count" }, formatStep(data.incidents.length))));
  const note = known.fact(incidentsNote({ ranks: data.ranks, count: data.incidents.length, omitted: data.summary.ranks_omitted }));
  if (note) section.append(h("p", { class: data.incidents.length ? "soft small prose" : "soft prose" }, note));
  if (!data.incidents.length) return section;
  const list = h("ol", { class: "rows" });
  const key = route.run;
  const shown = opened.has(key) ? data.incidents.length : Math.min(FIRST_ROWS, data.incidents.length);
  const keys = incidentKeys(data.incidents);
  data.incidents.slice(0, shown).forEach((incident, index) => list.append(incidentRow(incident, keys[index], route.run, known)));
  section.append(list);
  if (shown < data.incidents.length && !known.stale) {
    const more = h("button", { type: "button", class: "more" }, "Show " + formatStep(data.incidents.length - shown) + " more");
    on(more, "click", () => {
      opened.add(key);
      data.incidents.slice(shown).forEach((incident, at) => list.append(incidentRow(incident, keys[shown + at], route.run, known)));
      more.remove();
      const next = list.children[shown] && list.children[shown].querySelector("a");
      if (next) next.focus();
    });
    section.append(more);
  }
  return section;
}

function incidentRow(incident, key, run, known) {
  const cls = classOf(incident);
  const span = incidentSpan(incident);
  const where = locate(incident);
  const proven = provenLabel(incident);
  // A liveness incident is about the ranks: its row leads to the ranks view.
  const href = LIVENESS_KINDS.includes(incident.kind) ? routeHash({ view: "ranks", run }) : routeHash({ view: "incident", run, key });
  return h("li", null, h("a", { class: "incident-row", href },
    markShape(known, cls, SHAPE_WORDS[cls]),
    h("span", { class: "sentence" }, breakable(incidentSentence(incident)), proven ? h("span", { class: "proven-label" }, proven) : null),
    h("span", { class: "steps num" }, capital(stepText(span.first, span.last))),
    h("span", { class: "where code" }, where ? breakable(locationText(where)) : ""),
    h("span", { class: "rank" }, rankText(incident))));
}

function checkedPart(parts, data, known) {
  const fired = parts.fired.length;
  const clear = parts.clear.length;
  const off = parts.notChecked.length;
  const total = fired + clear + off;
  const section = h("section", { class: "part", "aria-labelledby": "checked-head" },
    h("h2", { id: "checked-head" }, "What was checked", h("span", { class: "count" }, plural(total, "kind", "kinds"))));
  const readNote = known.fact(reportsReadNote(data.reading));
  if (readNote) section.append(h("p", { class: "soft small prose reports-read" }, readNote));
  // Whether the clear part is drawn whole, and its words, are logic.clearStanding's.
  const standing = clearStanding({ ranks: data.ranks, first: data.first, last: data.last, omitted: data.summary.ranks_omitted,
    reading: data.reading, stale: known.stale, count: clear });
  const bar = s("svg", { class: "checked-bar", role: "img", "aria-label": fired + " fired, " + standing.legend + ", " + off + " not checked",
    preserveAspectRatio: "none", viewBox: "0 0 1000 14" });
  let x = 0;
  const piece = (count, cls) => {
    if (!count || !total) return;
    const width = (count / total) * 1000;
    bar.append(s("rect", { x, y: 0, width: Math.max(0, width - 2), height: 14, class: cls }));
    x += width;
  };
  for (const cls of [...CLASSES, "unknown"]) piece(parts.fired.filter((entry) => entry.cls === cls).length, "fill-" + (cls === "unknown" ? "none" : cls));
  piece(clear, standing.fill);
  piece(off, "fill-hatch");
  section.append(bar);
  section.append(h("div", { class: "checked-legend" },
    h("span", null, markShape(known, checkedShapes(parts.fired).fired, null), fired + " fired"),
    h("span", null, markShape(known, standing.mark, null), known.fact(standing.legend)),
    h("span", null, markShape(known, checkedShapes(parts.fired).off, null), off + " not checked")));
  const list = (items, text) => h("ul", null, items.map((item) => text(item)));
  const shapes = checkedShapes(parts.fired);
  section.append(h("div", { class: "checked-lists" },
    h("div", null, h("h3", null, markShape(known, shapes.fired, null), "Fired"),
      fired ? list(parts.fired, (entry) => h("li", { class: "code" }, entry.kind)) : h("p", { class: "soft small" }, "None.")),
    h("div", null, h("h3", null, markShape(known, standing.mark, null), known.fact(standing.heading)),
      clear ? list(parts.clear, (kind) => h("li", { class: "code" }, kind)) : h("p", { class: "soft small" }, "None.")),
    h("div", { class: "not-checked" }, h("h3", null, markShape(known, shapes.off, null), "Not checked"),
      off ? list(groupNotChecked(parts.notChecked), (group) => h("li", null,
        h("span", { class: "why-head" }, capital(group.reason) + (/[.]$/.test(group.reason) ? "" : ".")),
        h("span", { class: "kinds code" }, group.kinds.map((entry, at) => [
          at ? ", " : "",
          entry.kind + (entry.ranks ? " (" + (entry.ranks.length === 1 ? "rank " : "ranks ") + entry.ranks.join(", ") + ")" : ""),
          h("wbr"),
        ]))))
        : h("p", { class: "soft small" }, "None."))));
  return section;
}


function factsPart(data, route, known) {
  const summary = data.summary;
  const attempts = [...new Set(data.ranks.map((rank) => rank.attempt).filter((value) => typeof value === "number"))];
  const started = attempts.length ? Math.min(...attempts) : null;
  const facts = [
    ["Ranks", h("span", null, formatStep(data.ranks.length) + ", ", h("a", { href: routeHash({ view: "ranks", run: route.run }) }, "each rank's state"))],
    ["World size", typeof summary.world_size === "number" ? formatStep(summary.world_size) : "not recorded"],
    ["Latest attempt", started && started > 1e11 ? "started " + new Date(started).toLocaleString() + (attempts.length > 1 ? ", its first rank's" : "") : "unknown"],
    ["Steps stored", stepText(data.first, data.last)],
    ["Judged through", known.fact(judgedFact({ ranks: data.ranks, judged: data.judged, last: data.last, omitted: data.summary.ranks_omitted }))],
  ];
  if (summary.project) facts.push(["Project", h("span", { class: "code" }, String(summary.project))]);
  if (summary.name) facts.push(["Name", h("span", { class: "code" }, String(summary.name))]);
  const list = h("dl", { class: "facts" });
  for (const [term, value] of facts) list.append(h("dt", null, term), h("dd", null, value));
  return h("section", { class: "part", "aria-labelledby": "facts-head" }, h("h2", { id: "facts-head" }, "The run"), list);
}


