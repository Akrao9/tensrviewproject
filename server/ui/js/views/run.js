// A run's verdict: one sentence, the ribbon, the incidents earliest first, what was checked and the run's facts.

import { command, h, on, s, shape, SHAPE_WORDS } from "../dom.js";
import {
  checkedParts, classOf, CLASSES, formatStep, groupNotChecked, incidentKeys, incidentSentence, incidentSpan, isLive,
  LIVENESS_KINDS, locate, locationText, plural, rankText, routeHash, stepText, verdictLines,
} from "../logic.js";
import { drawRibbon } from "../ribbon.js";
import { loadRun } from "../run-data.js";
import { breakable, capital, failed, freshness, loading, unchanged } from "./common.js";

const FIRST_ROWS = 10;
const opened = new Set();

export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, title: route.run }]);
  if (!again && !target.childElementCount) loading(target, "Reading run " + route.run + " ...");
  let data;
  try {
    data = await loadRun(route.run);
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
  target.replaceChildren(...build(data, route, live));
  const holder = target.querySelector(".ribbon-holder");
  if (holder) {
    drawRibbon(holder, { run: route.run, first: data.first, last: data.last, judged: data.hasJudge ? data.judged : data.first - 1,
      incidents: data.incidents, keys: incidentKeys(data.incidents), emphasis: null, caption: ribbonCaption(target, data) });
  }
  ctx.read(live);
}

// What the view shows of a run's reads; the times the server wrote them are left out, so a live run that has not
// moved is not drawn again.
export function signature(data) {
  const state = data.status && data.status.run_state;
  return [data.summary.state, data.first, data.last, data.judged, data.incidents, state, data.reports.map((report) => report && report.kind_checks),
    data.ranks.map((rank) => [rank.rank, rank.state, rank.last_step, rank.attempt])];
}

function build(data, route, live) {
  const parts = checkedParts(data.reports, data.incidents);
  const out = [freshness(data.summary.state, live)];
  // One rule for the verdict and the runs list's mark (logic.runStanding): liveness leads when the job stalled or a
  // rank stopped, the server's run state is never contradicted, and the detectors' range is the judged one.
  const verdict = verdictLines({ incidents: data.incidents, parts, first: data.first, last: data.last, ranks: data.ranks,
    status: data.status });
  out.push(h("h1", { class: "verdict" }, verdict.lead));
  if (verdict.second) out.push(h("p", { class: "verdict-next" }, verdict.second));
  if (!data.hasJudge) {
    out.push(h("div", { class: "commands" },
      command("Start the server with its judge, with the flags this one was given", "python -m tensorquill serve --ui <this server's flags>")));
  }
  // Reasons the lead already says (the stall, the liveness observations) are not said again.
  const notes = reasons(data, [...(data.hasJudge ? [] : ["no_steps", "ranks_unknown"]), ...(verdict.standing.stopped ? ["status_summary", "observations"] : [])]);
  if (notes.length) out.push(h("div", { class: "under-verdict small" }, notes.map((note) => h("p", null, note))));
  out.push(h("div", { class: "ribbon-wrap" }, h("div", { class: "ribbon-holder" }),
    h("p", { class: "ribbon-caption", "aria-live": "polite" })));
  out.push(incidentsPart(data, route));
  if (data.hasJudge) out.push(checkedPart(parts, data));
  out.push(factsPart(data, route));
  return out;
}

// The run state's reasons beside the incidents (a rank not judged, liveness not checked), in the server's words.
function reasons(data, leftOut) {
  const state = data.status && data.status.run_state;
  if (!state || !Array.isArray(state.reasons)) return [];
  return state.reasons
    .filter((reason) => reason && reason.code !== "incidents" && !leftOut.includes(reason.code) && typeof reason.detail === "string" && reason.detail)
    .map((reason) => capital(reason.detail) + (/[.]$/.test(reason.detail) ? "" : "."));
}


// The ribbon's caption says what it shows until a span is pointed at or focused.
export function ribbonCaption(target, data) {
  const caption = target.querySelector(".ribbon-caption");
  if (!caption) return null;
  let text = "";
  const unreported = data.ranks.filter((rank) => !rank.report && typeof rank.last_step === "number").map((rank) => rank.rank);
  if (!data.hasJudge) text = "No step judged yet (the dashed outline).";
  else if (unreported.length) text = "No step is judged for every rank: " + (unreported.length === 1 ? "rank " : "ranks ") + unreported.join(", ") +
    " " + (unreported.length === 1 ? "has" : "have") + " no report (the dashed outline).";
  else if (data.judged !== null && data.judged < data.last) text = "Judged through step " + formatStep(data.judged) + "; the dashed outline is not judged yet.";
  else text = "Every stored step judged.";
  if (data.incidents.length) text += " Point at or tab to a span to read it.";
  caption.textContent = text;
  return caption;
}

function incidentsPart(data, route) {
  const section = h("section", { class: "part", "aria-labelledby": "incidents-head" },
    h("h2", { id: "incidents-head" }, "Incidents", h("span", { class: "count" }, formatStep(data.incidents.length))));
  if (!data.incidents.length) {
    section.append(h("p", { class: "soft prose" }, data.hasJudge ? "None in the steps judged." : "None reported: no judge has looked at this run."));
    return section;
  }
  if (!data.hasJudge) {
    section.append(h("p", { class: "soft small prose" }, "These are the server's own, from what it receives; no judge has looked at the records."));
  }
  const list = h("ol", { class: "rows" });
  const key = route.run;
  const shown = opened.has(key) ? data.incidents.length : Math.min(FIRST_ROWS, data.incidents.length);
  const keys = incidentKeys(data.incidents);
  data.incidents.slice(0, shown).forEach((incident, index) => list.append(incidentRow(incident, keys[index], route.run)));
  section.append(list);
  if (shown < data.incidents.length) {
    const more = h("button", { type: "button", class: "more" }, "Show " + formatStep(data.incidents.length - shown) + " more");
    on(more, "click", () => {
      opened.add(key);
      data.incidents.slice(shown).forEach((incident, at) => list.append(incidentRow(incident, keys[shown + at], route.run)));
      more.remove();
      const next = list.children[shown] && list.children[shown].querySelector("a");
      if (next) next.focus();
    });
    section.append(more);
  }
  return section;
}

function incidentRow(incident, key, run) {
  const cls = classOf(incident);
  const span = incidentSpan(incident);
  const where = locate(incident);
  // A liveness incident is about the ranks: its row leads to the ranks view.
  const href = LIVENESS_KINDS.includes(incident.kind) ? routeHash({ view: "ranks", run }) : routeHash({ view: "incident", run, key });
  return h("li", null, h("a", { class: "incident-row", href },
    shape(cls, SHAPE_WORDS[cls]),
    h("span", { class: "sentence" }, breakable(incidentSentence(incident))),
    h("span", { class: "steps num" }, capital(stepText(span.first, span.last))),
    h("span", { class: "where code" }, where ? breakable(locationText(where)) : ""),
    h("span", { class: "rank" }, rankText(incident))));
}

function checkedPart(parts, data) {
  const fired = parts.fired.length;
  const clear = parts.clear.length;
  const off = parts.notChecked.length;
  const total = fired + clear + off;
  const section = h("section", { class: "part", "aria-labelledby": "checked-head" },
    h("h2", { id: "checked-head" }, "What was checked", h("span", { class: "count" }, plural(total, "kind", "kinds"))));
  if (data.reportsCut) {
    section.append(h("p", { class: "soft small prose" }, "Read from the first " + data.reports.length + " ranks' reports of " + data.ranks.length + "."));
  }
  const bar = s("svg", { class: "checked-bar", role: "img", "aria-label": fired + " fired, " + clear + " checked and clear, " + off + " not checked",
    preserveAspectRatio: "none", viewBox: "0 0 1000 14" });
  let x = 0;
  const piece = (count, cls) => {
    if (!count || !total) return;
    const width = (count / total) * 1000;
    bar.append(s("rect", { x, y: 0, width: Math.max(0, width - 2), height: 14, class: cls }));
    x += width;
  };
  for (const cls of [...CLASSES, "unknown"]) piece(parts.fired.filter((entry) => entry.cls === cls).length, "fill-" + (cls === "unknown" ? "none" : cls));
  piece(clear, "fill-clear");
  piece(off, "fill-hatch");
  section.append(bar);
  section.append(h("div", { class: "checked-legend" },
    h("span", null, shape(fired ? firedShape(parts) : "none", null), fired + " fired"),
    h("span", null, shape("clear", null), clear + " checked and clear"),
    h("span", null, shape("not_checked", null), off + " not checked")));
  const list = (items, text) => h("ul", null, items.map((item) => text(item)));
  section.append(h("div", { class: "checked-lists" },
    h("div", null, h("h3", null, shape(fired ? firedShape(parts) : "none", null), "Fired"),
      fired ? list(parts.fired, (entry) => h("li", { class: "code" }, entry.kind)) : h("p", { class: "soft small" }, "None.")),
    h("div", null, h("h3", null, shape("clear", null), "Checked and clear"),
      clear ? list(parts.clear, (kind) => h("li", { class: "code" }, kind)) : h("p", { class: "soft small" }, "None.")),
    h("div", { class: "not-checked" }, h("h3", null, shape("not_checked", null), "Not checked"),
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

function firedShape(parts) {
  return CLASSES.find((cls) => parts.fired.some((entry) => entry.cls === cls)) || "invariant";
}

function factsPart(data, route) {
  const summary = data.summary;
  const attempts = [...new Set(data.ranks.map((rank) => rank.attempt).filter((value) => typeof value === "number"))];
  const started = attempts.length ? Math.min(...attempts) : null;
  const facts = [
    ["Ranks", h("span", null, formatStep(data.ranks.length) + ", ", h("a", { href: routeHash({ view: "ranks", run: route.run }) }, "each rank's state"))],
    ["World size", typeof summary.world_size === "number" ? formatStep(summary.world_size) : "not recorded"],
    ["Latest attempt", started && started > 1e11 ? "started " + new Date(started).toLocaleString() + (attempts.length > 1 ? ", its first rank's" : "") : "unknown"],
    ["Steps stored", stepText(data.first, data.last)],
    ["Judged through", judgedWords(data)],
  ];
  if (summary.project) facts.push(["Project", h("span", { class: "code" }, String(summary.project))]);
  if (summary.name) facts.push(["Name", h("span", { class: "code" }, String(summary.name))]);
  const list = h("dl", { class: "facts" });
  for (const [term, value] of facts) list.append(h("dt", null, term), h("dd", null, value));
  return h("section", { class: "part", "aria-labelledby": "facts-head" }, h("h2", { id: "facts-head" }, "The run"), list);
}

function judgedWords(data) {
  if (!data.hasJudge) return "not judged: no judge has reported";
  const unreported = data.ranks.filter((rank) => !rank.report && typeof rank.last_step === "number").map((rank) => rank.rank);
  if (unreported.length) return "no step for every rank: " + (unreported.length === 1 ? "rank " : "ranks ") + unreported.join(", ") + " " +
    (unreported.length === 1 ? "has" : "have") + " no report";
  if (data.judged === null) return "unknown";
  const behind = data.last - data.judged;
  return "step " + formatStep(data.judged) + (behind > 0 ? ", " + plural(behind, "step", "steps") + " behind the last stored" : ", up to date");
}

