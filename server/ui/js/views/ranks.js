// A run's ranks: one sentence on how many are live and which are in trouble, then one row a rank: its state in the
// server's words with a mark, its last step as a bar against the furthest rank, its attempt, its host when given and
// when it was last heard from. States come from the run's status as served; none is made up here.

import { apiPath, read } from "../api.js";
import { h, on } from "../dom.js";
import { ago, formatStep, isLive, lastKnown, rankColumns, rankMark, rankNotes, ranksSentence, routeHash, stateWords } from "../logic.js";
import { capital, failed, freshness, liveDot, loading, markLastKnown, markShape, unchanged } from "./common.js";

const PAGE = 1000;

export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, href: routeHash({ view: "run", run: route.run }), title: route.run },
    { text: "Ranks" }]);
  if (!again && !target.childElementCount) loading(target, "Reading the ranks of run " + route.run + " ...");
  let listed;
  let status;
  try {
    [listed, status] = await Promise.all([
      read(apiPath("runs", route.run, "ranks") + "?limit=" + PAGE),
      read(apiPath("runs", route.run, "status"), { missing: true }),
    ]);
  } catch (error) {
    if (ctx.current() && !again) failed(target, "The ranks of run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const statusShown = status && Array.isArray(status.ranks) ? status.ranks.map((rank) => [rank.rank, rank.state, rank.last_step]) : null;
  if (unchanged(target, "ranks/" + route.run, [listed, statusShown]) && again) {
    ctx.read(Array.isArray(listed.ranks) && listed.ranks.some((rank) => isLive(rank.state)));
    return;
  }
  draw(target, { ranks: Array.isArray(listed.ranks) ? listed.ranks : [], token: listed.next_page_token || null, status }, route, null);
  ctx.read(Array.isArray(listed.ranks) && listed.ranks.some((rank) => isLive(rank.state)));
}

// What was drawn last, so that a failed read can draw it again as last known.
let lastDrawn = null;

// Draws the ranks from what was read ({ranks, token, status}); `stale` ({lastGood}) when the latest read failed, and
// then the sentence says what was last known as last known and no rank shows a live dot (logic.lastKnown).
export function draw(target, model, route, stale) {
  lastDrawn = { model, route };
  const known = lastKnown(stale, Date.now());
  const { status } = model;
  const statusRanks = new Map((status && Array.isArray(status.ranks) ? status.ranks : []).map((rank) => [rank.rank, rank]));
  const written = status && typeof status.written_at_ms === "number" ? status.written_at_ms : null;
  const live = known.live(model.ranks.some((rank) => isLive((statusRanks.get(rank.rank) || rank).state)));
  const list = h("div", { class: "rank-list", role: "table", "aria-label": "Ranks" });
  const hostNote = h("p", { class: "soft small host-note" });
  const drawList = () => {
    const ranks = model.ranks;
    const furthest = Math.max(0, ...ranks.map((rank) => (typeof rank.last_step === "number" ? rank.last_step : 0)));
    // The host column only when a rank gives one; else said once under the table.
    const heads = rankColumns(ranks);
    const hosts = heads.includes("Host");
    list.classList.toggle("no-host", !hosts);
    hostNote.textContent = hosts ? "" : "Host not given by any rank.";
    list.replaceChildren(
      h("div", { class: "rank-row rank-head", role: "row" }, heads.map((text) => h("span", { role: "columnheader" }, text))),
      ...ranks.map((rank) => row(rank, statusRanks.get(rank.rank), furthest, written, hosts, known)));
  };
  drawList();
  const view = [
    freshness(null, live, "", stale),
    h("h1", { class: "headline" }, known.lead(ranksSentence(model.ranks.map((rank) => Object.assign({}, rank, { state: (statusRanks.get(rank.rank) || rank).state }))))),
    h("p", { class: "prose soft small rank-note" }, "States are the server's, from what it receives: active, starting, paused, silent, unresponsive, reconnecting, lost, finished and capture stopped."),
    list,
    hostNote,
  ];
  if (model.token && !known.stale) {
    const more = h("button", { type: "button", class: "more" }, "Show more ranks");
    on(more, "click", async () => {
      more.disabled = true;
      try {
        const next = await read(apiPath("runs", route.run, "ranks") + "?limit=" + PAGE + "&page_token=" + encodeURIComponent(model.token));
        model.ranks = model.ranks.concat(Array.isArray(next.ranks) ? next.ranks : []);
        model.token = next.next_page_token || null;
        drawList();
        if (!model.token) more.remove();
        more.disabled = false;
      } catch (error) {
        more.textContent = "Reading more ranks failed: " + (error.path || "") + " " + (error.status || "");
      }
    });
    view.push(more);
  }
  target.replaceChildren(...view);
  if (known.stale) markLastKnown(target);
}

export function stale(target, info) {
  if (lastDrawn) draw(target, lastDrawn.model, lastDrawn.route, info);
}

function mark(state, known) {
  const kind = rankMark(state);
  if (kind === "live") return liveDot(known, true) || markShape(known, "live", null);
  return markShape(known, kind, null);
}

function row(rank, watched, furthest, written, hosts, known) {
  const state = (watched && watched.state) || rank.state;
  const last = typeof rank.last_step === "number" ? rank.last_step : null;
  const share = last !== null && furthest > 0 ? Math.max(0.004, last / furthest) : last === 0 ? 0.004 : 0;
  const fill = h("span", { class: "bar-fill" + (state === "lost" ? " lost" : isLive(state) && last !== null && last < furthest ? " behind" : "") });
  fill.style.width = (share * 100).toFixed(2) + "%";
  const since = watched && typeof watched.seconds_since_progress === "number" && written !== null ? written - watched.seconds_since_progress * 1000 : null;
  // An attempt is one init of the rank's process, named by its start time in milliseconds: shown as that time.
  const attemptText = typeof rank.attempt === "number" && rank.attempt > 1e11
    ? "started " + new Date(rank.attempt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : typeof rank.attempt === "number" ? String(rank.attempt) : "unknown";
  const notes = rankNotes(watched);
  return h("div", { class: "rank-row", role: "row" },
    h("span", { role: "cell", class: "num" }, "rank " + rank.rank),
    h("span", { role: "cell", class: "rank-state" }, mark(state, known), h("span", null, known.fact(capital(stateWords(state)) + (notes.length ? ", " + notes.join(", ") : "")))),
    h("span", { role: "cell", class: "step-bar" }, h("span", { class: "bar-track", "aria-hidden": "true" }, fill),
      h("span", { class: "step-num num" }, last === null ? "none" : formatStep(last))),
    h("span", { role: "cell", class: "soft num attempt", title: typeof rank.attempt === "number" ? "Attempt " + rank.attempt + (rank.attempt > 1e11 ? ", started " + new Date(rank.attempt).toLocaleString() : "") : null }, attemptText),
    hosts ? h("span", { role: "cell", class: "host code" }, typeof rank.host === "string" && rank.host ? rank.host : h("span", { class: "soft" }, "not given")) : null,
    h("span", { role: "cell", class: "soft", title: since ? new Date(since).toString() : null }, since ? ago(since, Date.now()) : ""));
}
