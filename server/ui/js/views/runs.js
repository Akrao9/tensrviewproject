// The runs: one sentence on how many need a look, then one row a run, those that need a look first, then live ones,
// then the newest. Each row reads its run's incidents, status and first step, three at a time.

import { apiPath, limited, read } from "../api.js";
import { command, h, on, shape, SHAPE_WORDS } from "../dom.js";
import { ago, CLASSES, countsByClass, formatStep, isLive, mergeIncidents, plural, routeHash, runsSentence, runStanding, sortRuns } from "../logic.js";
import { miniRibbon } from "../ribbon.js";
import { breakable, failed, freshness, loading, unchanged } from "./common.js";

const PAGE = 100;
const details = new Map();
let pages = { runs: [], token: null };

export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs" }]);
  if (!again) {
    if (!target.childElementCount) loading(target, "Reading the runs ...");
    pages = { runs: [], token: null };
  }
  let listing;
  try {
    listing = await read(apiPath("runs") + "?limit=" + PAGE);
  } catch (error) {
    if (ctx.current() && !again) failed(target, "The runs could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const runs = Array.isArray(listing.runs) ? listing.runs : [];
  const known = new Set(runs.map((run) => run.run_id));
  // A poll reads the first page again and keeps the pages "Show more" added after it.
  const kept = again && pages.more;
  pages = {
    runs: runs.concat(kept ? pages.runs.filter((run) => !known.has(run.run_id)) : []),
    token: kept ? pages.token : listing.next_page_token || null,
    more: kept,
  };
  await fill(target, ctx, again);
}

async function fill(target, ctx, again) {
  const runs = pages.runs;
  if (!again) draw(target, ctx, runs);
  await readDetails(runs);
  if (!ctx.current()) return;
  const shown = runs.map((run) => [run.run_id, run.state, run.last_step, run.ranks, run.incidents, details.get(run.run_id) &&
    details.get(run.run_id).incidents, pages.token]);
  const failures = runs.filter((run) => details.get(run.run_id) && details.get(run.run_id).failed).map((run) => run.run_id + ":" + details.get(run.run_id).failed.at);
  if (!unchanged(target, "runs", [shown, failures]) || !again) draw(target, ctx, runs);
  ctx.read(runs.some((run) => isLive(run.state)));
}

// Each run's own reads (the run with its ranks' reports, its status, its incidents, its first stored step). A run
// whose reads fail keeps what was read before, marked with the failure and when that was; a run never read has none.
function readDetails(runs) {
  const tasks = runs
    .filter((run) => {
      const kept = details.get(run.run_id);
      return !kept || kept.failed || kept.written !== run.status_written_ms || kept.last !== run.last_step;
    })
    .map((run) => () => readRun(run).catch((error) => {
      const before = details.get(run.run_id) || {};
      details.set(run.run_id, Object.assign({}, before, { failed: { error, at: Date.now() } }));
    }));
  return limited(tasks, 3);
}

async function readRun(run) {
  const id = run.run_id;
  const [summary, status, listed] = await Promise.all([
    read(apiPath("runs", id)),
    read(apiPath("runs", id, "status"), { missing: true }),
    read(apiPath("runs", id, "incidents"), { missing: true }),
  ]);
  let first = 0;
  try {
    const rows = await read(apiPath("runs", id, "ranks", 0, "rows") + "?page_size=1", { missing: true });
    if (rows && Array.isArray(rows.rows) && rows.rows.length) first = rows.rows[0].step;
  } catch (error) {
    first = 0;
  }
  details.set(id, {
    written: run.status_written_ms,
    last: run.last_step,
    summary,
    status,
    incidents: mergeIncidents(listed && Array.isArray(listed.incidents) ? listed.incidents : [], status),
    first,
    at: Date.now(),
    failed: null,
  });
}

function rowOf(run) {
  const kept = details.get(run.run_id);
  const counted = run.incidents && typeof run.incidents === "object" ? Object.values(run.incidents).reduce((a, b) => a + (Number(b) || 0), 0) : 0;
  const incidents = kept && kept.incidents ? kept.incidents : [];
  const last = typeof run.last_step === "number" ? run.last_step : 0;
  // The run view's own rule (logic.runStanding), from what was read of the run; none until it is read.
  const standing = kept && kept.summary
    ? runStanding({ incidents, ranks: Array.isArray(kept.summary.ranks) ? kept.summary.ranks : [], status: kept.status, first: Math.min(kept.first, last), last })
    : null;
  let moved = run.status_written_ms;
  if (kept && kept.status && Array.isArray(kept.status.ranks) && typeof kept.status.written_at_ms === "number") {
    const since = kept.status.ranks.map((rank) => rank.seconds_since_progress).filter((value) => typeof value === "number");
    if (since.length) moved = kept.status.written_at_ms - Math.min(...since) * 1000;
  }
  return {
    run,
    kept,
    incidents,
    standing,
    look: counted > 0 || Boolean(standing && standing.look),
    partial: Boolean(standing && standing.partial),
    unread: !standing,
    live: isLive(run.state),
    written: run.status_written_ms,
    moved,
  };
}

function draw(target, ctx, runs) {
  const rows = sortRuns(runs.map(rowOf));
  const failedRows = rows.filter((row) => row.kept && row.kept.failed).length;
  const unreadRows = rows.filter((row) => row.unread && !(row.kept && row.kept.failed)).length;
  const note = [failedRows ? plural(failedRows, "run's reads failed", "runs' reads failed") + ", shown as last read" : "",
    unreadRows ? plural(unreadRows, "run", "runs") + " not read yet" : ""].filter(Boolean).join("; ");
  const view = [freshness(null, rows.some((row) => row.live), note)];
  if (!rows.length) {
    view.push(
      h("h1", { class: "headline" }, "No runs in this store yet."),
      h("p", { class: "prose soft", text: "A run appears here once its records reach the server. Two commands make one: the first records a short run on the CPU, the second starts this page's server with its judge on the folder it writes." }),
      h("div", { class: "commands" },
        command("Record a run (from the repository's sdk folder)", "python examples/seeded_failures.py --case both --toy --out tensorquill-out"),
        command("Serve it, with its judge, on this page", "python -m tensorquill serve --records tensorquill-out --ui")),
    );
    target.replaceChildren(...view);
    return;
  }
  view.push(h("h1", { class: "headline" }, runsSentence(rows)));
  const table = h("table", { class: "runs" },
    h("thead", null, h("tr", null,
      h("th", { scope: "col" }, h("span", { class: "visually-hidden" }, "State")),
      h("th", { scope: "col" }, "Run"),
      h("th", { scope: "col" }, "Steps and incidents"),
      h("th", { scope: "col" }, "Incidents"),
      h("th", { scope: "col", class: "num-cell" }, "Last step"),
      h("th", { scope: "col", class: "num-cell" }, "Ranks"),
      h("th", { scope: "col" }, "Last moved"))),
    h("tbody", null, rows.map(rowElement)));
  view.push(table);
  if (pages.token) {
    const more = h("button", { type: "button", class: "more" }, "Show " + PAGE + " more");
    on(more, "click", async () => {
      more.disabled = true;
      more.textContent = "Reading more runs ...";
      try {
        const next = await read(apiPath("runs") + "?limit=" + PAGE + "&page_token=" + encodeURIComponent(pages.token));
        pages = { runs: pages.runs.concat(Array.isArray(next.runs) ? next.runs : []), token: next.next_page_token || null, more: true };
        await fill(target, ctx);
      } catch (error) {
        more.textContent = "Reading more runs failed: " + (error.path || "") + " " + (error.status || "");
      }
    });
    view.push(more);
  }
  target.replaceChildren(...view);
}

function rowElement(row) {
  const { run, kept, incidents, standing } = row;
  const counts = countsByClass(incidents);
  const failed = kept && kept.failed;
  // Not read yet, or never read: no mark of any judgement, never the check.
  const markKind = standing ? standing.mark : "unknown";
  const markWords = standing ? standing.words : failed ? "Could not be read" : "Not read yet";
  const href = routeHash({ view: "run", run: run.run_id });
  const sub = [run.project, run.name].filter((part) => typeof part === "string" && part).join(", ");
  const countCell = h("div", { class: "counts" });
  for (const cls of [...CLASSES, "unknown"]) {
    if (counts[cls] > 0) countCell.append(h("span", { title: SHAPE_WORDS[cls] }, shape(cls, SHAPE_WORDS[cls]), formatStep(counts[cls])));
  }
  if (!countCell.childElementCount) {
    const words = !standing ? (failed ? "not read" : "reading") : standing.partial ? standing.why : "none";
    countCell.append(h("span", { class: "soft" }, words));
  }
  const first = kept && typeof kept.first === "number" ? kept.first : 0;
  const last = typeof run.last_step === "number" ? run.last_step : first;
  const judged = standing && standing.judged !== null ? standing.judged : first - 1;
  const failure = failed ? h("span", { class: "sub failed-read" }, "Read failed (" + (failed.error.path || "a read") +
    (failed.error.status ? " answered " + failed.error.status : " had no answer") + ")" +
    (kept.at ? "; shown as read " + ago(kept.at, Date.now()) : "") + ".") : null;
  const moved = typeof row.moved === "number" ? row.moved : null;
  return h("tr", null,
    h("td", { class: "mark-cell" }, shape(markKind, markWords)),
    h("td", { class: "run-cell" },
      h("a", { href, class: "code" }, breakable(run.run_id)),
      h("span", { class: "sub" }, row.live ? h("span", { class: "live-dot", "aria-hidden": "true" }) : null,
        (row.live ? " live" : run.state ? String(run.state).replace(/_/g, " ") : "") + (sub ? (run.state ? ", " : "") + sub : "")),
      failure),
    h("td", { class: "ribbon-cell" }, standing ? miniRibbon({ first: Math.min(first, last), last, judged, incidents }) : null),
    h("td", { "data-label": "Incidents" }, countCell),
    h("td", { class: "num-cell", "data-label": "Last step" }, formatStep(run.last_step)),
    h("td", { class: "num-cell", "data-label": "Ranks" }, formatStep(run.ranks)),
    h("td", { class: "moved", "data-label": "Last moved", title: moved ? new Date(moved).toString() : null }, moved ? ago(moved, Date.now()) : ""),
  );
}

