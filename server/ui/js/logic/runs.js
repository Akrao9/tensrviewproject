import { ago, formatStep, joinWords, plural } from "./words.js";
import { joinRanks } from "./reports.js";
import { runStanding } from "./verdict.js";
import { lastKnown } from "./freshness.js";

export function sortRuns(rows) {
  return rows
    .map((row, at) => ({ row, at }))
    .sort((a, b) =>
      Number(Boolean(b.row.look)) - Number(Boolean(a.row.look)) ||
      Number(Boolean(b.row.live)) - Number(Boolean(a.row.live)) ||
      (b.row.written || 0) - (a.row.written || 0) ||
      a.at - b.at)
    .map((entry) => entry.row);
}

export function rowView(options) {
  const { run, now } = options;
  const listed = run && run.incidents && typeof run.incidents === "object" ? Object.values(run.incidents).reduce((a, b) => a + (Number(b) || 0), 0) : 0;
  const covers = !options.kept || ((typeof options.kept.last !== "number" || !(run && typeof run.last_step === "number") ||
    options.kept.last >= run.last_step) && !(listed > 0 && options.kept.summary && !(options.kept.incidents || []).length));
  const kept = covers ? options.kept : undefined;
  const known = lastKnown(options.stale, now);
  const last = run && typeof run.last_step === "number" ? run.last_step : 0;
  const read = kept && kept.summary;
  const incidents = kept && kept.incidents ? kept.incidents : [];
  const first = kept && typeof kept.first === "number" ? Math.min(kept.first, last) : 0;
  const standing = read ? runStanding({ incidents, ranks: joinRanks(Array.isArray(kept.summary.ranks) ? kept.summary.ranks : [], kept.status),
    status: kept.status, first, last, omitted: kept.summary.ranks_omitted }) : null;
  const failed = Boolean(kept && kept.failed);
  const look = listed > 0 || Boolean(standing && standing.look);
  let category = "fine";
  if (look) category = "look";
  else if (failed) category = "failed";
  else if (!standing) category = "unread";
  else if (standing.partial) category = "partial";
  let mark = standing ? standing.mark : "unknown";
  let words = standing ? standing.words : failed ? "Could not be read" : "Not read yet";
  let counts = !standing ? (failed ? "not read" : "reading") : standing.partial ? standing.why : "none";
  let note = "";
  if (failed) {
    const error = kept.failed.error || {};
    note = "The latest read failed (" + (error.path || "a read") + (error.status ? " answered " + error.status : " had no answer") + ")" +
      (kept.at ? "; shown as last known, read " + ago(kept.at, now) : "") + ".";
    if (!look) {
      mark = "unknown";
      words = "Last known" + (kept.at ? ", read " + ago(kept.at, now) : "") + ": " + (standing ? standing.words : "nothing") + "; the latest read failed";
      if (standing && !standing.partial) counts = "none, as last known";
    }
  }
  if (known.stale) {
    mark = known.mark(mark);
    words = known.lead(words);
  }
  return { category, look, mark, words, counts, note, standing, judged: standing && standing.judged !== null ? standing.judged : first - 1, first, last, incidents,
    live: known.live(Boolean(options.live)) };
}

export function runsCounts(rows) {
  const counts = { total: rows.length, look: 0, failed: 0, unread: 0, partial: 0, fine: 0, live: 0 };
  for (const row of rows) {
    const category = row.category || (row.look ? "look" : row.failed ? "failed" : row.unread ? "unread" : row.partial ? "partial" : "fine");
    counts[category] += 1;
    if (row.live) counts.live += 1;
  }
  return counts;
}

export function runsReadNote(counts) {
  return [counts.failed ? plural(counts.failed, "run's latest read failed", "runs' latest reads failed") : "",
    counts.unread ? plural(counts.unread, "run", "runs") + " not read yet" : ""].filter(Boolean).join("; ");
}

export function runsSentence(rows) {
  const counts = runsCounts(rows);
  const runs = plural(counts.total, "run", "runs");
  const rest = [];
  if (counts.partial) rest.push(formatStep(counts.partial) + (counts.partial === 1 ? " is" : " are") + " not judged whole");
  if (counts.failed) rest.push(formatStep(counts.failed) + " could not be read now");
  if (counts.unread) rest.push(formatStep(counts.unread) + (counts.unread === 1 ? " is" : " are") + " not read yet");
  if (counts.look > 0) return formatStep(counts.look) + " of " + runs + (counts.look === 1 ? " needs a look" : " need a look") + (rest.length ? "; " + joinWords(rest) : "") + ".";
  if (rest.length) return "No run is known to need a look, but of " + runs + " " + joinWords(rest) + ".";
  return "No run needs a look. " + runs + ", " + formatStep(counts.live) + " live.";
}
