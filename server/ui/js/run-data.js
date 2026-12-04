// What the run's views read: the run, its status, its incidents, its first stored step and its ranks' reports.

import { apiPath, read } from "./api.js";
import { judgedThrough, mergeIncidents } from "./logic.js";

export const REPORTS_READ = 16;

export async function loadRun(runId, options) {
  const withReports = !options || options.reports !== false;
  const [summary, status, listed] = await Promise.all([
    read(apiPath("runs", runId)),
    read(apiPath("runs", runId, "status"), { missing: true }),
    read(apiPath("runs", runId, "incidents"), { missing: true }),
  ]);
  const ranks = Array.isArray(summary.ranks) ? summary.ranks : [];
  const lowest = ranks.length ? Math.min(...ranks.map((rank) => rank.rank)) : null;
  const firstRow = lowest === null ? null : await read(apiPath("runs", runId, "ranks", lowest, "rows") + "?page_size=1", { missing: true });
  const firstStep = firstRow && Array.isArray(firstRow.rows) && firstRow.rows.length ? firstRow.rows[0].step : 0;
  const lastStep = typeof summary.last_step === "number" ? summary.last_step : firstStep;
  const judgedRanks = ranks.filter((rank) => rank.report);
  let reports = [];
  if (withReports) {
    const asked = judgedRanks.slice(0, REPORTS_READ);
    reports = await Promise.all(asked.map((rank) => read(apiPath("runs", runId, "ranks", rank.rank, "report"), { missing: true })));
  }
  const incidents = mergeIncidents(listed && Array.isArray(listed.incidents) ? listed.incidents : [], status);
  const judged = judgedThrough(ranks, lastStep, Math.min(firstStep, lastStep));
  return {
    runId,
    summary,
    status,
    ranks,
    reports: reports.filter(Boolean),
    reportsCut: judgedRanks.length > REPORTS_READ,
    incidents,
    first: Math.min(firstStep, lastStep),
    last: lastStep,
    judged,
    hasJudge: judgedRanks.length > 0,
  };
}
