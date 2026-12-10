# A view drawn after a failed read says what it shows as last known: no live dot, no check, its lead with its age; marks and dots pass only through lastKnown

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The page never reads healthier than the data. When the latest read failed, each view's stale(target, {lastGood}) draws it again from what it last drew.

## Decision

Every view draws a class's mark or a live dot only through views/common.js markShape and liveDot, which take the view's logic.lastKnown, so a view drawn as last known can show neither a check nor a live dot; a source test fails a view that calls shape( or writes live-dot itself. The read line (freshness) takes its words and dot from logic.freshnessWords; the shell draws it again every second and at once when a read fails (`trouble`: {failing, lastGood}), so it never says live while reads fail. Per view: the run view says its lead and caption with their age and shows no live dot; the ranks view says its sentence as last known and no rank shows a live dot; the runs list says every row and the headline as last known, with no live dot and no check, and a run whose own reads (run with its ranks' reports, status, incidents, first stored step) fail keeps what was read before, marked with the failure and when that was, while a run never read has none. The incident view is not rebuilt: its own record and chart stay as read, and only what is said of the run's judging (the ribbon caption), the router heatmap and the series note are said as last known; its read line is drawn failing. The label of how a kind's rule has been proven (logic.provenLabel) says nothing of the run's health, so it is drawn the same when the view is last known.

## Consequences

Held by views.test.mjs: "every view drawn as last known shows no check, no live dot and no unqualified judgement", "views draw marks and live dots only through the view's last-known rule", "the runs list and the ranks view draw no live dot and no check while the latest read failed", "the read line drawn failing has no dot and says the server is not answering". The incident view's comment said the shell draws the read line; the view's stale() draws it too.

## Where

- server/ui/js/views/common.js
- server/ui/js/views/incident.js
- server/ui/js/views/ranks.js
- server/ui/js/views/run.js
- server/ui/js/views/runs.js
