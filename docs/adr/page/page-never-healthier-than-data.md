# The page never reads healthier than its data

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The page's first rule: no check mark, live dot or "up to date" unless every rank has a current report covering every stored step and the view's latest read succeeded; otherwise it says what it rests on, or "last known". A read that fails, a report not yet read, a cached row or a missing answer must never look like "no incident".

## Decision

A read whose body is cut short or not JSON (a proxy's page) is a failed read, not nothing (api.js). The run's incidents are read without allowing 404: a not-found right after the summary found the run is a failed read, never "no incident" (run-data.js); a report the summary calls current that the read API does not have is a failed read, not a rank with nothing. "Checked and clear" is a filled bar part and a check only when every rank has a current report that reaches every stored step, no rank is left out of the summary, every report was read and the view is not last known; otherwise it is an outline (fill "fill-none", mark "unknown") whose legend and heading say over which steps, or on how many ranks' reports, the kinds were found clear. Until every rank's report is read, and when one could not be read, the run is not judged whole (`reading` is {total, read, failed, pending, omitted}). The judged-through step is the lowest report step of a rank whose report is behind its stored steps, else `last`; null with no current report; one before `first` when a rank with stored steps has no current report; a rank that stopped early holds nothing back. A view drawn after its latest read failed shows what was last known as last known: its lead says so with its age, no live dot and no check (a check becomes the outline of no judgement); every standing a view draws passes through lastKnown (lead, fact, mark, live), and views/common.js markShape and liveDot draw the only marks and dots. A runs-list row whose latest read failed shows last known with its age and never the check; a row not read yet shows no judgement; a row kept from an earlier read that does not reach the listing's last step, or holds no incident where the listing counts some, is drawn as not read yet. runStanding, for the run view and the runs list alike: look when something needs a look (an incident, the server's "unhealthy", a stalled job or stopped rank); partial when the run is not judged whole (no current report, a rank with none, the judge behind, or a run state other than "healthy", which the page never contradicts); the check only when judged whole and the server says "healthy". In the verdict, liveness leads when the job stalled or a rank stopped; the detectors' sentence covers only the steps every rank's report reached and says when the judge is behind; a rank with no report or a non-healthy run state is said, never passed over; the verdict is never "healthy" alone, and with no incident says how many kinds were checked over which steps and how many were not. On the ribbon the judged rule is never drawn under steps not judged (the open stretch), and a rank whose attempts are not read yet, or could not be read, is said, since no notch there is not "no resume".

## Consequences

server/tests/page/views.test.mjs (around lines 41 and 123) checks that no view drawn as last known shows a check, a live dot or an unqualified judgement.

## Where

- server/ui/js/api.js
- server/ui/js/logic/checked.js
- server/ui/js/logic/freshness.js
- server/ui/js/logic/reports.js
- server/ui/js/logic/ribbon.js
- server/ui/js/logic/runs.js
- server/ui/js/logic/verdict.js
- server/ui/js/ribbon.js
- server/ui/js/run-data.js
