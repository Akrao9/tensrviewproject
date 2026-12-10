# Views show standings decided elsewhere: rank states as the server serves them, and one rule for the run verdict and the runs list mark

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every mark, caption and fact the page shows is decided in logic and the views only render (views.test.mjs "no view decides a mark, a caption or a fact itself").

## Decision

The ranks view shows each rank's state in the server's words, from the run's status as served; none is made up in the view. The run view's verdict and the runs list's mark come from one rule (logic.runStanding, through verdictLines and rowView): liveness leads when the job stalled or a rank stopped, the server's run state is never contradicted, and the detectors' range is the judged one.

## Consequences

A change to how a run's standing reads is made once, in logic, and both views follow it.

## Where

- server/ui/js/views/ranks.js
- server/ui/js/views/run.js
- server/ui/js/views/runs.js
