# A view's release that fails is reported once on the console, and the page goes on leaving it

Status: accepted. Recorded Dec 10, 2026.

## Context

When the page leaves a view, the shell's leave() runs every release the view registered (ctx.onTeardown): its reader listeners, its theme listener, its chart and heatmap. Until Dec 10, 2026 a release that threw was caught with an empty catch, so a release that failed part-way could leave a listener, a timer or a chart attached without anyone knowing.

## Decision

The remaining releases still run and the next view is still shown, and each failure is reported with console.error, with the error, once per distinct failure (logic failureReport: where, the error's name and its message; the shell's own set of reported keys, dom.reporter), so leaving the same view again with the same failure does not flood the console. Nothing is said on the page: the view left is gone, so no drawing of it is left to be taken as current, and what a leftover listener of it does is held off by ctx.current(), which is false once the view is left.

## Consequences

Held by views.test.mjs: "a view's release that throws is reported once, the releases after it still run, and the next view shows".

## Where

- server/ui/js/shell.js
