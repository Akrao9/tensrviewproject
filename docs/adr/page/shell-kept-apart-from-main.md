# The page shell is a module of its own, apart from main.js, so that a test can drive it with a stand-in document

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

server/ui/js/shell.js is the shell around the page views: one view shown at a time, one owner of its reads and timers, the read line above it that says when it read, and what happens when a read fails. main.js is the page entry: the theme and the listeners on the real document (visibilitychange, hashchange).

## Decision

The shell is kept apart from main.js. makeShell takes everything it needs from the document as options: `main` (the element the views draw in), `crumbs` (the breadcrumb list), `forRoute` (a route's view), `visible` (whether the tab shows; main.js passes document.visibilityState === "visible", the default is always true) and `clock` (a time's clock words; default toLocaleTimeString).

## Consequences

server/tests/page/views.test.mjs drives makeShell with the stand-in document of fake-dom.mjs. Code that needs the real browser document belongs in main.js, not in the shell.

## Where

- server/ui/js/shell.js
