# The page's logic is pure functions in logic/ modules, imported in a fixed order through logic.js; the views only draw

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The page must never read healthier than its data, and that is only checkable if every mark, caption and sentence is decided where a test can reach it without a browser.

## Decision

server/ui/js/logic.js and the 16 modules under server/ui/js/logic/ hold the page's logic that can be wrong as pure functions and tables: no DOM, no fetch, no clock read (the time is passed in). server/tests/page/logic.test.mjs holds them; the views only draw what they return. logic.js gives every name the page's other modules and the tests import; the names of the modules under logic/ are given from there, one module a concern, each listed after every module it imports. A module imports only modules listed before it: words.js, routes.js and top-bar.js import nothing (every other module may import words.js); kinds.js imports words.js only; ranks.js imports words.js only and no module that reads incidents or reports; reports.js imports words.js only and no module that reads incidents, ranks' states or the verdict; heatmap-colour.js and heatmap-layout.js import words.js only and not each other or heatmap.js; heatmap.js imports words.js, heatmap-colour.js and heatmap-layout.js and no logic module imports it; incidents.js imports words.js, kinds.js and ranks.js; checked.js imports words.js, kinds.js and reports.js; freshness.js imports words.js and ranks.js; ribbon.js imports words.js, kinds.js, incidents.js and reports.js; series.js imports words.js, kinds.js and incidents.js; verdict.js (the run's verdict, one rule for every view) imports words.js, kinds.js, ranks.js, incidents.js and reports.js; runs.js imports words.js, reports.js, verdict.js and freshness.js and no logic module imports it. Names shared among the logic modules only (rankedOf in heatmap-layout.js; omittedWords and upToDate in reports.js; capital, finite, rankList and trimZeros in words.js) are exported from their module but deliberately not given by logic.js.

## Consequences

server/tests/page/views.test.mjs fails when a view decides a mark. sdk/tests/test_ui_page.py checks that every module behind logic.js's re-exports is reachable and served, not the import order. A new module must also be added to server/src/page.rs's FILES.

## Where

- server/ui/js/logic.js
- server/ui/js/logic/checked.js
- server/ui/js/logic/freshness.js
- server/ui/js/logic/heatmap-colour.js
- server/ui/js/logic/heatmap-layout.js
- server/ui/js/logic/heatmap.js
- server/ui/js/logic/incidents.js
- server/ui/js/logic/ranks.js
- server/ui/js/logic/reports.js
- server/ui/js/logic/ribbon.js
- server/ui/js/logic/routes.js
- server/ui/js/logic/runs.js
- server/ui/js/logic/series.js
- server/ui/js/logic/top-bar.js
- server/ui/js/logic/verdict.js
- server/ui/js/logic/words.js
