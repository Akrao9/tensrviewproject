# childNodes is read through Array.from, as a NodeList and not an array

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Element.childNodes is a NodeList, which has no filter or map. The page tests run against a stand-in document (server/tests/page/fake-dom.mjs) whose NodeList has only what a browser's has, so code that treats a NodeList as an array fails there as it fails in a browser.

## Decision

markLastKnown and retimeLastKnownIn read childNodes through Array.from before filtering; a text node is nodeType 3.

## Consequences

Calling array methods on childNodes directly would fail in the browser and in the stand-in document.

## Where

- server/ui/js/views/common.js
