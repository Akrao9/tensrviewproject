# Text from a run enters the page only as text

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Any local process can write a run, so a run ID, a parameter's name or a sentence is untrusted.

## Decision

server/ui/js/dom.js builds elements so that text from a run goes in only as text nodes or attribute values: nothing parses markup, and no handler or style is ever set from a string.

## Consequences

Any innerHTML-style shortcut, or an attribute that takes code (an on* handler, style from a string), would open the page to injection from a run.

## Where

- server/ui/js/dom.js
