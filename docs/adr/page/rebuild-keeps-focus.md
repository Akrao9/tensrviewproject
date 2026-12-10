# A rebuild of a view gives the focus back to the same element, the same link, or the view, never the body

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A read again rebuilds a view when what it read changed, or after a failure.

## Decision

Before render the shell notes what has the focus inside main (its tag and href, focusMark). After, if the focus is no longer inside the view, it goes back to the same element if it is still there, else to the element of the same kind with the same address (a link to the same incident, by its key in the address), else to the view's own container (main), so that a rebuild never drops the focus to the body. When a view is first shown, main takes the focus only while that view is still the one shown and the focus is not already inside it.

## Consequences

Held by views.test.mjs "a rebuild gives the focus back to the same incident link, or to the view" and "the shell focuses a view only while it is the one shown".

## Where

- server/ui/js/shell.js
