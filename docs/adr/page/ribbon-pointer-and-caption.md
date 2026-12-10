# Ribbon notches lie under the spans for the pointer and above them for the eye; the caption is restored from data-rest

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A resume notch and an incident span can overlap. The ribbon's caption says the span under the pointer or the focus, and the view can change the caption's resting text while a span is pointed at.

## Decision

Each notch is a place to point at and to tab to drawn under the spans (a span over it keeps the pointer), and its mark is drawn over them and takes no pointer. When the pointer or focus leaves a span, the caption is set from its data-rest attribute, read then, not from text saved when the pointer came, because the view may have changed it.

## Consequences

Reordering the layers, or caching the caption text, would steal the pointer from spans or restore a stale caption.

## Where

- server/ui/js/ribbon.js
