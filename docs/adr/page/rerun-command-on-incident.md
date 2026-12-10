# The incident view's Rerun command records the whole rank, uses a <store> placeholder, and is withheld for shell-unsafe run IDs

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The command is `python -m tensorquill <run folder> --rank N --rerun FILE` (evidence.py's main). It has no option for a range of steps. The page does not know where the store is.

## Decision

rerunCommand shows the command on an incident with "<store>" standing for the store's folder; the recording holds every stored step of the rank and the incident's steps are said in words. A run ID that a shell would read as more than a word (anything outside [A-Za-z0-9._-]), or as a folder of its own ("." and ".."), gets no command. `ranks` are the incident's own ranks when it names several.

## Consequences

server/README.md states the same limits. A step-range option in the CLI would let the command record only the incident's steps.

## Where

- server/ui/js/logic/incidents.js
