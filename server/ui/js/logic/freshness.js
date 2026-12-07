// Reads and their age: when the page reads again after failed reads, the line of a failed read, the line above every
// view, and how a view drawn after its latest read failed says what was last known.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js and ranks.js, and must import no module listed after it in logic.js.

import { ago, capital } from "./words.js";
import { stateWords } from "./ranks.js";

// How long the page waits before reading again after `failures` failed reads in a row: the poll's own wait, twice as
// long after each next failure, at most 30 s.
export function retryDelay(failures, poll) {
  return Math.min(30000, poll * Math.pow(2, Math.max(0, failures - 1)));
}

// The line above a view when its latest read failed: which read, what the server answered, when it is tried again and
// when the last good read was.
export function troubleText(options) {
  const { path, status, wait, lastGoodClock } = options;
  const what = path ? path + (status ? " answered " + status : " had no answer") : "a read failed";
  const last = lastGoodClock ? "the last good read was at " + lastGoodClock : "no read has succeeded yet";
  return "The server did not answer (" + what + "); trying again in " + Math.round(wait / 1000) + " s. What is shown is from before: " + last + ".";
}

// A view drawn again after its latest read failed shows what was last known as last known: its lead says so with its
// age, no live dot shows and no check mark (a mark that was the check becomes the outline of no judgement now).
// Every standing a view draws passes through it (views/common.js markShape and liveDot draw the only marks and dots):
// a sentence that leads (lead), a fact or a note (fact), a mark (mark), a live dot (live).
export function lastKnown(stale, now) {
  if (!stale) return { stale: false, lead: (text) => text, fact: (text) => text, mark: (mark) => mark, live: (live) => live };
  const age = typeof stale.lastGood === "number" ? ", " + lastKnownAge(stale.lastGood, now) : "";
  return {
    stale: true,
    info: stale,
    now,
    lead: (text) => "Last known" + age + ": " + text,
    fact: (text) => (text ? text + " (last known" + age + ")" : text),
    mark: (mark) => (mark === "clear" || mark === "live" ? "unknown" : mark),
    live: () => false,
  };
}

// The age words of a last-known text ("read 15 s ago"), and the same text with its age brought up to now: the
// shell rewrites these each second inside the elements that hold them, never rebuilding the view.
export function lastKnownAge(lastGood, now) {
  return "read " + ago(lastGood, now);
}

// A caption that is an aria-live region while last known: the caption says "Last known:" with no age (so it is not
// announced again as the age moves), and the age is given apart, for an element outside the region.
export function captionLastKnown(text, known) {
  if (!known.stale) return { caption: text, age: "" };
  const info = known.info || {};
  return { caption: "Last known: " + text, age: typeof info.lastGood === "number" ? "Last known, " + lastKnownAge(info.lastGood, known.now) + "." : "" };
}

export function isLastKnownText(text) {
  return /last known, read/i.test(String(text));
}

export function retimeLastKnown(text, lastGood, now) {
  return String(text).replace(/(last known, )read (\d+ (s|min|h)|\d+ days) ago/gi, (all, lead) => lead + lastKnownAge(lastGood, now));
}

// The line above every view: when the page last read, and whether it is read again. While reads fail it says the
// server is not answering and when the last good read was, with no live dot.
export function freshnessWords(options) {
  const { state, live, readMs, now, failing, lastGood, lastGoodClock, note } = options;
  const lead = state ? capital(stateWords(state)) + ", " : "";
  if (failing) {
    const when = typeof lastGood === "number" ? "the last good read was at " + (lastGoodClock || "") + " (" + ago(lastGood, now) + ")" : "no read has succeeded yet";
    const known = state ? "; the run was " + stateWords(state) + " then" : "";
    return { dot: false, text: "The server is not answering; " + when + known + (note ? "; " + note : "") };
  }
  const text = (lead ? lead + "read " : "Read ") + ago(readMs, now) + (live ? ", read again every 5 s while this tab shows" : "") + (note ? "; " + note : "");
  return { dot: Boolean(live), text };
}
