import { ago, capital } from "./words.js";
import { stateWords } from "./ranks.js";

export function retryDelay(failures, poll) {
  return Math.min(30000, poll * Math.pow(2, Math.max(0, failures - 1)));
}

export function troubleText(options) {
  const { path, status, wait, lastGoodClock } = options;
  const what = path ? path + (status ? " answered " + status : " had no answer") : "a read failed";
  const last = lastGoodClock ? "the last good read was at " + lastGoodClock : "no read has succeeded yet";
  return "The server did not answer (" + what + "); trying again in " + Math.round(wait / 1000) + " s. What is shown is from before: " + last + ".";
}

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

export function lastKnownAge(lastGood, now) {
  return "read " + ago(lastGood, now);
}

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
