// Pieces every view shares: the line that says how fresh the page is, the error state and the loading state.

import { h, shape } from "../dom.js";
import { freshnessWords, isLastKnownText, retimeLastKnown } from "../logic.js";

// The line above every view, its words and its live dot from logic.freshnessWords. The shell draws it again every
// second, and at once when a read fails (`trouble`: {failing, lastGood}), so it never says live while reads fail.
export function freshness(state, live, note, stale) {
  const line = h("p", { class: "freshness", "data-freshness": JSON.stringify({ state: state || null, live: Boolean(live), note: note || "" }),
    "data-read-ms": String(Date.now()) });
  drawFreshness(line, stale ? { failing: true, lastGood: stale.lastGood } : null);
  return line;
}

export function drawFreshness(line, trouble) {
  let given = {};
  try {
    given = JSON.parse(line.getAttribute("data-freshness") || "{}");
  } catch (error) {
    given = {};
  }
  const failing = Boolean(trouble && trouble.failing);
  const lastGood = trouble && typeof trouble.lastGood === "number" ? trouble.lastGood : null;
  const words = freshnessWords({ state: given.state, live: given.live, note: given.note, readMs: Number(line.getAttribute("data-read-ms")),
    now: Date.now(), failing, lastGood, lastGoodClock: lastGood ? new Date(lastGood).toLocaleTimeString() : "" });
  line.replaceChildren(...(words.dot ? [h("span", { class: "live-dot", "aria-hidden": "true" })] : []), h("span", null, words.text));
}

// After a view is drawn as last known: the elements whose own text is a last-known text get data-last-known, so that
// each second's tick can bring their age up to now in place (focus, hover and the elements stay as they are). Text
// inside an aria-live region is left out: a live region is announced once, when the view enters the last-known state.
export function markLastKnown(target) {
  const walk = (node, live) => {
    for (const child of node.children) {
      const inLive = live || child.hasAttribute("aria-live");
      // childNodes is a NodeList, not an array: read through Array.from (a text node is nodeType 3).
      const own = Array.from(child.childNodes).filter((sub) => sub.nodeType === 3).map((sub) => sub.textContent).join("");
      if (!inLive && isLastKnownText(own)) child.setAttribute("data-last-known", "");
      walk(child, inLive);
    }
  };
  walk(target, false);
}

export function retimeLastKnownIn(target, lastGood, now) {
  for (const element of target.querySelectorAll("[data-last-known]")) {
    for (const text of Array.from(element.childNodes)) {
      if (text.nodeType === 3) {
        const next = retimeLastKnown(text.textContent, lastGood, now);
        if (next !== text.textContent) text.textContent = next;
      }
    }
  }
}

// The only ways a view draws a class's mark or a live dot: through the view's logic.lastKnown, so that a view drawn
// as last known can show neither a check nor a live dot (a source test holds the views to these).
export function markShape(known, kind, label) {
  return shape(known.mark(kind), label);
}

export function liveDot(known, live) {
  return known.live(Boolean(live)) ? h("span", { class: "live-dot", "aria-hidden": "true" }) : null;
}

// A sentence's first letter in capital, unless its first word is a name from the code (it has an underscore).
export function capital(text) {
  const word = String(text).split(/\s/)[0];
  if (word.includes("_") || word.includes(".")) return text;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// A dotted name with places to break after each dot, so a long module path wraps at its parts.
export function breakable(name) {
  const parts = String(name).split(".");
  const out = [];
  parts.forEach((part, at) => {
    out.push(at < parts.length - 1 ? part + "." : part);
    if (at < parts.length - 1) out.push(h("wbr"));
  });
  return out;
}

// What a view last drew for a route, so a read again that finds the same data only says when it read (the page is not
// rebuilt: focus, selection, folds and the chart stay as they are).
const drawn = new Map();

// After a failed read the next good one draws every view whole again.
export function forgetDrawn() {
  drawn.clear();
}

export function unchanged(target, key, data) {
  const text = JSON.stringify(data);
  const same = drawn.get(key) === text && target.childElementCount > 0;
  drawn.set(key, text);
  if (same) {
    for (const line of target.querySelectorAll(".freshness")) {
      line.setAttribute("data-read-ms", String(Date.now()));
      drawFreshness(line, null);
    }
  }
  return same;
}

export function loading(target, text) {
  target.replaceChildren(h("p", { class: "loading", role: "status" }, text));
}

// The error state: which read failed, with the HTTP status the server gave and its own words.
export function failed(target, headline, error) {
  const status = error && error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer";
  target.replaceChildren(
    h("h1", { class: "headline" }, headline),
    h("div", { class: "error", role: "alert" },
      h("p", null, h("span", { class: "code" }, error && error.path ? error.path : "the read"), " " + status + "."),
      error && error.message ? h("p", { class: "soft" }, error.message) : null),
  );
}
