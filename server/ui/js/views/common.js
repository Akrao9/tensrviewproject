// Pieces every view shares: the line that says how fresh the page is, the error state and the loading state.

import { h } from "../dom.js";
import { stateWords } from "../logic.js";

export function freshness(state, live, note) {
  const line = h("p", { class: "freshness" });
  if (live) line.append(h("span", { class: "live-dot", "aria-hidden": "true" }));
  const words = h("span", null, (state ? capital(stateWords(state)) + ", read " : "Read "),
    h("span", { "data-read-ms": String(Date.now()) }, "0 s ago"), live ? ", read again every 5 s while this tab shows" : "",
    note ? "; " + note : "");
  line.append(words);
  return line;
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

export function unchanged(target, key, data) {
  const text = JSON.stringify(data);
  const same = drawn.get(key) === text && target.childElementCount > 0;
  drawn.set(key, text);
  if (same) {
    for (const element of target.querySelectorAll("[data-read-ms]")) {
      element.setAttribute("data-read-ms", String(Date.now()));
      element.textContent = "0 s ago";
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
