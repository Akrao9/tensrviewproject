import { h, shape } from "../dom.js";
import { freshnessWords, isLastKnownText, retimeLastKnown } from "../logic.js";

export function freshness(state, live, note, stale) {
  const line = h("p", { class: "freshness", "data-freshness": JSON.stringify({ state: state || null, live: Boolean(live), note: note || "" }),
    "data-read-ms": String(Date.now()) });
  drawFreshness(line, stale ? Object.assign({ failing: true }, stale) : null);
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
  const drawFailed = Boolean(trouble && trouble.drawFailed);
  const lastGood = trouble && typeof trouble.lastGood === "number" ? trouble.lastGood : null;
  const words = freshnessWords({ state: given.state, live: given.live, note: given.note, readMs: Number(line.getAttribute("data-read-ms")),
    now: Date.now(), failing, drawFailed, lastGood, lastGoodClock: lastGood ? new Date(lastGood).toLocaleTimeString() : "" });
  line.replaceChildren(...(words.dot ? [h("span", { class: "live-dot", "aria-hidden": "true" })] : []), h("span", null, words.text));
}

export function markLastKnown(target) {
  const walk = (node, live) => {
    for (const child of node.children) {
      const inLive = live || child.hasAttribute("aria-live");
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

export function markShape(known, kind, label) {
  return shape(known.mark(kind), label);
}

export function liveDot(known, live) {
  return known.live(Boolean(live)) ? h("span", { class: "live-dot", "aria-hidden": "true" }) : null;
}

export function capital(text) {
  const word = String(text).split(/\s/)[0];
  if (word.includes("_") || word.includes(".")) return text;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function breakable(name) {
  const parts = String(name).split(".");
  const out = [];
  parts.forEach((part, at) => {
    out.push(at < parts.length - 1 ? part + "." : part);
    if (at < parts.length - 1) out.push(h("wbr"));
  });
  return out;
}

const drawn = new Map();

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

export function failed(target, headline, error) {
  const status = error && error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer";
  target.replaceChildren(
    h("h1", { class: "headline" }, headline),
    h("div", { class: "error", role: "alert" },
      h("p", null, h("span", { class: "code" }, error && error.path ? error.path : "the read"), " " + status + "."),
      error && error.message ? h("p", { class: "soft" }, error.message) : null),
  );
}
