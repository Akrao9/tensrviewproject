// The page's style sheet (server/ui/app.css). Its two themes: the dark tokens are written twice, once for a system that prefers dark
// and once for the theme button's choice, and the two must be alike; dark is black with neutral greys; every text
// colour is at least 4.5:1 (WCAG 2) on the ground and on the surface in both themes; and the figures in the style
// sheet's header comment are the ones the tokens give. Also the theme button's and the store label's words, which
// main.js only renders. And the narrow layout: no line of the runs list wider than a phone's screen.

import { readFileSync } from "node:fs";

import * as L from "../../ui/js/logic.js";

const CSS = readFileSync(new URL("../../ui/app.css", import.meta.url), "utf8");
const MAIN = readFileSync(new URL("../../ui/js/main.js", import.meta.url), "utf8");

function check(ok, what) {
  if (!ok) throw new Error(what);
}

// The custom properties of the rule whose selector is `selector`, in their order, from `css`.
export function tokens(css, selector) {
  const at = css.indexOf(selector + " {");
  check(at >= 0, "no rule " + selector);
  const body = css.slice(at + selector.length + 2, css.indexOf("}", at));
  return [...body.matchAll(/^\s*(--[a-z-]+):\s*([^;]+);/gm)].map((m) => [m[1], m[2].trim()]);
}

export function luminance(hex) {
  const parts = [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)));
  return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2];
}

export function contrast(a, b) {
  const [x, y] = [luminance(a), luminance(b)];
  return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
}

function neutral(hex) {
  return /^#[0-9a-fA-F]{6}$/.test(hex) && hex.slice(1, 3) === hex.slice(3, 5) && hex.slice(3, 5) === hex.slice(5, 7);
}

const LIGHT = ":root";
const SYSTEM_DARK = ':root:not([data-theme="light"])';
const CHOSEN_DARK = ':root[data-theme="dark"]';
// The text colours, as the header comment names them.
const TEXT = { ink: "--ink", "ink-soft": "--soft", crimson: "--invariant", amber: "--anomaly", indigo: "--observation", teal: "--clear" };

function theme(selector) {
  return Object.fromEntries(tokens(CSS, selector));
}

export const tests = {
  "the dark theme is written alike in its two blocks: the system's preference and the button's choice"() {
    const system = tokens(CSS, SYSTEM_DARK);
    const chosen = tokens(CSS, CHOSEN_DARK);
    check(system.length >= 10, "the system's dark block read: " + JSON.stringify(system));
    check(JSON.stringify(system) === JSON.stringify(chosen), "the two dark blocks differ: " + JSON.stringify(system) + " and " + JSON.stringify(chosen));
    check(CSS.indexOf("@media (prefers-color-scheme: dark)") < CSS.indexOf(SYSTEM_DARK + " {"), "the system's block sits in the media query");
    const scheme = (selector) => /color-scheme: dark;/.test(CSS.slice(CSS.indexOf(selector + " {"), CSS.indexOf("}", CSS.indexOf(selector + " {"))));
    check(scheme(SYSTEM_DARK) && scheme(CHOSEN_DARK), "both dark blocks set color-scheme: dark, which heatmap.js reads");
  },

  "dark is black, and its ground, surface, rule and text greys have no tint"() {
    const dark = theme(CHOSEN_DARK);
    check(dark["--ground"] === "#000000", "the dark ground is black: " + dark["--ground"]);
    for (const name of ["--ground", "--surface", "--rule", "--ink", "--soft"]) check(neutral(dark[name]), name + " is not a neutral grey: " + dark[name]);
    check(dark["--cursor"] === "var(--soft)", "the chart's cursor line takes the dark soft grey: " + dark["--cursor"]);
    check(!("--cursor" in theme(LIGHT)), "the light theme keeps uPlot's own cursor colour");
  },

  "every text colour is at least 4.5:1 on the ground and on the surface in both themes"() {
    for (const selector of [LIGHT, CHOSEN_DARK]) {
      const t = theme(selector);
      for (const [name, token] of Object.entries(TEXT)) {
        for (const under of ["--ground", "--surface"]) {
          const ratio = contrast(t[token], t[under]);
          check(ratio >= 4.5, selector + " " + name + " on " + under + " is " + ratio.toFixed(2) + ":1");
        }
      }
    }
  },

  "the header comment's contrast figures are the tokens' own"() {
    const comment = CSS.slice(0, CSS.indexOf("*/")).replace(/\s+/g, " ");
    for (const [word, selector] of [["light", LIGHT], ["dark", CHOSEN_DARK]]) {
      const t = theme(selector);
      const said = comment.slice(comment.indexOf(" " + word + " ink "));
      for (const [name, token] of Object.entries(TEXT)) {
        const found = said.match(new RegExp("[ ,;]" + name + " ([0-9.]+) and ([0-9.]+)"));
        check(found, word + " " + name + " not in the header comment");
        [found[1], found[2]].forEach((figure, at) => {
          const digits = (figure.split(".")[1] || "").length;
          const ratio = contrast(t[token], t[at ? "--surface" : "--ground"]);
          check(ratio.toFixed(digits) === figure, word + " " + name + ": the comment says " + figure + ", the tokens give " + ratio.toFixed(3));
        });
      }
    }
  },

  "on a narrow screen the runs list's incidents cell wraps its words, so a long reason is not wider than the page"() {
    // At 390 px the reason a run has no counts (the server says degraded: ...) stayed on one line, 405 px past the
    // screen's edge in Chromium, WebKit and Firefox alike, until the cell was let wrap.
    const narrow = CSS.slice(CSS.indexOf("@media (max-width: 760px)"));
    const rule = narrow.match(/table\.runs td\[data-label\] \.counts \{([^}]*)\}/);
    check(rule, "the narrow rule for the incidents cell");
    check(/white-space: normal;/.test(rule[1]) && /flex-wrap: wrap;/.test(rule[1]), "the narrow incidents cell wraps: " + rule[1]);
  },

  "on a narrow screen the breadcrumbs take a line of their own under the brand and the theme button"() {
    // With the button reading "Theme: dark" (about 100 px), the crumbs left beside it at 390 px were cut to "th…" and
    // "I…" in Chromium; on a line of their own they read whole.
    const narrow = CSS.slice(CSS.indexOf("@media (max-width: 760px)"));
    const bar = narrow.match(/\.bar-in \{([^}]*)\}/);
    const crumbs = narrow.match(/\.crumbs \{([^}]*)\}/);
    check(bar && /flex-wrap: wrap;/.test(bar[1]), "the narrow bar wraps");
    check(crumbs && /order: 3;/.test(crumbs[1]) && /flex-basis: 100%;/.test(crumbs[1]), "the narrow crumbs fill a line after the button");
  },

  "the theme button names the theme shown, says what a press does and reads pressed in dark"() {
    const dark = L.themeButton("dark");
    const light = L.themeButton("light");
    check(dark.text === "Theme: dark" && light.text === "Theme: light", "the words: " + dark.text + " | " + light.text);
    check(dark.label === "Theme: dark. Use the light theme" && light.label === "Theme: light. Use the dark theme", "the labels");
    check(dark.label.startsWith(dark.text) && light.label.startsWith(light.text), "the label holds the words shown");
    check(dark.pressed === "true" && light.pressed === "false", "pressed in dark only");
    const store = L.storeLabel("9a5d15e615fab06bb6f14662a9bfca22");
    check(store.text === "store 9a5d15e6" && store.title === "Store 9a5d15e615fab06bb6f14662a9bfca22", "the store label: " + JSON.stringify(store));
    check(JSON.stringify([L.storeLabel(""), L.storeLabel(null), L.storeLabel(7)]) === JSON.stringify([{ text: "", title: null }, { text: "", title: null }, { text: "", title: null }]),
      "no store ID, no label");
  },

  "main.js writes no words of its own: the button's and the store's come from logic.js"() {
    const code = MAIN.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
    const allowed = new Set(["./api.js", "./logic.js", "./shell.js", "./views/index.js", "tensorquill-theme", "theme", "dark", "light",
      "(prefers-color-scheme: dark)", "data-theme", "aria-pressed", "aria-label", "click", "change", "status", "store", "title",
      "main", "crumbs", "visible", "hashchange", "visibilitychange", "#/runs", ""]);
    const own = [...code.matchAll(/"([^"\\]*)"/g)].map((m) => m[1]).filter((text) => !allowed.has(text));
    check(!own.length, "words written in main.js, not in logic.js: " + own.join(" | "));
    check(!/'[^']*[a-z]{3}[^']*'|`[^`]*[a-z]{3}/i.test(code.replace(/"[^"]*"/g, "")), "no other quotes in main.js");
  },
};
