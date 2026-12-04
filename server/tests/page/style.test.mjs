// The page's style sheet (server/ui/app.css). Its two themes: the dark tokens are written twice, once for a system that
// prefers dark and once for the theme button's choice, and the two must be alike; dark is black with neutral greys;
// every text colour is at least 4.5:1 (WCAG 2) on the ground and on the surface in both themes; and the figures in the
// style sheet's header comment are the ones the tokens give. The colours are read as a browser applies them: every
// rule of the sheet, in or out of a media query, by specificity and then order, so a later rule that sets a colour
// token again is read too (and refused). Also the theme button's and the store label's words, which main.js only
// renders from what logic.js returns. And the layout: no line of the runs list wider than a phone's screen, and the
// current page's crumb never cut while the run ID's can still shrink.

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

// Every rule of `css` in its order: its selectors, the media conditions around it and its declarations.
export function rules(css) {
  const text = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const found = [];
  const walk = (from, to, media) => {
    let at = from;
    while (at < to) {
      const open = text.indexOf("{", at);
      if (open < 0 || open >= to) break;
      const prelude = text.slice(at, open).trim();
      let depth = 1;
      let end = open + 1;
      for (; end < to && depth; end += 1) {
        if (text[end] === "{") depth += 1;
        if (text[end] === "}") depth -= 1;
      }
      if (prelude.startsWith("@media")) walk(open + 1, end - 1, [...media, prelude.slice(6).trim()]);
      else if (!prelude.startsWith("@")) {
        const body = text.slice(open + 1, end - 1);
        const declarations = body.split(";").map((part) => part.split(":")).filter((part) => part.length > 1)
          .map(([name, ...value]) => [name.trim(), value.join(":").trim()]);
        found.push({ selectors: prelude.split(",").map((one) => one.trim()), media, declarations, order: found.length });
      }
      at = end;
    }
  };
  walk(0, text.length, []);
  return found;
}

// The tokens that are colours: the theme's whole palette.
const COLOURS = ["--ground", "--surface", "--ink", "--soft", "--rule", "--invariant", "--anomaly", "--observation", "--clear", "--band", "--cursor"];
// The states a page can be in: the system's preference, the theme button's choice (none, light or dark) and a narrow
// window or not.
const STATES = ["light", "dark"].flatMap((system) => [null, "light", "dark"].flatMap((chosen) => [false, true].map((narrow) => ({ system, chosen, narrow }))));

function mediaHolds(condition, state) {
  if (/prefers-color-scheme:\s*dark/.test(condition)) return state.system === "dark";
  if (/prefers-color-scheme:\s*light/.test(condition)) return state.system === "light";
  if (/max-width/.test(condition)) return state.narrow;
  if (/min-width/.test(condition)) return !state.narrow;
  return true; // any other condition (reduced motion, print) is taken to hold: a colour set there is read
}

// The specificity of a selector on the root (each :root, attribute and :not's attribute one class's worth), or null
// when `selector` does not match the root in `state`.
function rootMatch(selector, state) {
  const whole = selector.match(/^:root((?:\[data-theme="(?:light|dark)"\]|:not\(\[data-theme="(?:light|dark)"\]\))*)$/);
  if (!whole) return null;
  let weight = 1;
  for (const part of whole[1].matchAll(/(:not\()?\[data-theme="(light|dark)"\]/g)) {
    weight += 1;
    if (Boolean(part[1]) === (state.chosen === part[2])) return null;
  }
  return weight;
}

// The colour tokens in `state` as the cascade gives them, and the rules that set one of them there.
export function cascade(css, state) {
  const applied = [];
  for (const rule of rules(css)) {
    if (!rule.media.every((condition) => mediaHolds(condition, state))) continue;
    const weights = rule.selectors.map((selector) => rootMatch(selector, state)).filter((weight) => weight !== null);
    if (!weights.length) continue;
    applied.push({ rule, weight: Math.max(...weights) });
  }
  applied.sort((a, b) => a.weight - b.weight || a.rule.order - b.rule.order);
  const values = {};
  const setters = [];
  for (const { rule } of applied) {
    const colours = rule.declarations.filter(([name]) => COLOURS.includes(name));
    if (colours.length) setters.push(rule.selectors.join(", "));
    for (const [name, value] of colours) values[name] = value;
  }
  return { values, setters };
}

function shownTheme(state) {
  return state.chosen || state.system;
}

// The light and the dark palettes as a browser applies them, once checked that every state of a theme gives the same.
function palettes() {
  const found = {};
  for (const state of STATES) {
    const theme = shownTheme(state);
    const { values } = cascade(CSS, state);
    const said = JSON.stringify(values);
    if (!(theme in found)) found[theme] = { values, said, state };
    check(found[theme].said === said, theme + " differs between " + JSON.stringify(found[theme].state) + " and " + JSON.stringify(state) + ": " +
      found[theme].said + " and " + said);
  }
  return { light: found.light.values, dark: found.dark.values };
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
  return selector === LIGHT ? palettes().light : palettes().dark;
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

  "the colour tokens are set by the light block and one dark block for each state, and by no other rule"() {
    const outside = rules(CSS).filter((rule) => rule.declarations.some(([name]) => COLOURS.includes(name)))
      .filter((rule) => rule.selectors.some((selector) => !/^:root/.test(selector)));
    check(!outside.length, "a colour token set off the root: " + outside.map((rule) => rule.selectors.join(", ")).join(" | "));
    for (const state of STATES) {
      const { setters } = cascade(CSS, state);
      const want = [LIGHT, ...(state.system === "dark" && state.chosen !== "light" ? [SYSTEM_DARK] : []), ...(state.chosen === "dark" ? [CHOSEN_DARK] : [])];
      check(JSON.stringify(setters) === JSON.stringify(want), "in " + JSON.stringify(state) + " the colours are set by " + setters.join(" then ") +
        ", not " + want.join(" then "));
    }
    const { light, dark } = palettes();
    check(COLOURS.filter((name) => name !== "--cursor").every((name) => name in light && name in dark), "every colour in both themes");
  },

  "dark is black, and its ground, surface, rule and text greys have no tint"() {
    const dark = theme(CHOSEN_DARK);
    check(dark["--ground"] === "#000000", "the dark ground is black: " + dark["--ground"]);
    for (const name of ["--ground", "--surface", "--rule", "--ink", "--soft"]) check(neutral(dark[name]), name + " is not a neutral grey: " + dark[name]);
    check(dark["--cursor"] === "var(--soft)", "the chart's cursor line takes the dark soft grey: " + dark["--cursor"]);
    check(!("--cursor" in theme(LIGHT)), "the light theme keeps uPlot's own cursor colour");
  },

  "every text colour is at least 4.5:1 on the ground and on the surface in both themes"() {
    // Each state on its own, as the cascade gives its colours, so a ratio under 4.5 is named even where the states agree.
    for (const state of STATES) {
      const t = cascade(CSS, state).values;
      for (const [name, token] of Object.entries(TEXT)) {
        for (const under of ["--ground", "--surface"]) {
          const ratio = contrast(t[token], t[under]);
          check(ratio >= 4.5, JSON.stringify(state) + " " + name + " on " + under + " is " + ratio.toFixed(2) + ":1");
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

  "the current page's crumb after a run's keeps its words, and the run ID's takes the ellipsis"() {
    // With the button reading "Theme: dark", a 75-character run ID left "Ranks" and "Incident" cut at 1280 px as well
    // as the ID, in Chromium, WebKit and Firefox: every crumb shrank alike. The first crumb (Runs) and a last crumb from
    // the third on keep their size; a run ID, the middle crumb or the last of two, is the one that shrinks.
    const rule = (selector) => rules(CSS).find((one) => one.media.length === 0 && one.selectors.includes(selector));
    const value = (selector, name) => { const found = rule(selector); const pair = found && found.declarations.find(([key]) => key === name); return pair && pair[1]; };
    check(value(".crumbs li", "min-width") === "0" && value(".crumbs li", "overflow") === "hidden" && value(".crumbs li", "text-overflow") === "ellipsis",
      "a crumb may shrink, with an ellipsis");
    check(value(".crumbs li:first-child", "flex-shrink") === "0", "the first crumb keeps its words");
    check(value(".crumbs li:nth-child(n+3):last-child", "flex-shrink") === "0", "the current page's crumb after a run's keeps its words");
    check(!rules(CSS).some((one) => one.selectors.some((selector) => /\.crumbs li(:last-child|:nth-child\(2\))?$/.test(selector) && selector !== ".crumbs li") &&
      one.declarations.some(([key, v]) => key === "flex-shrink" && v === "0")), "the run ID's crumb may still shrink");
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
    // What the page shows: every textContent, aria-label and title main.js sets is a key of what a logic.js function
    // returned (`const words = themeButton(...)`, then `words.text`), never a string, a name or an expression of its own.
    const imported = code.match(/^import \{([^}]*)\} from "\.\/logic\.js";$/m);
    check(imported, "main.js imports from logic.js");
    const fromLogic = new Set(imported[1].split(",").map((name) => name.trim()));
    const results = new Set([...code.matchAll(/\bconst (\w+) = (\w+)\(/g)].filter((m) => fromLogic.has(m[2])).map((m) => m[1]));
    const shown = [...code.matchAll(/\.textContent\s*\+?=\s*([^;]+);/g)].map((m) => m[1].trim())
      .concat([...code.matchAll(/\.setAttribute\(\s*"(?:aria-label|title)"\s*,\s*([^;]+)\);/g)].map((m) => m[1].trim()));
    check(shown.length >= 4, "the button's words, its label, the store's words and title found: " + shown.join(" | "));
    const own = shown.filter((value) => !(/^(\w+)\.\w+$/.test(value) && results.has(value.split(".")[0])));
    check(!own.length, "shown in main.js, not taken from what logic.js returned: " + own.join(" | "));
    const other = code.match(/innerText|innerHTML|outerHTML|insertAdjacent|createTextNode|\.append\(|\.prepend\(|\.title\s*=|\.ariaLabel|textContent\s*\+=/);
    check(!other, "main.js writes to the page another way: " + (other && other[0]));
    // The strings left: names, events, element IDs, and "dark" and "light" as data-theme and stored values.
    const plain = code.replace(/getElementById\("\w+"\)/g, "getElementById()");
    const allowed = new Set(["./api.js", "./logic.js", "./shell.js", "./views/index.js", "tensorquill-theme", "theme", "dark", "light",
      "(prefers-color-scheme: dark)", "data-theme", "aria-pressed", "aria-label", "click", "change", "status", "title",
      "visible", "hashchange", "visibilitychange", "#/runs", ""]);
    const words = [...plain.matchAll(/"([^"\\]*)"/g)].map((m) => m[1]).filter((text) => !allowed.has(text));
    check(!words.length, "words written in main.js, not in logic.js: " + words.join(" | "));
    check(!/'[^']*[a-z]{3}[^']*'|`[^`]*[a-z]{3}/i.test(code.replace(/"[^"]*"/g, "")), "no other quotes in main.js");
  },
};
