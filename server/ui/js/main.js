// The page's entry: the theme, the top bar, the hash routes and the reads again while a run is live.

import { h } from "./dom.js";
import { apiPath, read } from "./api.js";
import { parseRoute, retryDelay } from "./logic.js";
import * as views from "./views/index.js";
import { drawFreshness } from "./views/common.js";

const THEME_KEY = "tensorquill-theme";
const POLL_MS = 5000;

// --- theme ----------------------------------------------------------------------------------------------------

function chosenTheme() {
  const asked = new URLSearchParams(location.search).get("theme");
  if (asked === "dark" || asked === "light") return asked;
  try {
    const kept = localStorage.getItem(THEME_KEY);
    if (kept === "dark" || kept === "light") return kept;
  } catch (error) {
    // Storage refused (a private window): the system's preference holds.
  }
  return null;
}

function shownTheme() {
  const chosen = document.documentElement.getAttribute("data-theme");
  if (chosen) return chosen;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function setTheme(theme, keep) {
  if (theme) document.documentElement.setAttribute("data-theme", theme);
  else document.documentElement.removeAttribute("data-theme");
  if (keep) {
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (error) {
      // Not kept; this page still shows it.
    }
  }
  const button = document.getElementById("theme");
  const dark = shownTheme() === "dark";
  button.textContent = dark ? "Light" : "Dark";
  button.setAttribute("aria-pressed", String(dark));
  button.setAttribute("aria-label", dark ? "Use the light theme" : "Use the dark theme");
  window.dispatchEvent(new Event("tensorquill-theme"));
}

setTheme(chosenTheme(), false);
document.getElementById("theme").addEventListener("click", () => setTheme(shownTheme() === "dark" ? "light" : "dark", true));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => setTheme(chosenTheme(), false));

// --- the store's ID in the bar --------------------------------------------------------------------------------

read(apiPath("status")).then((status) => {
  const id = status && typeof status.store_id === "string" ? status.store_id : "";
  const store = document.getElementById("store");
  store.textContent = id ? "store " + id.slice(0, 8) : "";
  if (id) store.setAttribute("title", "Store " + id);
}, () => {});

// --- routes and reads -----------------------------------------------------------------------------------------

const main = document.getElementById("main");
const crumbs = document.getElementById("crumbs");
// The view shown: one owner of its reads and its timers. A view gives the shell what it must release when it is left
// (ctx.onTeardown); the shell calls that when the route changes, and drops any read that answers after.
let shown = null;


function setCrumbs(items) {
  crumbs.replaceChildren(...items.map((item, at) => {
    const last = at === items.length - 1;
    const content = item.href && !last ? h("a", { href: item.href }, item.text) : h("span", { "aria-current": last ? "page" : null }, item.text);
    if (item.code) content.classList.add("code");
    return h("li", { title: item.title || null }, content);
  }));
}

// What a view tells the shell after each read: that it read (and whether the run is live, read again every 5 s
// while the tab shows), or that a read failed: then the shell says so above the view, keeps what the view last drew,
// and tries again, 5 s after the first failure and twice as long after each next one, at most 30 s, until a read
// succeeds, whether or not the run was live.
function context(token) {
  const ctx = {
    crumbs: setCrumbs,
    current: () => shown === token && token.alive,
    read: (live) => {
      if (!ctx.current()) return;
      token.live = live;
      token.drawn = true;
      token.failures = 0;
      token.lastGood = Date.now();
      trouble(token, null);
      schedule(token, POLL_MS);
    },
    failedRead: (error) => {
      if (!ctx.current()) return;
      token.failures += 1;
      const wait = retryDelay(token.failures, POLL_MS);
      trouble(token, error, wait);
      schedule(token, wait);
    },
    onTeardown: (release) => token.teardowns.push(release),
  };
  return ctx;
}

function redrawFreshness(token) {
  const state = token.failures ? { failing: true, lastGood: token.lastGood } : null;
  for (const line of token.target.querySelectorAll(".freshness")) drawFreshness(line, state);
}

function trouble(token, error, wait) {
  redrawFreshness(token);
  if (!error) {
    token.trouble.hidden = true;
    token.trouble.textContent = "";
    return;
  }
  const what = error.path ? error.path + (error.status ? " answered " + error.status : " had no answer") : "a read failed";
  const last = token.lastGood ? "the last good read was at " + new Date(token.lastGood).toLocaleTimeString() : "no read has succeeded yet";
  token.trouble.textContent = "The server did not answer (" + what + "); trying again in " + Math.round(wait / 1000) + " s. What is shown is from before: " + last + ".";
  token.trouble.hidden = false;
}

function schedule(token, wait) {
  clearTimeout(token.timer);
  token.timer = null;
  if (!token.alive || document.visibilityState !== "visible") return;
  if (!token.live && !token.failures) return;
  token.timer = setTimeout(() => refresh(token), wait);
}

// One read at a time for a view: a refresh asked while one runs (the tab shown again, a timer) is dropped.
async function refresh(token) {
  if (!token.alive || token.reading) return;
  token.reading = true;
  try {
    await token.view.render(token.target, token.route, token.ctx, token.drawn);
  } finally {
    token.reading = false;
  }
}

function leave(token) {
  token.alive = false;
  clearTimeout(token.timer);
  for (const release of token.teardowns.splice(0)) {
    try {
      release();
    } catch (error) {
      // A view's release that fails leaves nothing the next view reads.
    }
  }
}

async function show() {
  if (shown) leave(shown);
  const route = parseRoute(location.hash);
  const view = views.forRoute(route);
  const token = { route, view, live: false, drawn: false, failures: 0, lastGood: null, alive: true, reading: false, timer: null,
    teardowns: [] };
  token.ctx = context(token);
  token.trouble = h("p", { class: "read-trouble", role: "status", hidden: true });
  token.target = h("div", { class: "view" });
  shown = token;
  main.replaceChildren(token.trouble, token.target);
  await refresh(token);
  if (shown === token && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
}

window.addEventListener("hashchange", () => {
  window.scrollTo(0, 0);
  show();
});
document.addEventListener("visibilitychange", () => {
  if (!shown) return;
  if (document.visibilityState === "visible" && (shown.live || shown.failures)) refresh(shown);
  else clearTimeout(shown.timer);
});

// The "read 3 s ago" line counts on by itself, and says the server is not answering while reads fail.
setInterval(() => {
  if (shown) redrawFreshness(shown);
}, 1000);

if (!location.hash) history.replaceState(null, "", "#/runs");
show();
