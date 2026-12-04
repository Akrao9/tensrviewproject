// The page's entry: the theme, the top bar, the hash routes and the reads again while a run is live.

import { h } from "./dom.js";
import { apiPath, read } from "./api.js";
import { ago, parseRoute } from "./logic.js";
import * as views from "./views/index.js";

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
let shown = null;
let timer = null;

function setCrumbs(items) {
  crumbs.replaceChildren(...items.map((item, at) => {
    const last = at === items.length - 1;
    const content = item.href && !last ? h("a", { href: item.href }, item.text) : h("span", { "aria-current": last ? "page" : null }, item.text);
    if (item.code) content.classList.add("code");
    return h("li", { title: item.title || null }, content);
  }));
}

// What a view tells the shell after each read: whether the run is live (read again every 5 s while the tab shows)
// and when it read.
function context(token) {
  return {
    crumbs: setCrumbs,
    current: () => shown === token,
    read: (live) => {
      if (shown !== token) return;
      token.live = live;
      token.readAt = Date.now();
      schedule();
    },
  };
}

function schedule() {
  clearTimeout(timer);
  timer = null;
  if (shown && shown.live && document.visibilityState === "visible") timer = setTimeout(() => refresh(shown), POLL_MS);
}

async function refresh(token) {
  if (shown !== token) return;
  await token.view.render(token.target, token.route, token.ctx, true);
}

async function show() {
  clearTimeout(timer);
  const route = parseRoute(location.hash);
  const view = views.forRoute(route);
  const token = { route, view, live: false, readAt: null };
  token.ctx = context(token);
  token.target = h("div", { class: "view" });
  shown = token;
  main.replaceChildren(token.target);
  await view.render(token.target, route, token.ctx, false);
  if (shown === token && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
}

window.addEventListener("hashchange", () => {
  window.scrollTo(0, 0);
  show();
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && shown && shown.live) refresh(shown);
  else schedule();
});

// The "read 3 s ago" lines count on by themselves.
setInterval(() => {
  const now = Date.now();
  for (const element of document.querySelectorAll("[data-read-ms]")) {
    element.textContent = "read " + ago(Number(element.getAttribute("data-read-ms")), now);
  }
}, 1000);

if (!location.hash) history.replaceState(null, "", "#/runs");
show();
