// The page's entry: the theme, the top bar, the hash routes and the reads again while a run is live.

import { apiPath, read } from "./api.js";
import { parseRoute } from "./logic.js";
import { makeShell } from "./shell.js";
import * as views from "./views/index.js";

const THEME_KEY = "tensorquill-theme";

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
const shell = makeShell({
  main,
  crumbs: document.getElementById("crumbs"),
  forRoute: views.forRoute,
  visible: () => document.visibilityState === "visible",
});

async function show() {
  const token = await shell.show(parseRoute(location.hash));
  if (shell.shown() === token && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
}

window.addEventListener("hashchange", () => {
  window.scrollTo(0, 0);
  show();
});
document.addEventListener("visibilitychange", () => {
  const token = shell.shown();
  if (!token) return;
  if (document.visibilityState === "visible" && (token.live || token.failures)) shell.refresh();
  else shell.pause();
});

// The "read 3 s ago" line counts on by itself, and says the server is not answering while reads fail.
setInterval(() => shell.tick(), 1000);

if (!location.hash) history.replaceState(null, "", "#/runs");
show();
