// The shell around the views: one view shown at a time, one owner of its reads and timers, the line above it that says
// when it read, and what happens when a read fails. Kept apart from main.js (the page's theme and its listeners) so
// that a test can drive it with a stand-in document.

import { h } from "./dom.js";
import { retryDelay, troubleText } from "./logic.js";
import { drawFreshness, forgetDrawn, retimeLastKnownIn } from "./views/common.js";

export const POLL_MS = 5000;

// `main` is the element the views draw in, `crumbs` the breadcrumb's list, `forRoute` gives a route's view,
// `visible` says whether the tab shows (document.visibilityState), `clock` gives a time's clock words.
export function makeShell(options) {
  const { main, crumbs, forRoute } = options;
  const visible = options.visible || (() => true);
  const clock = options.clock || ((ms) => new Date(ms).toLocaleTimeString());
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
  // while the tab shows), or that a read failed: then the shell says so above the view, draws the view again as last
  // known (its own `stale`: no live dot, no check, its lead with its age), draws the read line as not answering, and
  // tries again, 5 s after the first failure and twice as long after each next one, at most 30 s, until a read
  // succeeds, whether or not the run was live; the first good read after draws the view whole again.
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
        // The next good read draws the view whole, whatever it reads.
        forgetDrawn();
        if (token.drawn && typeof token.view.stale === "function") token.view.stale(token.target, { lastGood: token.lastGood });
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
    token.trouble.textContent = troubleText({ path: error.path, status: error.status, wait, lastGoodClock: token.lastGood ? clock(token.lastGood) : "" });
    token.trouble.hidden = false;
  }

  function schedule(token, wait) {
    clearTimeout(token.timer);
    token.timer = null;
    if (!token.alive || !visible()) return;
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

  async function show(route) {
    if (shown) leave(shown);
    const view = forRoute(route);
    const token = { route, view, live: false, drawn: false, failures: 0, lastGood: null, alive: true, reading: false, timer: null,
      teardowns: [] };
    token.ctx = context(token);
    token.trouble = h("p", { class: "read-trouble", role: "status", hidden: true });
    token.target = h("div", { class: "view" });
    shown = token;
    main.replaceChildren(token.trouble, token.target);
    await refresh(token);
    // Focus goes to the view only when it is still the one shown and holds no focus of its own.
    if (shown === token && main.focus && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
    return token;
  }

  return {
    show,
    shown: () => shown,
    refresh: () => shown && refresh(shown),
    pause: () => shown && clearTimeout(shown.timer),
    // Each second: the read line, and the age inside a last-known view's own elements (logic.retimeLastKnown); the
    // view is not rebuilt, so focus, hover and its live region stay as they are.
    tick: () => {
      if (!shown) return;
      if (shown.failures && typeof shown.lastGood === "number") retimeLastKnownIn(shown.target, shown.lastGood, Date.now());
      redrawFreshness(shown);
    },
    leave: () => shown && leave(shown),
  };
}
