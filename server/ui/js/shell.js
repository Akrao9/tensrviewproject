import { h, reporter } from "./dom.js";
import { drawTroubleText, failureReport, retryDelay, troubleText } from "./logic.js";
import { drawFreshness, forgetDrawn, retimeLastKnownIn } from "./views/common.js";

export const POLL_MS = 5000;

export function makeShell(options) {
  const { main, crumbs, forRoute } = options;
  const visible = options.visible || (() => true);
  const clock = options.clock || ((ms) => new Date(ms).toLocaleTimeString());
  let shown = null;
  const report = reporter();
  const due = (token) => token.live || token.failures || token.drawFailures;

  function setCrumbs(items) {
    crumbs.replaceChildren(...items.map((item, at) => {
      const last = at === items.length - 1;
      const content = item.href && !last ? h("a", { href: item.href }, item.text) : h("span", { "aria-current": last ? "page" : null }, item.text);
      if (item.code) content.classList.add("code");
      return h("li", { title: item.title || null }, content);
    }));
  }

  function context(token) {
    const ctx = {
      crumbs: setCrumbs,
      current: () => shown === token && token.alive,
      read: (live) => {
        if (!ctx.current()) return;
        token.answered = true;
        token.live = live;
        token.drawn = true;
        token.failures = 0;
        token.drawFailures = 0;
        token.lastGood = Date.now();
        trouble(token, null);
        schedule(token, POLL_MS);
      },
      failedRead: (error) => {
        if (!ctx.current()) return;
        token.answered = true;
        token.failures += 1;
        const wait = retryDelay(token.failures, POLL_MS);
        schedule(token, wait);
        forgetDrawn();
        try {
          trouble(token, error, wait);
        } finally {
          if (token.drawn && typeof token.view.stale === "function") token.view.stale(token.target, { lastGood: token.lastGood });
        }
      },
      failedDraw: (error) => {
        if (!ctx.current()) return;
        token.drawFailures += 1;
        const wait = retryDelay(token.drawFailures, POLL_MS);
        schedule(token, wait);
        forgetDrawn();
        let kept = token.drawn;
        try {
          if (kept && typeof token.view.stale === "function") token.view.stale(token.target, { lastGood: token.lastGood, drawFailed: true });
        } catch (again) {
          report(failureReport("draw", again), again);
          kept = false;
          token.target.replaceChildren();
        } finally {
          redrawFreshness(token);
          token.trouble.textContent = drawTroubleText({ error, wait, lastGoodClock: token.lastGood ? clock(token.lastGood) : "", kept });
          token.trouble.hidden = false;
        }
      },
      onTeardown: (release) => token.teardowns.push(release),
    };
    return ctx;
  }

  function focusMark() {
    const had = document.activeElement;
    if (!had || had === main || !main.contains(had)) return null;
    return { tag: String(had.tagName).toLowerCase(), href: had.getAttribute ? had.getAttribute("href") : null };
  }

  function focusBack(mark) {
    if (!mark) return;
    const now = document.activeElement;
    if (now && now !== main && main.contains(now)) return;
    const again = mark.href === null ? null
      : Array.from(main.querySelectorAll(mark.tag)).find((element) => element.getAttribute("href") === mark.href);
    if (again) again.focus({ preventScroll: true });
    else if (main.focus) main.focus({ preventScroll: true });
  }

  function redrawFreshness(token) {
    const state = token.failures ? { failing: true, lastGood: token.lastGood }
      : token.drawFailures ? { failing: true, drawFailed: true, lastGood: token.lastGood } : null;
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
    if (!due(token)) return;
    token.timer = setTimeout(() => refresh(token), wait);
  }

  async function refresh(token) {
    if (!token.alive) return;
    if (token.reading) {
      token.pendingRefresh = true;
      return;
    }
    token.reading = true;
    token.pendingRefresh = false;
    const mark = focusMark();
    token.answered = false;
    try {
      await token.view.render(token.target, token.route, token.ctx, token.drawn);
    } catch (error) {
      if (!token.answered) token.ctx.failedRead(error);
      throw error;
    } finally {
      token.reading = false;
      if (token.alive) focusBack(mark);
      if (token.alive && token.pendingRefresh) {
        token.pendingRefresh = false;
        if (visible() && due(token)) refresh(token);
      }
    }
  }

  function leave(token) {
    token.alive = false;
    clearTimeout(token.timer);
    for (const release of token.teardowns.splice(0)) {
      try {
        release();
      } catch (error) {
        report(failureReport("release", error), error);
      }
    }
  }

  async function show(route) {
    if (shown) leave(shown);
    const view = forRoute(route);
    const token = { route, view, live: false, drawn: false, failures: 0, drawFailures: 0, lastGood: null, alive: true, reading: false, timer: null,
      teardowns: [] };
    token.ctx = context(token);
    token.trouble = h("p", { class: "read-trouble", role: "status", hidden: true });
    token.target = h("div", { class: "view" });
    shown = token;
    main.replaceChildren(token.trouble, token.target);
    await refresh(token);
    if (shown === token && main.focus && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
    return token;
  }

  return {
    show,
    shown: () => shown,
    refresh: () => shown && refresh(shown),
    pause: () => shown && clearTimeout(shown.timer),
    tick: () => {
      if (!shown) return;
      if ((shown.failures || shown.drawFailures) && typeof shown.lastGood === "number") retimeLastKnownIn(shown.target, shown.lastGood, Date.now());
      redrawFreshness(shown);
    },
    leave: () => shown && leave(shown),
  };
}
