// The incident view: built in a later change; this one says so.

import { h } from "../dom.js";

export async function render(target, route, ctx) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }]);
  target.replaceChildren(h("p", { class: "loading" }, "This view is not built yet."));
  ctx.read(false);
}
