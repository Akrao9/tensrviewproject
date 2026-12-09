// The view a location hash names, and the hash of a view.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports nothing, and must import nothing.

// --- routes ---------------------------------------------------------------------------------------------------

// The view a location hash names: #/runs, #/runs/<id>, #/runs/<id>/incidents/<key> (percent-encoded incidentKey), #/runs/<id>/ranks.
export function parseRoute(hash) {
  const path = String(hash || "").replace(/^#/, "");
  const parts = path.split("/").filter((part) => part !== "");
  let names;
  try {
    names = parts.map((part) => decodeURIComponent(part));
  } catch (error) {
    return { view: "missing", path };
  }
  if (names.length === 0 || (names.length === 1 && names[0] === "runs")) return { view: "runs" };
  if (names[0] !== "runs") return { view: "missing", path };
  const run = names[1];
  if (names.length === 2) return { view: "run", run };
  if (names.length === 3 && names[2] === "ranks") return { view: "ranks", run };
  if (names.length === 4 && names[2] === "incidents" && names[3]) {
    return { view: "incident", run, key: names[3] };
  }
  return { view: "missing", path };
}

export function routeHash(route) {
  const run = route.run === undefined ? "" : encodeURIComponent(route.run);
  if (route.view === "run") return ["#", "runs", run].join("/");
  if (route.view === "ranks") return ["#", "runs", run, "ranks"].join("/");
  if (route.view === "incident") return ["#", "runs", run, "incidents", encodeURIComponent(route.key)].join("/");
  return "#/runs";
}
