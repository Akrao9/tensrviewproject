// Reads of the read API, every one relative to the page's own URL ("./v1/..."), so the page works under a proxy's
// path prefix. GET only.

export class ReadFailure extends Error {
  constructor(path, status, code, message) {
    super(message || "the read did not answer");
    this.path = path;
    this.status = status;
    this.code = code || "";
  }
}

// A path under the page: each part given is percent-encoded, so a run ID is never read as more than one part.
export function apiPath(...parts) {
  return "./v1/" + parts.map((part) => encodeURIComponent(String(part))).join("/");
}

// The JSON at `path`; null for a 404 when `missing` allows it. A failure names the path and the status; an answer of
// 200 whose body does not parse is one.
export async function read(path, options) {
  const missing = Boolean(options && options.missing);
  let answer;
  try {
    // Given up after 20 s (a server stopped, a connection left half open by a sleep): a read that never ends would
    // leave the view never read again. The wait covers the body too, which then fails to parse below.
    answer = await fetch(path, { method: "GET", headers: { Accept: "application/json" }, cache: "no-store", credentials: "same-origin",
      signal: AbortSignal.timeout(20000) });
  } catch (error) {
    throw new ReadFailure(path, 0, "no_answer", "the server did not answer");
  }
  let body = null;
  try {
    body = await answer.json();
  } catch (error) {
    // A body cut short or not JSON (a proxy's page) is a failed read: read as nothing, it would say "no incident".
    if (answer.ok) throw new ReadFailure(path, answer.status, "unreadable", "the answer could not be read");
    body = null;
  }
  if (answer.ok) return body;
  if (missing && answer.status === 404) return null;
  const detail = body && body.error ? body.error : {};
  throw new ReadFailure(path, answer.status, detail.code, detail.message);
}

// Runs `tasks` (functions that return promises) with at most `width` at once, so a long list does not hold every
// read permit of the server.
export async function limited(tasks, width) {
  const results = new Array(tasks.length);
  let next = 0;
  const worker = async () => {
    while (next < tasks.length) {
      const at = next;
      next += 1;
      try {
        results[at] = { value: await tasks[at]() };
      } catch (error) {
        results[at] = { error };
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(width, tasks.length) }, worker));
  return results;
}
