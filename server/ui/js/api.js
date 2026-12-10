export class ReadFailure extends Error {
  constructor(path, status, code, message) {
    super(message || "the read did not answer");
    this.path = path;
    this.status = status;
    this.code = code || "";
  }
}

export function apiPath(...parts) {
  return "./v1/" + parts.map((part) => encodeURIComponent(String(part))).join("/");
}

export async function read(path, options) {
  const missing = Boolean(options && options.missing);
  let answer;
  try {
    answer = await fetch(path, { method: "GET", headers: { Accept: "application/json" }, cache: "no-store", credentials: "same-origin",
      signal: AbortSignal.timeout(20000) });
  } catch (error) {
    throw new ReadFailure(path, 0, "no_answer", "the server did not answer");
  }
  let body = null;
  try {
    body = await answer.json();
  } catch (error) {
    if (answer.ok) throw new ReadFailure(path, answer.status, "unreadable", "the answer could not be read");
    body = null;
  }
  if (answer.ok) return body;
  if (missing && answer.status === 404) return null;
  const detail = body && body.error ? body.error : {};
  throw new ReadFailure(path, answer.status, detail.code, detail.message);
}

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
