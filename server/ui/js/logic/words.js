// The words and numbers the page writes: a step, a range of steps, a number, a count with its noun, an age, a list
// of words and a list of ranks.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports nothing: every other module under logic/ may import it, and it must import none of them.

// --- words and numbers ----------------------------------------------------------------------------------------

export function formatStep(step) {
  if (typeof step !== "number" || !Number.isFinite(step)) return "unknown";
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(Math.round(step) || 0);
}

export function stepText(first, last) {
  if (last === undefined || last === null || last === first) return "step " + formatStep(first);
  return "steps " + formatStep(first) + " to " + formatStep(last);
}

// A measured value in at most four significant digits; very large and very small ones in exponent form.
export function formatNumber(value) {
  if (typeof value !== "number") return String(value);
  if (Number.isNaN(value)) return "NaN";
  if (!Number.isFinite(value)) return value > 0 ? "inf" : "-inf";
  if (value === 0) return "0";
  if (Number.isInteger(value) && Math.abs(value) < 1e9) return formatStep(value);
  const size = Math.abs(value);
  if (size >= 1000 && size < 1e5) return formatStep(Math.round(value));
  if (size >= 1e5 || size < 1e-3) {
    const [mantissa, exponent] = value.toExponential(2).split("e");
    return trimZeros(mantissa) + "e" + Number(exponent);
  }
  return trimZeros(value.toPrecision(4));
}

function trimZeros(text) {
  return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
}

export function plural(count, one, many) {
  return formatStep(count) + " " + (count === 1 ? one : many);
}

// How long ago a time in milliseconds was, from now (both since the epoch).
export function ago(ms, now) {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "";
  const seconds = Math.max(0, Math.round((now - ms) / 1000));
  if (seconds < 60) return seconds + " s ago";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + " min ago";
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return hours + " h ago";
  const days = Math.floor(hours / 24);
  return days + " days ago";
}

export function joinWords(words) {
  if (words.length <= 1) return words.join("");
  return words.slice(0, -1).join(", ") + " and " + words[words.length - 1];
}

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function rankList(ranks) {
  const shown = ranks.slice(0, 5).map((rank) => String(rank));
  return (ranks.length === 1 ? "rank " : "ranks ") + shown.join(", ") + (ranks.length > 5 ? " and " + plural(ranks.length - 5, "more", "more") : "");
}

// A sentence's first letter in capital, unless its first word is a name from the code (it holds an underscore or a dot).
function capital(text) {
  const word = String(text).split(/\s/)[0];
  if (word.includes("_") || word.includes(".")) return text;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// Shared with the other modules under logic/ only: logic.js does not give these names.
export { capital, finite, rankList, trimZeros };
