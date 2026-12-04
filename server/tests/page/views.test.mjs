// The views only render what logic.js decides: every view module loads with the names it imports, and no view holds
// a mark, a caption or a fact of its own (the words and shape names below come only from logic.js).

import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const folder = fileURLToPath(new URL("../../ui/js/views/", import.meta.url));
const files = readdirSync(folder).filter((name) => name.endsWith(".js"));

// What a judgement shown on the page is made of; a view that writes one of these decides it itself.
const DECISIONS = [
  /"clear"/, /"not_checked"/, /"invariant"/, /"anomaly"/, /"observation"/,
  /nothing fired/i, /up to date/i, /every stored step/i, /not judged/i, /dashed outline/i, /read again/i,
  /not answering/i, /last known/i, /latest read/i, /not read yet/i, /no report/i, /judged whole/i, /"reading"/,
];

function strip(text) {
  return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
}

export const tests = {
  async "every view module loads with the names it imports"() {
    for (const name of files) await import(new URL("../../ui/js/views/" + name, import.meta.url));
  },

  "no view decides a mark, a caption or a fact itself"() {
    const found = [];
    for (const name of files) {
      const code = strip(readFileSync(folder + name, "utf8"));
      for (const pattern of DECISIONS) if (pattern.test(code)) found.push(name + ": " + pattern);
    }
    if (found.length) throw new Error("decided in a view, not in logic.js: " + found.join("; "));
  },

  "the check finds a decision written in a view"() {
    const bad = 'const mark = judged ? "clear" : "none"; caption.textContent = "Every stored step judged.";';
    const hits = DECISIONS.filter((pattern) => pattern.test(bad));
    if (hits.length < 2) throw new Error("the check missed a decision");
  },
};
