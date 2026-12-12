// Runs the page's JavaScript tests with no framework: `node server/tests/page/run.mjs`. Prints one line a test and
// exits 1 when any failed.

import { tests as logic } from "./logic.test.mjs";
import { tests as proven } from "./proven.test.mjs";
import { tests as views } from "./views.test.mjs";
import { tests as attempts } from "./attempts.test.mjs";
import { tests as style } from "./style.test.mjs";
import { tests as partial } from "./partial.test.mjs";

const tests = { ...logic, ...proven, ...views, ...attempts, ...style, ...partial };

let failed = 0;
for (const [name, test] of Object.entries(tests)) {
  try {
    await test();
    console.log("ok   " + name);
  } catch (error) {
    failed += 1;
    console.log("FAIL " + name + "\n     " + (error && error.message ? error.message : String(error)));
  }
}
console.log(Object.keys(tests).length - failed + " passed, " + failed + " failed");
if (failed) process.exitCode = 1;
