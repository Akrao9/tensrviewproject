// The page's entry: reads the server's status from a path relative to the page's own URL.
const status = document.getElementById("status");
fetch("./v1/status")
  .then((answer) => answer.json())
  .then((body) => { status.textContent = "Store " + String(body.store_id || "unknown"); })
  .catch(() => { status.textContent = "The read API did not answer."; });
