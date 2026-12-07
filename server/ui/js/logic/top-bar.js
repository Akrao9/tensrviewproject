// The top bar's words: the theme button's and the store's ID.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports nothing, and must import nothing.

// --- the top bar ---------------------------------------------------------------------------------------------

// The theme button's words for the theme shown ("dark" or "light"): the button names that theme, its label adds what
// a press does, and it reads pressed while dark is shown.
export function themeButton(theme) {
  const dark = theme === "dark";
  const shown = "Theme: " + (dark ? "dark" : "light");
  return { text: shown, label: shown + ". Use the " + (dark ? "light" : "dark") + " theme", pressed: dark ? "true" : "false" };
}

// The store's ID in the bar: its first 8 characters, the whole ID as the title; nothing when the status gave none.
export function storeLabel(id) {
  if (typeof id !== "string" || !id) return { text: "", title: null };
  return { text: "store " + id.slice(0, 8), title: "Store " + id };
}
