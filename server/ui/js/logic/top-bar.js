export function themeButton(theme) {
  const dark = theme === "dark";
  const shown = "Theme: " + (dark ? "dark" : "light");
  return { text: shown, label: shown + ". Use the " + (dark ? "light" : "dark") + " theme", pressed: dark ? "true" : "false" };
}

export function storeLabel(id) {
  if (typeof id !== "string" || !id) return { text: "", title: null };
  return { text: "store " + id.slice(0, 8), title: "Store " + id };
}
