const SVG_NS = "http://www.w3.org/2000/svg";

function apply(element, props) {
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "text") element.textContent = String(value);
    else if (key.startsWith("on") || key === "style") throw new Error("not set from a string: " + key);
    else element.setAttribute(key, value === true ? "" : String(value));
  }
}

function append(element, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

export function h(tag, props, ...children) {
  const element = document.createElement(tag);
  apply(element, props);
  append(element, children);
  return element;
}

export function s(tag, props, ...children) {
  const element = document.createElementNS(SVG_NS, tag);
  apply(element, props);
  append(element, children);
  return element;
}

export function reporter(most) {
  const seen = new Set();
  return (report, error) => {
    if (seen.has(report.key)) return;
    if (seen.size >= (most || 64)) seen.delete(seen.values().next().value);
    seen.add(report.key);
    console.error(report.text, error);
  };
}

export function on(element, type, handler) {
  element.addEventListener(type, handler);
  return element;
}

export function shape(kind, label) {
  const props = { class: "shape", viewBox: "0 0 12 12", width: 12, height: 12, "aria-hidden": label ? null : "true" };
  if (label) {
    props.role = "img";
    props["aria-label"] = label;
  }
  const svg = s("svg", props);
  if (kind === "invariant") svg.append(s("rect", { x: 1, y: 1, width: 10, height: 10, class: "fill-invariant" }));
  else if (kind === "anomaly") svg.append(s("path", { d: "M6 0.8 L11.4 11 L0.6 11 Z", class: "fill-anomaly" }));
  else if (kind === "observation") svg.append(s("circle", { cx: 6, cy: 6, r: 5.2, class: "fill-observation" }));
  else if (kind === "clear") svg.append(s("path", { d: "M1.5 6.5 L4.6 9.6 L10.5 2.6", class: "stroke-clear" }));
  else if (kind === "not_checked") svg.append(s("rect", { x: 1, y: 1, width: 10, height: 10, class: "fill-hatch" }));
  else svg.append(s("rect", { x: 1.5, y: 1.5, width: 9, height: 9, class: "fill-none" }));
  return svg;
}

export const SHAPE_WORDS = {
  invariant: "Invariant broken",
  anomaly: "Anomaly",
  observation: "Observation",
  clear: "Checked and clear",
  not_checked: "Not checked",
  unknown: "No class",
};

export function command(caption, text) {
  const button = h("button", { type: "button", class: "copy" }, "Copy");
  on(button, "click", () => {
    const done = () => { button.textContent = "Copied"; };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, () => {});
  });
  return h("div", { class: "command" },
    h("div", { class: "command-head" }, h("span", null, caption), button),
    h("pre", null, h("code", null, text)));
}
