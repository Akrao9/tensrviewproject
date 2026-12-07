// The heatmap's colour scale: the clip of a cell's share, and a value's colour between the scale's ends in OKLab.
// Pure functions and tables, as logic.js says of the whole: no DOM, no fetch, no clock read.
// It imports words.js only, and must import neither heatmap.js nor heatmap-layout.js.

import { finite } from "./words.js";

// A cell's colour runs from an even share (the neutral middle) to 8 times less or more on a log scale; past that it
// keeps the end colour.
export const HEATMAP_CLIP = 3;
const HEATMAP_STEPS = 6;

// sRGB hex and OKLab, for colours mixed as the eye sees them.
function toLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function fromLinear(c) {
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

function hexToOklab(hex) {
  const [r, g, b] = [1, 3, 5].map((at) => toLinear(parseInt(hex.slice(at, at + 2), 16) / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

function oklabToHex([L, a, b]) {
  const l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3);
  const m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3);
  const s = Math.pow(L - 0.0894841775 * a - 1.291485548 * b, 3);
  const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
  return "#" + rgb.map((c) => Math.round(Math.max(0, Math.min(1, fromLinear(c))) * 255).toString(16).padStart(2, "0")).join("");
}

// The diverging scale: blue for fewer tokens than an even share, orange for more, a neutral grey between; blue and
// orange stay apart for readers with red-green colour blindness. Each theme has its own ends, darker on the light
// ground and lighter on the dark one.
export const HEATMAP_SCALE = {
  light: { fewer: "#0f4a96", even: "#e9ecf1", more: "#a8400c" },
  dark: { fewer: "#8cc4ff", even: "#333333", more: "#ffad66" },
};

// A cell's colour for `value` (-1 to 1) in a theme, in HEATMAP_STEPS steps each way from the middle.
export function heatmapColour(value, dark) {
  const scale = dark ? HEATMAP_SCALE.dark : HEATMAP_SCALE.light;
  const v = finite(value) ? Math.max(-1, Math.min(1, value)) : 0;
  const step = Math.round(Math.abs(v) * HEATMAP_STEPS);
  if (step === 0) return scale.even;
  const end = hexToOklab(v < 0 ? scale.fewer : scale.more);
  const middle = hexToOklab(scale.even);
  const t = step / HEATMAP_STEPS;
  return oklabToHex(middle.map((m, at) => m + (end[at] - m) * t));
}
