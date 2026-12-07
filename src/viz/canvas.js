// Canvas helpers: crisp sizing on high-DPI screens, a world↔pixel transform
// that can zoom with the noise level, a cached density heatmap, a score-arrow
// field and particles.

import { logDensity, score, equalPosteriorX } from "../math/gmm.js";

export const COLORS = {
  fixed: "#d9622b",
  annealed: "#2563eb",
  burst: "#c026d3",
  truth: "#111827",
  level: "#6b7280",
  ink: "#1f2937",
  grid: "#e5e7eb",
  muted: "#9ca3af",
};

/** Default window: x₁ ∈ [−16, 16]; the vertical range follows the canvas shape. */
export const BASE_HALF_WIDTH = 16;

/**
 * Half-width of the window that shows p_σ well: the two means plus about
 * three standard deviations of a perturbed component, never smaller than the
 * default window. For σ = 10, s = 1, d = 10 this is ≈ 37.
 */
export function halfWidthFor(sep, std, sigma) {
  return Math.max(BASE_HALF_WIDTH, sep / 2 + 3.2 * Math.sqrt(std * std + sigma * sigma));
}

/** Resize the backing store to the CSS size × devicePixelRatio; return ctx. */
export function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const W = Math.max(1, Math.round(w * dpr));
  const H = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/**
 * World window centered at the origin: x₁ ∈ [−hw, hw], and x₂ over the same
 * scale, so circles stay circles whatever the canvas shape.
 */
export class View {
  constructor(halfWidth = BASE_HALF_WIDTH) {
    this.hw = halfWidth;
    this.w = 2;
    this.h = 1;
  }
  setHalfWidth(hw) {
    this.hw = hw;
    return this;
  }
  size(w, h) {
    this.w = w;
    this.h = h;
    return this;
  }
  get xmin() {
    return -this.hw;
  }
  get xmax() {
    return this.hw;
  }
  get ymax() {
    return (this.hw * this.h) / this.w;
  }
  get ymin() {
    return -this.ymax;
  }
  get zoom() {
    return this.hw / BASE_HALF_WIDTH;
  }
  px(x) {
    return ((x - this.xmin) / (this.xmax - this.xmin)) * this.w;
  }
  py(y) {
    return ((this.ymax - y) / (this.ymax - this.ymin)) * this.h;
  }
  wx(px) {
    return this.xmin + (px / this.w) * (this.xmax - this.xmin);
  }
  wy(py) {
    return this.ymax - (py / this.h) * (this.ymax - this.ymin);
  }
  inside(x, y) {
    return x >= this.xmin && x <= this.xmax && y >= this.ymin && y <= this.ymax;
  }
}

/** A "nice" tick spacing (1, 2 or 5 × 10^k) giving about `target` ticks. */
export function niceStep(range, target = 6) {
  const raw = range / target;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

// ---- density heatmap -------------------------------------------------------

const heatCache = new Map();
const HEAT_NX = 240;

/**
 * Offscreen image of p_σ on the view's window. Shade ∝ (p / p_max)^0.5 so the
 * lighter mode stays visible next to the heavier one.
 */
function heatImage(comps, view) {
  const HEAT_NY = Math.max(40, Math.round((HEAT_NX * view.h) / view.w));
  const key = `${JSON.stringify(comps)}|${view.hw.toFixed(4)}|${HEAT_NY}`;
  if (heatCache.has(key)) return heatCache.get(key);
  const c = document.createElement("canvas");
  c.width = HEAT_NX;
  c.height = HEAT_NY;
  const g = c.getContext("2d");
  const img = g.createImageData(HEAT_NX, HEAT_NY);
  const vals = new Float64Array(HEAT_NX * HEAT_NY);
  let max = -Infinity;
  for (let j = 0; j < HEAT_NY; j++) {
    const y = view.ymax - ((j + 0.5) / HEAT_NY) * (view.ymax - view.ymin);
    for (let i = 0; i < HEAT_NX; i++) {
      const x = view.xmin + ((i + 0.5) / HEAT_NX) * (view.xmax - view.xmin);
      const l = logDensity(comps, x, y);
      vals[j * HEAT_NX + i] = l;
      if (l > max) max = l;
    }
  }
  const lo = [255, 255, 255];
  const hi = [100, 116, 139]; // white → slate-500
  for (let p = 0; p < vals.length; p++) {
    const t = Math.sqrt(Math.exp(vals[p] - max));
    img.data[4 * p] = lo[0] + (hi[0] - lo[0]) * t;
    img.data[4 * p + 1] = lo[1] + (hi[1] - lo[1]) * t;
    img.data[4 * p + 2] = lo[2] + (hi[2] - lo[2]) * t;
    img.data[4 * p + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  if (heatCache.size > 120) heatCache.delete(heatCache.keys().next().value);
  heatCache.set(key, c);
  return c;
}

export function drawHeatmap(ctx, view, comps) {
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heatImage(comps, view), 0, 0, view.w, view.h);
}

/** Tick labels along the bottom, the line x = 0, and the zoom factor. */
export function drawAxesOverlay(ctx, view) {
  ctx.save();
  ctx.strokeStyle = "rgba(17,24,39,0.35)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(view.px(0), 0);
  ctx.lineTo(view.px(0), view.h);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "center";
  const step = niceStep(view.xmax - view.xmin, 7);
  for (let x = Math.ceil(view.xmin / step) * step; x <= view.xmax; x += step) {
    if (Math.abs(x) < 1e-9) continue;
    ctx.strokeStyle = "rgba(17,24,39,0.35)";
    ctx.beginPath();
    ctx.moveTo(view.px(x), view.h);
    ctx.lineTo(view.px(x), view.h - 5);
    ctx.stroke();
    // a number whose box would be cut by the edge is left out, not cut ("−40" read as "40")
    const s = String(Math.round(x));
    const half = ctx.measureText(s).width / 2 + 3;
    if (view.px(x) - half >= 0 && view.px(x) + half <= view.w) label(ctx, s, view.px(x), view.h - 8, "center");
  }
  label(ctx, "x₁ = 0", view.px(0) + 4, 13, "left");
  if (view.zoom > 1.01) label(ctx, `zoomed out ×${view.zoom.toFixed(1)}`, 6, 13, "left", "#1d4ed8");
  ctx.restore();
}

/** Text on a translucent white box, readable over any background. */
export function label(ctx, s, x, y, align = "left", color = "#374151") {
  ctx.save();
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = align;
  const w = ctx.measureText(s).width;
  const x0 = align === "center" ? x - w / 2 : align === "right" ? x - w : x;
  ctx.fillStyle = "rgba(255,255,255,0.82)";
  ctx.fillRect(x0 - 3, y - 10, w + 6, 14);
  ctx.fillStyle = color;
  ctx.fillText(s, x, y);
  ctx.restore();
}

// ---- score arrows ----------------------------------------------------------

/**
 * Arrow field of ∇ log p_σ. Directions are exact; lengths are squashed with
 * tanh(|s| / median|s|) because the raw magnitude grows linearly away from
 * the modes and would swamp the picture.
 */
export function drawScoreField(ctx, view, comps, nx = 22, ny = 11) {
  const pts = [];
  const g = [0, 0];
  const mags = [];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const x = view.xmin + ((i + 0.5) / nx) * (view.xmax - view.xmin);
      const y = view.ymax - ((j + 0.5) / ny) * (view.ymax - view.ymin);
      score(comps, x, y, g);
      const m = Math.hypot(g[0], g[1]);
      pts.push([x, y, g[0], g[1], m]);
      mags.push(m);
    }
  }
  mags.sort((a, b) => a - b);
  const ref = mags[Math.floor(mags.length / 2)] || 1;
  const cell = Math.min(view.w / nx, view.h / ny);
  ctx.save();
  ctx.strokeStyle = "rgba(17,24,39,0.55)";
  ctx.fillStyle = "rgba(17,24,39,0.55)";
  ctx.lineWidth = 1.2;
  for (const [x, y, gx, gy, m] of pts) {
    if (m < 1e-12) continue;
    const len = 0.8 * cell * Math.tanh(m / ref);
    const ux = gx / m;
    const uy = -gy / m; // screen y points down
    const x0 = view.px(x) - (ux * len) / 2;
    const y0 = view.py(y) - (uy * len) / 2;
    drawArrow(ctx, x0, y0, x0 + ux * len, y0 + uy * len, 5);
  }
  ctx.restore();
}

export function drawArrow(ctx, x0, y0, x1, y1, head = 4) {
  const a = Math.atan2(y1 - y0, x1 - x0);
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - head * Math.cos(a - 0.45), y1 - head * Math.sin(a - 0.45));
  ctx.lineTo(x1 - head * Math.cos(a + 0.45), y1 - head * Math.sin(a + 0.45));
  ctx.closePath();
  ctx.fill();
}

/**
 * The line where the two components are equally likely, r_R = r_L = 1/2.
 * With equal variances v it is vertical, at x* = −v log(π_R/π_L) / d:
 * the weights move only this line, not the arrows on either side of it.
 */
export function drawBoundary(ctx, view, comps) {
  const xs = equalPosteriorX(comps);
  if (!view.inside(xs, 0)) return;
  ctx.save();
  ctx.strokeStyle = COLORS.burst;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(view.px(xs), 18);
  ctx.lineTo(view.px(xs), view.h - 18);
  ctx.stroke();
  ctx.restore();
  // right of the line, or left of it when that would run off the canvas
  const s = `r_R = ½ at x₁ = ${xs.toFixed(2)}`;
  ctx.font = "11px system-ui, sans-serif";
  const fits = view.px(xs) + 5 + ctx.measureText(s).width + 3 <= view.w;
  label(ctx, s, view.px(xs) + (fits ? 5 : -5), view.h - 24, fits ? "left" : "right", COLORS.burst);
}

/** "1 particle outside the view", "12 particles outside the view". */
export function outsideNote(n) {
  return `${n} particle${n === 1 ? "" : "s"} outside the view`;
}

/** Particles as small dots; returns how many fell outside the window. */
export function drawParticles(ctx, view, xs, ys, color, r = 1.6) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.75;
  let outside = 0;
  ctx.beginPath();
  for (let i = 0; i < xs.length; i++) {
    if (!view.inside(xs[i], ys[i])) {
      outside++;
      continue;
    }
    const px = view.px(xs[i]);
    const py = view.py(ys[i]);
    ctx.moveTo(px + r, py);
    ctx.arc(px, py, r, 0, 2 * Math.PI);
  }
  ctx.fill();
  ctx.restore();
  return outside;
}
