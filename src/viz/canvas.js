// Canvas helpers: crisp sizing on high-DPI screens, a world↔pixel transform,
// a cached density heatmap and a score-arrow field.

import { logDensity, score } from "../math/gmm.js";

export const COLORS = {
  fixed: "#d9622b",
  annealed: "#2563eb",
  truth: "#111827",
  level: "#6b7280",
  ink: "#1f2937",
  grid: "#e5e7eb",
  muted: "#9ca3af",
};

/** World window shown in every 2-D panel (3:2 aspect, matches the canvases). */
export const DOMAIN = { xmin: -14, xmax: 14, ymin: -28 / 3, ymax: 28 / 3 };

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

export class View {
  constructor(d = DOMAIN) {
    Object.assign(this, d);
    this.w = 1;
    this.h = 1;
  }
  size(w, h) {
    this.w = w;
    this.h = h;
    return this;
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

// ---- density heatmap -------------------------------------------------------

const heatCache = new Map();
const HEAT_NX = 210;
const HEAT_NY = 140;

/**
 * Offscreen image of p_σ on DOMAIN. Shade ∝ (p / p_max)^0.5 so the lighter
 * mode stays visible next to the heavier one.
 */
function heatImage(comps) {
  const key = JSON.stringify(comps);
  if (heatCache.has(key)) return heatCache.get(key);
  const c = document.createElement("canvas");
  c.width = HEAT_NX;
  c.height = HEAT_NY;
  const g = c.getContext("2d");
  const img = g.createImageData(HEAT_NX, HEAT_NY);
  const vals = new Float64Array(HEAT_NX * HEAT_NY);
  let max = -Infinity;
  for (let j = 0; j < HEAT_NY; j++) {
    const y = DOMAIN.ymax - ((j + 0.5) / HEAT_NY) * (DOMAIN.ymax - DOMAIN.ymin);
    for (let i = 0; i < HEAT_NX; i++) {
      const x = DOMAIN.xmin + ((i + 0.5) / HEAT_NX) * (DOMAIN.xmax - DOMAIN.xmin);
      const l = logDensity(comps, x, y);
      vals[j * HEAT_NX + i] = l;
      if (l > max) max = l;
    }
  }
  // white (0) → slate (1)
  const lo = [255, 255, 255];
  const hi = [71, 85, 105];
  for (let p = 0; p < vals.length; p++) {
    const t = Math.sqrt(Math.exp(vals[p] - max));
    img.data[4 * p] = lo[0] + (hi[0] - lo[0]) * t;
    img.data[4 * p + 1] = lo[1] + (hi[1] - lo[1]) * t;
    img.data[4 * p + 2] = lo[2] + (hi[2] - lo[2]) * t;
    img.data[4 * p + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  if (heatCache.size > 80) heatCache.delete(heatCache.keys().next().value);
  heatCache.set(key, c);
  return c;
}

export function drawHeatmap(ctx, view, comps) {
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heatImage(comps), 0, 0, view.w, view.h);
}

export function drawAxesOverlay(ctx, view) {
  ctx.save();
  ctx.strokeStyle = "rgba(17,24,39,0.35)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(view.px(0), 0);
  ctx.lineTo(view.px(0), view.h);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(17,24,39,0.55)";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "center";
  for (const x of [-10, -5, 5, 10]) ctx.fillText(String(x), view.px(x), view.h - 4);
  ctx.textAlign = "left";
  ctx.fillText("x = 0", view.px(0) + 4, 12);
  ctx.restore();
}

// ---- score arrows ----------------------------------------------------------

/**
 * Arrow field of ∇ log p_σ. Directions are exact; lengths are squashed with
 * tanh(|s| / median|s|) because the raw magnitude grows linearly away from
 * the modes and would swamp the picture.
 */
export function drawScoreField(ctx, view, comps, nx = 28, ny = 18) {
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
  ctx.strokeStyle = "rgba(17,24,39,0.75)";
  ctx.fillStyle = "rgba(17,24,39,0.75)";
  ctx.lineWidth = 1.1;
  for (const [x, y, gx, gy, m] of pts) {
    if (m < 1e-12) continue;
    const len = 0.85 * cell * Math.tanh(m / ref);
    // screen y points down, world y up
    const ux = gx / m;
    const uy = -gy / m;
    const x0 = view.px(x) - (ux * len) / 2;
    const y0 = view.py(y) - (uy * len) / 2;
    drawArrow(ctx, x0, y0, x0 + ux * len, y0 + uy * len);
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
