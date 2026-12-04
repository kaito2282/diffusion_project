// 1-D plots drawn directly on canvas: histogram with analytic curves,
// line chart of the right-side fraction, seed strip plot, noise ladder.

import { COLORS } from "./canvas.js";
import { marginalX, perturb, logDensity } from "../math/gmm.js";

const FONT = "11px system-ui, sans-serif";
const PAD = { l: 38, r: 10, t: 10, b: 22 };

function frame(ctx, w, h) {
  return { x0: PAD.l, x1: w - PAD.r, y0: PAD.t, y1: h - PAD.b };
}

function text(ctx, s, x, y, align = "left", color = COLORS.ink) {
  ctx.fillStyle = color;
  ctx.font = FONT;
  ctx.textAlign = align;
  ctx.fillText(s, x, y);
}

/**
 * Histogram of the horizontal coordinate (as a density, so it is comparable
 * to the analytic marginal), plus curves [{ f, color, dash, label }].
 */
export function histogram(ctx, w, h, xs, { color, lo = -14, hi = 14, bins = 56, curves = [] }) {
  const F = frame(ctx, w, h);
  const width = (hi - lo) / bins;
  const counts = new Float64Array(bins);
  let n = 0;
  for (const x of xs) {
    if (!Number.isFinite(x)) continue;
    n++;
    const b = Math.floor((x - lo) / width);
    if (b >= 0 && b < bins) counts[b]++;
  }
  const dens = Array.from(counts, (c) => (n ? c / (n * width) : 0));
  const grid = [];
  for (let i = 0; i <= 200; i++) grid.push(lo + ((hi - lo) * i) / 200);
  const curveVals = curves.map((c) => grid.map(c.f));
  const ymax = 1.1 * Math.max(1e-6, ...dens, ...curveVals.flat());
  const X = (x) => F.x0 + ((x - lo) / (hi - lo)) * (F.x1 - F.x0);
  const Y = (y) => F.y1 - (y / ymax) * (F.y1 - F.y0);

  ctx.save();
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.45;
  for (let b = 0; b < bins; b++) {
    if (!dens[b]) continue;
    const xa = X(lo + b * width);
    const xb = X(lo + (b + 1) * width);
    ctx.fillRect(xa, Y(dens[b]), xb - xa - 0.5, F.y1 - Y(dens[b]));
  }
  ctx.globalAlpha = 1;
  curves.forEach((c, k) => {
    ctx.strokeStyle = c.color;
    ctx.lineWidth = c.width || 1.5;
    ctx.setLineDash(c.dash || []);
    ctx.beginPath();
    grid.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(curveVals[k][i])) : ctx.moveTo(X(x), Y(curveVals[k][i]))));
    ctx.stroke();
  });
  ctx.setLineDash([]);
  ctx.strokeStyle = COLORS.muted;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(F.x0, F.y1);
  ctx.lineTo(F.x1, F.y1);
  ctx.stroke();
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(X(0), F.y0);
  ctx.lineTo(X(0), F.y1);
  ctx.stroke();
  ctx.setLineDash([]);
  for (const t of [-10, -5, 0, 5, 10]) text(ctx, String(t), X(t), h - 6, "center", COLORS.level);
  text(ctx, "density", 4, F.y0 + 8, "left", COLORS.level);
  ctx.restore();
}

/**
 * Right-side fraction over steps.
 *   series: [{ data, color }]   — one value per step (index = step)
 *   hlines: [{ y, color, dash, label }]
 *   stairs: [{ data, color, dash }]  — e.g. exact fraction of the current level
 *   vlines: [t, …]                   — level boundaries
 */
export function lineChart(ctx, w, h, { T, series = [], hlines = [], stairs = [], vlines = [] }) {
  const F = frame(ctx, w, h);
  const X = (t) => F.x0 + (t / Math.max(1, T)) * (F.x1 - F.x0);
  const Y = (y) => F.y1 - y * (F.y1 - F.y0);
  ctx.save();
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  for (const y of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath();
    ctx.moveTo(F.x0, Y(y));
    ctx.lineTo(F.x1, Y(y));
    ctx.stroke();
    text(ctx, y.toFixed(2), F.x0 - 4, Y(y) + 4, "right", COLORS.level);
  }
  ctx.strokeStyle = "#f3f4f6";
  for (const t of vlines) {
    ctx.beginPath();
    ctx.moveTo(X(t), F.y0);
    ctx.lineTo(X(t), F.y1);
    ctx.stroke();
  }
  for (const s of stairs) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.2;
    ctx.setLineDash(s.dash || [2, 3]);
    ctx.beginPath();
    s.data.forEach((v, t) => (t ? ctx.lineTo(X(t), Y(v)) : ctx.moveTo(X(t), Y(v))));
    ctx.stroke();
  }
  for (const l of hlines) {
    ctx.strokeStyle = l.color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash(l.dash || [6, 4]);
    ctx.beginPath();
    ctx.moveTo(F.x0, Y(l.y));
    ctx.lineTo(F.x1, Y(l.y));
    ctx.stroke();
    if (l.label) text(ctx, l.label, F.x1 - 2, Y(l.y) - 4, "right", l.color);
  }
  ctx.setLineDash([]);
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.data.forEach((v, t) => (t ? ctx.lineTo(X(t), Y(v)) : ctx.moveTo(X(t), Y(v))));
    ctx.stroke();
  }
  text(ctx, "0", X(0), h - 6, "center", COLORS.level);
  text(ctx, String(Math.round(T / 2)), X(T / 2), h - 6, "center", COLORS.level);
  text(ctx, `${T} steps`, F.x1, h - 6, "right", COLORS.level);
  ctx.restore();
}

/** Final right fraction of each seed for both samplers, with the exact value. */
export function stripPlot(ctx, w, h, { groups, truth }) {
  const F = frame(ctx, w, h);
  const Y = (y) => F.y1 - y * (F.y1 - F.y0);
  const colW = (F.x1 - F.x0) / groups.length;
  ctx.save();
  ctx.strokeStyle = COLORS.grid;
  for (const y of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath();
    ctx.moveTo(F.x0, Y(y));
    ctx.lineTo(F.x1, Y(y));
    ctx.stroke();
    text(ctx, y.toFixed(2), F.x0 - 4, Y(y) + 4, "right", COLORS.level);
  }
  ctx.strokeStyle = COLORS.truth;
  ctx.setLineDash([6, 4]);
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(F.x0, Y(truth));
  ctx.lineTo(F.x1, Y(truth));
  ctx.stroke();
  ctx.setLineDash([]);
  text(ctx, `exact ${truth.toFixed(3)}`, F.x1 - 2, Y(truth) - 5, "right", COLORS.truth);
  groups.forEach((g, k) => {
    const cx = F.x0 + colW * (k + 0.5);
    ctx.fillStyle = g.color;
    ctx.globalAlpha = 0.7;
    g.values.forEach((v, i) => {
      const jitter = ((((i * 7919) % 97) / 97) - 0.5) * colW * 0.35;
      ctx.beginPath();
      ctx.arc(cx + jitter, Y(v), 3.2, 0, 2 * Math.PI);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
    if (g.values.length) {
      const m = g.values.reduce((a, b) => a + b, 0) / g.values.length;
      ctx.strokeStyle = g.color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx - colW * 0.28, Y(m));
      ctx.lineTo(cx + colW * 0.28, Y(m));
      ctx.stroke();
    }
    text(ctx, g.label, cx, h - 6, "center", g.color);
  });
  ctx.restore();
}

/**
 * The noise ladder: one thumbnail per level showing the horizontal marginal
 * of p_σℓ, walked left to right (σ_L first). `active` highlights a level.
 */
export function ladderPlot(ctx, w, h, { mix, plan, active = -1 }) {
  const n = plan.length;
  const gap = 6;
  const cw = (w - gap * (n - 1)) / n;
  const lo = -14;
  const hi = 14;
  ctx.save();
  plan.forEach((p, k) => {
    const x0 = k * (cw + gap);
    const comps = perturb(mix, p.sigma);
    const top = 30;
    const bottom = h - 26;
    ctx.fillStyle = k === active ? "#dbeafe" : "#f9fafb";
    ctx.fillRect(x0, top - 4, cw, bottom - top + 8);
    if (k === active) {
      ctx.strokeStyle = COLORS.annealed;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x0 + 0.5, top - 3.5, cw - 1, bottom - top + 7);
    }
    const N = 80;
    let ymax = 0;
    const vals = [];
    for (let i = 0; i <= N; i++) {
      const v = marginalX(comps, lo + ((hi - lo) * i) / N);
      vals.push(v);
      ymax = Math.max(ymax, v);
    }
    ctx.strokeStyle = COLORS.annealed;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    vals.forEach((v, i) => {
      const px = x0 + (i / N) * cw;
      const py = bottom - (v / ymax) * (bottom - top);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    });
    ctx.stroke();
    const ell = n - k; // lecture numbering: σ_L walked first, σ_1 last
    text(ctx, `ℓ=${ell}`, x0 + cw / 2, 11, "center", COLORS.ink);
    text(ctx, `σ=${fmt(p.sigma)}`, x0 + cw / 2, 24, "center", COLORS.level);
    text(ctx, `η=${fmt(p.eta)}`, x0 + cw / 2, h - 8, "center", COLORS.level);
  });
  ctx.restore();
}

/** log p_σ(x, 0) along the horizontal axis, with the barrier annotated. */
export function slicePlot(ctx, w, h, comps, barrier) {
  const F = frame(ctx, w, h);
  const lo = -14;
  const hi = 14;
  const N = 300;
  const vals = [];
  for (let i = 0; i <= N; i++) vals.push(logDensity(comps, lo + ((hi - lo) * i) / N, 0));
  const vmax = Math.max(...vals);
  const vmin = Math.max(Math.min(...vals), vmax - 30);
  const X = (x) => F.x0 + ((x - lo) / (hi - lo)) * (F.x1 - F.x0);
  const Y = (v) => F.y1 - ((Math.max(v, vmin) - vmin) / (vmax - vmin || 1)) * (F.y1 - F.y0);
  ctx.save();
  ctx.strokeStyle = COLORS.ink;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  vals.forEach((v, i) => {
    const x = lo + ((hi - lo) * i) / N;
    i ? ctx.lineTo(X(x), Y(v)) : ctx.moveTo(X(x), Y(v));
  });
  ctx.stroke();
  ctx.strokeStyle = COLORS.muted;
  ctx.beginPath();
  ctx.moveTo(F.x0, F.y1);
  ctx.lineTo(F.x1, F.y1);
  ctx.stroke();
  for (const t of [-10, -5, 0, 5, 10]) text(ctx, String(t), X(t), h - 6, "center", COLORS.level);
  text(ctx, "log p_σ(x, 0)", F.x0 + 4, F.y0 + 10, "left", COLORS.level);
  text(ctx, `barrier ≈ ${barrier.toFixed(1)} nats`, F.x1 - 2, F.y0 + 10, "right", COLORS.ink);
  ctx.restore();
}

function fmt(v) {
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  return v.toPrecision(2);
}
