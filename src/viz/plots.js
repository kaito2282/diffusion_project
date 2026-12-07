// 1-D plots drawn directly on canvas: histogram with analytic curves,
// right-side fraction over steps, split-vs-σ chart, x₁ traces, seed strip
// plot, noise ladder, level progress bar, log-density slice.

import { COLORS, niceStep, label } from "./canvas.js";
import { marginalX, perturb, logDensity, rightFraction, barrierHeight } from "../math/gmm.js";

const FONT = "11px system-ui, sans-serif";
const PAD = { l: 38, r: 10, t: 10, b: 22 };

function frame(ctx, w, h, pad = PAD) {
  return { x0: pad.l, x1: w - pad.r, y0: pad.t, y1: h - pad.b };
}

function text(ctx, s, x, y, align = "left", color = COLORS.ink, font = FONT) {
  ctx.fillStyle = color;
  ctx.font = font;
  ctx.textAlign = align;
  ctx.fillText(s, x, y);
}

function polyline(ctx, pts) {
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
}

/**
 * A row of legend entries, right-aligned at xAnchor (or left-aligned with align = "left").
 * items: [{ label, color, dash, kind: "line" | "box" | "dot" | "tri" }]
 */
function legendRow(ctx, items, xAnchor, y, align = "right") {
  ctx.save();
  ctx.font = FONT;
  const widths = items.map((it) => ctx.measureText(it.label).width);
  const total = widths.reduce((acc, tw) => acc + 20 + tw + 14, -14);
  let x = align === "right" ? xAnchor - total : xAnchor;
  items.forEach((it, k) => {
    ctx.strokeStyle = it.color;
    ctx.fillStyle = it.color;
    if (it.kind === "box") {
      ctx.globalAlpha = 0.3;
      ctx.fillRect(x, y - 7, 16, 8);
      ctx.globalAlpha = 1;
    } else if (it.kind === "dot") {
      ctx.beginPath();
      ctx.arc(x + 8, y - 3, 3.5, 0, 2 * Math.PI);
      ctx.fill();
    } else if (it.kind === "tri") {
      ctx.beginPath();
      ctx.moveTo(x + 4, y - 7);
      ctx.lineTo(x + 12, y - 7);
      ctx.lineTo(x + 8, y);
      ctx.closePath();
      ctx.fill();
    } else {
      ctx.lineWidth = it.width || 1.8;
      ctx.setLineDash(it.dash || []);
      polyline(ctx, [[x, y - 3], [x + 16, y - 3]]);
      ctx.setLineDash([]);
    }
    text(ctx, it.label, x + 20, y + 1, "left", COLORS.level);
    x += 20 + widths[k] + 14;
  });
  ctx.restore();
}

/**
 * Histogram of the horizontal coordinate (as a density, so it is comparable
 * to the analytic marginals), plus curves [{ f, color, dash, label }].
 * With legend = true the curve labels are drawn in a row above the plot.
 * ymax fixes the top of the vertical scale. Without it the top follows the
 * tallest bar and curve, so it changes every frame while the particles move.
 * A bar taller than a fixed top is cut there and gets a solid cap.
 */
export function histogram(ctx, w, h, xs, { color, lo = -14, hi = 14, bins = 56, curves = [], legend = false, ymax = null }) {
  const F = frame(ctx, w, h);
  if (legend) F.y0 += 12; // keep the legend row clear of the bars and curves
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
  for (let i = 0; i <= 240; i++) grid.push(lo + ((hi - lo) * i) / 240);
  const curveVals = curves.map((c) => grid.map(c.f));
  const top = ymax ?? 1.1 * Math.max(1e-6, ...dens, ...curveVals.flat());
  const X = (x) => F.x0 + ((x - lo) / (hi - lo)) * (F.x1 - F.x0);
  const Y = (y) => F.y1 - (y / top) * (F.y1 - F.y0);

  ctx.save();
  ctx.fillStyle = color;
  for (let b = 0; b < bins; b++) {
    if (!dens[b]) continue;
    const xa = X(lo + b * width);
    const bw = X(lo + (b + 1) * width) - xa - 0.5;
    const ya = Math.max(F.y0, Y(dens[b]));
    ctx.globalAlpha = 0.45;
    ctx.fillRect(xa, ya, bw, F.y1 - ya);
    if (Y(dens[b]) < F.y0) {
      ctx.globalAlpha = 1;
      ctx.fillRect(xa, F.y0, bw, 2); // the cap of a cut bar
    }
  }
  ctx.globalAlpha = 1;
  ctx.save();
  ctx.beginPath();
  ctx.rect(F.x0, F.y0 - 2, F.x1 - F.x0, F.y1 - F.y0 + 2);
  ctx.clip(); // a curve may be taller than a fixed top
  curves.forEach((c, k) => {
    ctx.strokeStyle = c.color;
    ctx.lineWidth = c.width || 1.5;
    ctx.setLineDash(c.dash || []);
    polyline(ctx, grid.map((x, i) => [X(x), Y(curveVals[k][i])]));
  });
  ctx.restore();
  ctx.setLineDash([]);
  ctx.strokeStyle = COLORS.muted;
  ctx.lineWidth = 1;
  polyline(ctx, [[F.x0, F.y1], [F.x1, F.y1]]);
  ctx.setLineDash([3, 3]);
  polyline(ctx, [[X(0), F.y0], [X(0), F.y1]]);
  ctx.setLineDash([]);
  const st = niceStep(hi - lo, 7);
  for (let t = Math.ceil(lo / st) * st; t <= hi; t += st) text(ctx, String(Math.round(t)), X(t), h - 6, "center", COLORS.level);
  text(ctx, "density of x₁", 4, legend ? 10 : F.y0 + 8, "left", COLORS.level);
  if (legend) legendRow(ctx, curves.map((c) => ({ label: c.label, color: c.color, dash: c.dash })), F.x1, 10);
  ctx.restore();
}

/**
 * Right-side fraction over steps.
 *   series: [{ data, color }]   — one value per step (index = step)
 *   hlines: [{ y, color, dash, label }]
 *   stairs: [{ data, color }]   — exact fraction of the current level, drawn as a band
 *   vlines: [t, …]              — level boundaries
 */
export function lineChart(ctx, w, h, { T, series = [], hlines = [], stairs = [], vlines = [] }) {
  const F = frame(ctx, w, h);
  const X = (t) => F.x0 + (t / Math.max(1, T)) * (F.x1 - F.x0);
  const Y = (y) => F.y1 - y * (F.y1 - F.y0);
  ctx.save();
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  for (const y of [0, 0.25, 0.5, 0.75, 1]) {
    polyline(ctx, [[F.x0, Y(y)], [F.x1, Y(y)]]);
    text(ctx, y.toFixed(2), F.x0 - 4, Y(y) + 4, "right", COLORS.level);
  }
  ctx.strokeStyle = "#f3f4f6";
  for (const t of vlines) polyline(ctx, [[X(t), F.y0], [X(t), F.y1]]);
  for (const s of stairs) {
    ctx.strokeStyle = s.color;
    ctx.globalAlpha = 0.22;
    ctx.lineWidth = 9;
    ctx.lineJoin = "round";
    polyline(ctx, s.data.map((v, t) => [X(t), Y(v)]));
    ctx.globalAlpha = 1;
  }
  for (const l of hlines) {
    ctx.strokeStyle = l.color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash(l.dash || [6, 4]);
    polyline(ctx, [[F.x0, Y(l.y)], [F.x1, Y(l.y)]]);
    if (l.label) text(ctx, l.label, F.x1 - 2, Y(l.y) - 4, "right", l.color);
  }
  ctx.setLineDash([]);
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    polyline(ctx, s.data.map((v, t) => [X(t), Y(v)]));
  }
  text(ctx, "0", X(0), h - 6, "center", COLORS.level);
  text(ctx, String(Math.round(T / 2)), X(T / 2), h - 6, "center", COLORS.level);
  text(ctx, `${T} steps`, F.x1, h - 6, "right", COLORS.level);
  ctx.restore();
}

// ---- §3: the split and the barrier as functions of σ ------------------------

const splitCache = new Map();

/** Exact right-side fraction and barrier of p_σ on a log grid of σ (cached). */
function splitCurves(mix, sHi, sLo) {
  const key = `${JSON.stringify(mix)}|${sHi}|${sLo}`;
  if (splitCache.has(key)) return splitCache.get(key);
  const pts = [];
  const N = 140;
  for (let i = 0; i <= N; i++) {
    const s = sHi * Math.pow(sLo / sHi, i / N);
    const comps = perturb(mix, s);
    pts.push({ s, frac: rightFraction(comps), barrier: barrierHeight(comps) });
  }
  if (splitCache.size > 20) splitCache.delete(splitCache.keys().next().value);
  splitCache.set(key, pts);
  return pts;
}

/**
 * The chart of §3: two panels over one horizontal axis, σ on a log scale
 * decreasing to the right, so annealing reads left → right.
 *   top:    share on the right: exact for p_σ (black), and the particles (blue)
 *   bottom: barrier between the modes in nats: how hard crossing is
 * A dashed line splits σ at σ*, the largest σ at which the exact split is
 * within SETTLED of p_data's. Left of it (white) the split still moves while
 * the barrier is low; right of it (gray) only the barrier still rises.
 *   trail:   [{ s, f }] — the sandbox particles' fraction as σ changed
 *   current: { s, f }   — where they are now
 *   sTop, sEnd          — the sandbox's descent, marked on the axis
 */
const SETTLED = 0.01;
const ZONE_GRAY = "rgba(100,116,139,0.12)";

/** Centered text that shrinks until it fits in `room` pixels. */
function fitText(ctx, s, cx, y, room, size, weight, color) {
  let px = size;
  ctx.font = `${weight} ${px}px system-ui, sans-serif`;
  while (px > 9 && ctx.measureText(s).width > room) {
    px -= 0.5;
    ctx.font = `${weight} ${px}px system-ui, sans-serif`;
  }
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.fillText(s, cx, y);
}

/** Vertical axis title, reading bottom to top. */
function vtext(ctx, s, x, y, color) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-Math.PI / 2);
  text(ctx, s, 0, 0, "center", color);
  ctx.restore();
}

export function splitChart(ctx, w, h, { mix, sHi = 20, sLo = 0.3, sTop = 10, sEnd = 0.5, trail = [], current = null, goal }) {
  const pts = splitCurves(mix, sHi, sLo);
  const x0 = 56;
  const x1 = w - 16;
  const A = { y0: 52, y1: Math.round(52 + (h - 52 - 66) * 0.63) }; // split panel
  const B = { y0: A.y1 + 18, y1: h - 48 }; // barrier panel
  const bmax = Math.max(10, Math.ceil(Math.max(...pts.map((p) => p.barrier))));
  const X = (s) => x0 + ((Math.log(sHi) - Math.log(s)) / (Math.log(sHi) - Math.log(sLo))) * (x1 - x0);
  const Y = (f) => A.y1 - f * (A.y1 - A.y0);
  const YB = (b) => B.y1 - (Math.min(b, bmax) / bmax) * (B.y1 - B.y0);
  const clampS = (s) => Math.min(sHi, Math.max(sLo, s));
  const at = (s) => {
    const c = perturb(mix, s);
    return { frac: rightFraction(c), barrier: barrierHeight(c) };
  };
  const two = (f) => f.toFixed(2);
  const nats = (b) => (b < 9.95 ? b.toFixed(1) : b.toFixed(0));
  ctx.save();

  // ---- the two zones ----------------------------------------------------
  const iz = goal === undefined ? -1 : pts.findIndex((p) => Math.abs(p.frac - goal) <= SETTLED);
  const zs = iz > 0 ? pts[iz].s : null; // σ*, when both zones are on the chart
  const xz = zs === null ? null : X(zs);
  if (xz !== null) {
    ctx.fillStyle = ZONE_GRAY;
    ctx.fillRect(xz, 0, x1 - xz, B.y1);
    const z = pts[iz];
    const top = at(sTop);
    const end = at(sEnd);
    const room1 = xz - x0 - 12;
    const room2 = x1 - xz - 12;
    const moves = zs < sTop ? `${two(top.frac)} → ${two(z.frac)}` : "";
    const shut = end.barrier >= 4
      ? `barrier up to ${nats(end.barrier)} nats: crossing stops — no longer needed`
      : `barrier stays below ${nats(Math.max(end.barrier, z.barrier))} nats: crossing never stops here`;
    if (Math.min(room1, room2) >= 250) {
      fitText(ctx, moves ? `① the split still moves: ${moves}` : "① the split still moves",
        (x0 + xz) / 2, 20, room1, 12.5, 700, COLORS.truth);
      fitText(ctx, `barrier below ${nats(z.barrier)} nats: particles cross easily and follow it`,
        (x0 + xz) / 2, 37, room1, 11.5, 400, "#475569");
      fitText(ctx, `② the split is already final: ${two(z.frac)} → ${two(goal)}`,
        (xz + x1) / 2, 20, room2, 12.5, 700, COLORS.truth);
      fitText(ctx, shut, (xz + x1) / 2, 37, room2, 11.5, 400, "#475569");
    } else {
      // one zone too narrow for its own label: describe both across the top
      fitText(ctx, `① the split moves until σ ≈ ${zs.toPrecision(2)}${moves ? ` (${moves})` : ""}  ·  ② then it is final (${two(goal)})`,
        (x0 + x1) / 2, 20, x1 - x0, 12.5, 700, COLORS.truth);
      fitText(ctx, shut, (x0 + x1) / 2, 37, x1 - x0, 11.5, 400, "#475569");
    }
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    polyline(ctx, [[xz, 4], [xz, B.y1]]);
    ctx.setLineDash([]);
  } else if (goal !== undefined) {
    fitText(ctx, iz === 0
      ? `the split of p_σ is ${two(goal)} at every σ: nothing has to cross once the particles have spread`
      : `the split of p_σ is still moving at σ = ${sLo}`,
    (x0 + x1) / 2, 28, x1 - x0, 12.5, 700, COLORS.truth);
  }

  // ---- top panel: the split -----------------------------------------------
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(17,24,39,0.09)";
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    polyline(ctx, [[x0, Y(f)], [x1, Y(f)]]);
    text(ctx, f.toFixed(2), x0 - 6, Y(f) + 4, "right", COLORS.level);
  }
  vtext(ctx, "share on the right", 14, (A.y0 + A.y1) / 2, COLORS.level);
  if (goal !== undefined) {
    ctx.strokeStyle = COLORS.truth;
    ctx.lineWidth = 1.1;
    ctx.setLineDash([2, 4]);
    polyline(ctx, [[x0, Y(goal)], [x1, Y(goal)]]);
    ctx.setLineDash([]);
    text(ctx, `p_data: ${two(goal)}`, x1 - 4, Y(goal) - 6, "right", COLORS.truth);
  }
  ctx.strokeStyle = COLORS.truth;
  ctx.lineWidth = 2.4;
  polyline(ctx, pts.map((p) => [X(p.s), Y(p.frac)]));
  legendRow(ctx, [{ label: "where the particles should be: exact share of p_σ", color: COLORS.truth, width: 2.4 }], x0 + 8, A.y0 + 14, "left");
  legendRow(ctx, [{ label: "where they are: your particles", color: COLORS.annealed, kind: "dot" }], x0 + 8, A.y0 + 30, "left");

  // ---- bottom panel: the barrier -------------------------------------------
  ctx.strokeStyle = "rgba(17,24,39,0.09)";
  ctx.lineWidth = 1;
  for (const b of [0, 5, 10].filter((b) => b <= bmax)) {
    polyline(ctx, [[x0, YB(b)], [x1, YB(b)]]);
    text(ctx, String(b), x0 - 6, YB(b) + 4, "right", COLORS.level);
  }
  vtext(ctx, "barrier (nats)", 14, (B.y0 + B.y1) / 2, COLORS.level);
  ctx.fillStyle = "rgba(100,116,139,0.22)";
  ctx.beginPath();
  ctx.moveTo(X(pts[0].s), YB(0));
  for (const p of pts) ctx.lineTo(X(p.s), YB(p.barrier));
  ctx.lineTo(X(pts[pts.length - 1].s), YB(0));
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 1.8;
  polyline(ctx, pts.map((p) => [X(p.s), YB(p.barrier)]));
  text(ctx, "how hard crossing is: the barrier between the modes — the time to cross grows like e^barrier",
    x0 + 8, B.y0 + 11, "left", "#475569");

  // ---- the particles --------------------------------------------------------
  if (current) {
    const cx = X(clampS(current.s));
    ctx.strokeStyle = "rgba(37,99,235,0.3)";
    ctx.lineWidth = 1;
    polyline(ctx, [[cx, A.y0], [cx, B.y1]]);
  }
  if (trail.length > 1) {
    ctx.strokeStyle = COLORS.annealed;
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 1.8;
    ctx.lineJoin = "round";
    polyline(ctx, trail.map((p) => [X(clampS(p.s)), Y(p.f)]));
    ctx.globalAlpha = 1;
  }
  if (current) {
    const cs = clampS(current.s);
    const cx = X(cs);
    const dotAt = (y, r) => {
      ctx.fillStyle = COLORS.annealed;
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, y, r, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    };
    const cy = Y(current.f);
    dotAt(cy, 6);
    dotAt(YB(barrierHeight(perturb(mix, cs))), 4.5);
    const right = cx > x1 - 90;
    const below = cy < A.y1 - 24;
    text(ctx, `now ${current.f.toFixed(2)}`, cx + (right ? -10 : 10), cy + (below ? 17 : -10), right ? "right" : "left",
      COLORS.annealed, "600 12px system-ui, sans-serif");
  }

  // ---- shared σ axis ---------------------------------------------------------
  ctx.strokeStyle = COLORS.muted;
  ctx.lineWidth = 1;
  for (const s of [20, 10, 5, 2, 1, 0.5, 0.3].filter((s) => s <= sHi && s >= sLo)) {
    polyline(ctx, [[X(s), B.y1], [X(s), B.y1 + 4]]);
    if (xz !== null && Math.abs(X(s) - xz) < 28) continue; // the σ* label takes this spot
    const tag = s === sTop ? " · start" : s === sEnd ? " · end" : "";
    text(ctx, `${s}${tag}`, X(s), B.y1 + 17, "center", COLORS.level);
  }
  if (xz !== null) text(ctx, `σ ≈ ${zs.toPrecision(2)}`, xz, B.y1 + 17, "center", COLORS.ink, "700 11px system-ui, sans-serif");
  text(ctx, "noise level σ (log scale)   —   annealing runs left → right", (x0 + x1) / 2, h - 9, "center", COLORS.level);
  ctx.restore();
}

// ---- §2: x₁ of a few particles over time -----------------------------------

/**
 * Horizontal coordinate of a few particles against the step number. The two
 * modes are horizontal bands; a jump from one band to the other is a crossing,
 * marked with a ring.
 */
export function traceChart(ctx, w, h, { traces, colors, marks = [], t0, t1, means }) {
  const F = frame(ctx, w, h, { l: 70, r: 12, t: 22, b: 22 });
  const lo = Math.min(...means) - 6;
  const hi = Math.max(...means) + 6;
  const X = (t) => F.x0 + ((t - t0) / Math.max(1, t1 - t0)) * (F.x1 - F.x0);
  const Y = (v) => F.y1 - ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * (F.y1 - F.y0);
  ctx.save();
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(F.x0, F.y0, F.x1 - F.x0, Y(0) - F.y0);
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  for (const m of means) polyline(ctx, [[F.x0, Y(m)], [F.x1, Y(m)]]);
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = COLORS.muted;
  polyline(ctx, [[F.x0, Y(0)], [F.x1, Y(0)]]);
  ctx.setLineDash([]);
  text(ctx, "right mode", F.x0 - 6, Y(Math.max(...means)) + 4, "right", COLORS.ink);
  text(ctx, "left mode", F.x0 - 6, Y(Math.min(...means)) + 4, "right", COLORS.ink);
  text(ctx, "x₁ = 0", F.x0 - 6, Y(0) + 4, "right", COLORS.level);
  traces.forEach((tr, k) => {
    ctx.strokeStyle = colors[k % colors.length];
    ctx.lineWidth = 1.3;
    polyline(ctx, tr.filter(([t]) => t >= t0).map(([t, v]) => [X(t), Y(v)]));
  });
  const nMarks = marks.reduce((a, mk) => a + mk.filter(([t]) => t >= t0).length, 0);
  if (nMarks > 60) {
    label(ctx, `${nMarks} crossings in this window — too many to mark`, F.x1 - 4, F.y0 + 12, "right");
    marks = [];
  }
  marks.forEach((mk, k) => {
    ctx.strokeStyle = colors[k % colors.length];
    ctx.lineWidth = 2;
    for (const [t, v] of mk) {
      if (t < t0) continue;
      ctx.beginPath();
      ctx.arc(X(t), Y(v), 5, 0, 2 * Math.PI);
      ctx.stroke();
    }
  });
  text(ctx, String(Math.round(t0)), F.x0, h - 6, "left", COLORS.level);
  text(ctx, `step ${Math.round(t1)}`, F.x1, h - 6, "right", COLORS.level);
  text(ctx, "x₁ of the 8 highlighted particles over time — a jump between the bands is a crossing (○)", F.x0, 13, "left", COLORS.level);
  ctx.restore();
}

// ---- §5 ------------------------------------------------------------------------

/** Final right fraction of each seed for both samplers, with the exact value. */
export function stripPlot(ctx, w, h, { groups, truth }) {
  const F = frame(ctx, w, h);
  const Y = (y) => F.y1 - y * (F.y1 - F.y0);
  const colW = (F.x1 - F.x0) / groups.length;
  ctx.save();
  ctx.strokeStyle = COLORS.grid;
  for (const y of [0, 0.25, 0.5, 0.75, 1]) {
    polyline(ctx, [[F.x0, Y(y)], [F.x1, Y(y)]]);
    text(ctx, y.toFixed(2), F.x0 - 4, Y(y) + 4, "right", COLORS.level);
  }
  ctx.strokeStyle = COLORS.truth;
  ctx.setLineDash([6, 4]);
  ctx.lineWidth = 1.5;
  polyline(ctx, [[F.x0, Y(truth)], [F.x1, Y(truth)]]);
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
      polyline(ctx, [[cx - colW * 0.28, Y(m)], [cx + colW * 0.28, Y(m)]]);
    }
    text(ctx, g.label, cx, h - 6, "center", g.color);
  });
  ctx.restore();
}

// ---- ladder ------------------------------------------------------------------

/**
 * The noise ladder: one thumbnail per level showing the horizontal marginal
 * of p_σℓ, walked left to right (σ_L first). `active` highlights a level.
 */
export function ladderPlot(ctx, w, h, { mix, plan, active = -1 }) {
  const n = plan.length;
  const gap = 6;
  const cw = (w - gap * (n - 1)) / n;
  const lo = -16;
  const hi = 16;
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
    polyline(ctx, vals.map((v, i) => [x0 + (i / N) * cw, bottom - (v / ymax) * (bottom - top)]));
    const ell = n - k; // lecture numbering: σ_L walked first, σ_1 last
    text(ctx, `ℓ=${ell}`, x0 + cw / 2, 11, "center", COLORS.ink);
    text(ctx, `σ=${fmt(p.sigma)}`, x0 + cw / 2, 24, "center", COLORS.level);
    text(ctx, `η=${fmt(p.eta)}`, x0 + cw / 2, h - 8, "center", COLORS.level);
  });
  ctx.restore();
}

/** log p_σ(x, 0) along the horizontal axis, with the barrier annotated. */
export function slicePlot(ctx, w, h, comps, barrier, lo = -16, hi = 16) {
  const F = frame(ctx, w, h);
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
  polyline(ctx, vals.map((v, i) => [X(lo + ((hi - lo) * i) / N), Y(v)]));
  ctx.strokeStyle = COLORS.muted;
  polyline(ctx, [[F.x0, F.y1], [F.x1, F.y1]]);
  for (const t of [-15, -10, -5, 0, 5, 10, 15]) text(ctx, String(t), X(t), h - 6, "center", COLORS.level);
  text(ctx, "log p_σ(x₁, 0) along the axis through both modes", F.x0 + 4, F.y0 + 10, "left", COLORS.level);
  text(ctx, `barrier ≈ ${barrier.toFixed(1)} nats`, F.x1 - 2, F.y0 + 10, "right", COLORS.ink, "600 12px system-ui, sans-serif");
  ctx.restore();
}

function fmt(v) {
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  return v.toPrecision(2);
}

/**
 * Compact progress bar over the levels of a plan: one cell per level, the
 * finished part of the active level filled in.
 */
export function ladderBar(ctx, w, h, { plan, level, inLevel, done, color }) {
  const n = plan.length;
  const gap = 3;
  const cw = (w - gap * (n - 1)) / n;
  ctx.save();
  ctx.textAlign = "center";
  plan.forEach((p, k) => {
    const x0 = k * (cw + gap);
    const frac = done || k < level ? 1 : k === level ? inLevel / p.steps : 0;
    ctx.fillStyle = "#f3f4f6";
    ctx.fillRect(x0, 0, cw, h);
    ctx.fillStyle = color;
    ctx.globalAlpha = k === level && !done ? 0.9 : 0.35;
    ctx.fillRect(x0, 0, cw * frac, h);
    ctx.globalAlpha = 1;
    const active = k === level && !done;
    ctx.fillStyle = active && frac > 0.5 ? "#fff" : COLORS.ink;
    ctx.font = (active ? "600 " : "") + "10px system-ui, sans-serif";
    const txt = cw > 58 ? `σ=${fmt(p.sigma)}` : fmt(p.sigma);
    if (cw > 26) ctx.fillText(txt, x0 + cw / 2, h / 2 + 3.5);
  });
  ctx.restore();
}
