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

/** Box { x0, x1, y0, y1 } of text drawn at (x, y) with the given alignment, plus a margin. */
function textBox(ctx, s, x, y, align = "left", font = FONT, m = 3) {
  ctx.font = font;
  const tw = ctx.measureText(s).width;
  const left = align === "center" ? x - tw / 2 : align === "right" ? x - tw : x;
  return { x0: left - m, x1: left + tw + m, y0: y - 10 - m, y1: y + 3 + m };
}

const overlaps = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

/** Whether the polyline [[x, y], …] passes through box b. */
function crosses(line, b) {
  for (let i = 1; i < line.length; i++) {
    const [xa, ya] = line[i - 1];
    const [xb, yb] = line[i];
    if (Math.max(xa, xb) < b.x0 || Math.min(xa, xb) > b.x1) continue;
    // the piece of the segment that lies within the box's x-range
    const ta = xb === xa ? 0 : Math.max(0, Math.min(1, (b.x0 - xa) / (xb - xa)));
    const tb = xb === xa ? 1 : Math.max(0, Math.min(1, (b.x1 - xa) / (xb - xa)));
    const ya2 = ya + (yb - ya) * ta;
    const yb2 = ya + (yb - ya) * tb;
    if (Math.max(ya2, yb2) >= b.y0 && Math.min(ya2, yb2) <= b.y1) return true;
  }
  return false;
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
 * A fixed top for histogram(): the tallest bar expected if all n particles sat
 * in one component of `comps` (the peak of N(·, s² + σ²)), plus 2.5 standard
 * deviations of the counting noise in a bin of width binWidth, plus 10%.
 * It depends on σ and the target only, so the curves stand still while the
 * bars move.
 */
export function histogramTop(comps, n, binWidth) {
  const peak = 1 / Math.sqrt(2 * Math.PI * Math.min(...comps.map((c) => c.v)));
  return 1.1 * (peak + 2.5 * Math.sqrt(peak / (n * binWidth)));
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
  }
  ctx.setLineDash([]);
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    polyline(ctx, s.data.map((v, t) => [X(t), Y(v)]));
    if (s.end && s.data.length) {
      const x = X(s.data.length - 1);
      const y = Y(s.data[s.data.length - 1]);
      polyline(ctx, [[x - 5, y - 5], [x + 5, y + 5]]);
      polyline(ctx, [[x - 5, y + 5], [x + 5, y - 5]]);
      text(ctx, s.end, x + 9, y + 4, "left", s.color, "600 12px system-ui, sans-serif");
    }
  }
  // labels of the horizontal lines last, on a white box, so a series ending on them leaves them readable
  for (const l of hlines) if (l.label) label(ctx, l.label, F.x1 - 2, Y(l.y) - 5, "right", l.color);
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

/**
 * Centered text that shrinks until it fits in `room` pixels. `s` may be a list:
 * the full wording first, shorter fallbacks after it. A fallback is used when
 * the wording before it would need a font under 10 px (the last one: 9 px).
 */
function fitText(ctx, s, cx, y, room, size, weight, color) {
  const alts = Array.isArray(s) ? s : [s];
  let pick = alts[alts.length - 1];
  let px = 9;
  for (let k = 0; k < alts.length; k++) {
    const floor = k === alts.length - 1 ? 9 : 10;
    let p = size;
    ctx.font = `${weight} ${p}px system-ui, sans-serif`;
    while (p > floor && ctx.measureText(alts[k]).width > room) {
      p -= 0.5;
      ctx.font = `${weight} ${p}px system-ui, sans-serif`;
    }
    if (ctx.measureText(alts[k]).width <= room) {
      pick = alts[k];
      px = p;
      break;
    }
  }
  ctx.font = `${weight} ${px}px system-ui, sans-serif`;
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.fillText(pick, cx, y);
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
  const B = { y0: A.y1 + 22, y1: h - 48 }; // barrier panel
  // at least 10 nats, so a low barrier looks low; 8% headroom keeps the curve
  // off the top panel; at most four tick intervals, whatever the target
  const btop = 1.08 * Math.max(10, ...pts.map((p) => p.barrier));
  const bstep = [5, 10, 20, 50, 100].find((st) => btop / st <= 4) ?? 200;
  const X = (s) => x0 + ((Math.log(sHi) - Math.log(s)) / (Math.log(sHi) - Math.log(sLo))) * (x1 - x0);
  const Y = (f) => A.y1 - f * (A.y1 - A.y0);
  const BP = B.y0 + 18; // top of the barrier plot, below the panel's title line
  const YB = (b) => B.y1 - (Math.min(b, btop) / btop) * (B.y1 - BP);
  const clampS = (s) => Math.min(sHi, Math.max(sLo, s));
  const at = (s) => {
    const c = perturb(mix, s);
    return { frac: rightFraction(c), barrier: barrierHeight(c) };
  };
  const two = (f) => f.toFixed(2);
  const nats = (b) => (b < 9.95 ? b.toFixed(1) : b.toFixed(0));
  // for "below X": the first tenth (whole nat from 10 on) strictly above b, so the claim holds
  const natsAbove = (b) => (b < 9.9 ? ((Math.floor(b * 10 + 1e-9) + 1) / 10).toFixed(1) : String(Math.floor(b) + 1));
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
    // The barrier only grows as σ falls, so its value at the end of the run is
    // the largest the run meets; "one peak" is said only when it is exactly 0.
    const shut = end.barrier >= 4
      ? [`barrier rises to ${nats(end.barrier)} nats: crossing becomes rare, but ≤ ${SETTLED} is left to move`,
        `barrier rises to ${nats(end.barrier)} nats: crossing becomes rare`, `barrier rises to ${nats(end.barrier)} nats`]
      : end.barrier === 0
        ? [`p_σ keeps one peak down to σ = ${sEnd}: no barrier, crossing never dies out`, `one peak down to σ = ${sEnd}: no barrier`]
        : [`barrier stays below ${natsAbove(end.barrier)} nats down to σ = ${sEnd}: crossing never dies out`,
          `barrier below ${natsAbove(end.barrier)} nats down to σ = ${sEnd}`];
    if (Math.min(room1, room2) >= 250) {
      fitText(ctx, moves ? [`① the split still moves: ${moves}`, `① still moving: ${moves}`] : "① the split still moves",
        (x0 + xz) / 2, 20, room1, 12.5, 700, COLORS.truth);
      fitText(ctx, z.barrier === 0
        ? ["no barrier yet (p_σ has one peak): particles cross freely and follow it", "no barrier yet: crossing is free"]
        : [`barrier below ${natsAbove(z.barrier)} nats: particles cross easily and follow it`,
          `barrier below ${natsAbove(z.barrier)} nats: crossing is easy`],
        (x0 + xz) / 2, 37, room1, 11.5, 400, "#475569");
      fitText(ctx, [`② the split barely moves: ${two(z.frac)} → ${two(goal)}`, `② barely moves: ${two(z.frac)} → ${two(goal)}`],
        (xz + x1) / 2, 20, room2, 12.5, 700, COLORS.truth);
      fitText(ctx, shut, (xz + x1) / 2, 37, room2, 11.5, 400, "#475569");
    } else {
      // one zone too narrow for its own label: describe both across the top
      fitText(ctx, [`① the split moves until σ ≈ ${zs.toPrecision(2)}${moves ? ` (${moves})` : ""}  ·  ② then it barely moves (→ ${two(goal)})`,
        `① moves until σ ≈ ${zs.toPrecision(2)}  ·  ② then barely (→ ${two(goal)})`],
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
  }
  ctx.strokeStyle = COLORS.truth;
  ctx.lineWidth = 2.4;
  const curve = pts.map((p) => [X(p.s), Y(p.frac)]);
  polyline(ctx, curve);

  // Labels of the top panel: each takes the first of its candidate places
  // that stays in the panel and clear of the black curve, the lines and the
  // labels placed before it; with no clear place, the first one.
  const goalLine = goal === undefined ? [] : [[x0, Y(goal)], [x1, Y(goal)]];
  const starLine = xz === null ? [] : [[xz, A.y0 - 10], [xz, A.y1 + 10]];
  const placed = [];
  const inPanel = (b) => b.x0 >= x0 && b.x1 <= x1 + 2 && b.y0 >= A.y0 - 8 && b.y1 <= A.y1 + 6;
  const pick = (cands, lines) =>
    cands.find((b) => inPanel(b) && !placed.some((q) => overlaps(b, q)) && !lines.some((ln) => crosses(ln, b))) ?? cands[0];

  const legend = [
    { label: "where the particles should be: exact share of p_σ", color: COLORS.truth, width: 2.4 },
    { label: "where they are: your particles", color: COLORS.annealed, kind: "dot" },
  ];
  ctx.font = FONT;
  const lw = 30 + Math.max(...legend.map((it) => ctx.measureText(it.label).width));
  const legendAt = (lx, ly) => ({ x0: lx, x1: lx + lw, y0: ly, y1: ly + 36 });
  // top left first; the corners the curve leaves empty when π is near 0 or 1 next
  const box = pick([
    legendAt(x0 + 3, A.y0 + 2), legendAt(x1 - 6 - lw, A.y1 - 40),
    legendAt(x1 - 6 - lw, A.y0 + 2), legendAt(x0 + 3, A.y1 - 40),
  ], [curve, goalLine, starLine]);
  placed.push(box);
  legendRow(ctx, [legend[0]], box.x0 + 5, box.y0 + 12, "left");
  legendRow(ctx, [legend[1]], box.x0 + 5, box.y0 + 28, "left");

  if (goal !== undefined) {
    const s = `p_data: ${two(goal)}`;
    const yg = Y(goal);
    const spot = pick([
      [x1 - 4, yg - 6, "right"], [x1 - 4, yg + 15, "right"], [x0 + 6, yg - 6, "left"], [x0 + 6, yg + 15, "left"],
    ].map(([tx, ty, al]) => ({ ...textBox(ctx, s, tx, ty, al, FONT, 1), tx, ty, al })), [curve, starLine]);
    placed.push(spot);
    text(ctx, s, spot.tx, spot.ty, spot.al, COLORS.truth);
  }

  // ---- bottom panel: the barrier -------------------------------------------
  ctx.strokeStyle = "rgba(17,24,39,0.09)";
  ctx.lineWidth = 1;
  for (let b = 0; b <= btop; b += bstep) {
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
    // preferred: right of the dot (left near the right edge), on the side away from the black curve
    const right = cx > x1 - 90;
    const probe = pts.find((p) => X(p.s) >= cx + (right ? -45 : 45)) ?? pts[pts.length - 1];
    const below = Y(probe.frac) <= cy;
    const NOW = "600 12px system-ui, sans-serif";
    const s = `now ${current.f.toFixed(2)}`;
    const cands = [];
    for (const side of [right, !right]) {
      for (const down of [below, !below]) {
        const tx = cx + (side ? -10 : 10);
        const ty = cy + (down ? 17 : -10);
        cands.push({ ...textBox(ctx, s, tx, ty, side ? "right" : "left", NOW), tx, ty, al: side ? "right" : "left" });
      }
    }
    const trailLine = trail.slice(-1500).map((p) => [X(clampS(p.s)), Y(p.f)]);
    const spot = pick(cands, [curve, trailLine, goalLine]);
    text(ctx, s, spot.tx, spot.ty, spot.al, COLORS.annealed, NOW);
  }

  // ---- shared σ axis ---------------------------------------------------------
  ctx.strokeStyle = COLORS.muted;
  ctx.lineWidth = 1;
  const star = xz === null ? null : `σ ≈ ${zs.toPrecision(2)}`;
  const BOLD = "700 11px system-ui, sans-serif";
  ctx.font = BOLD;
  const starHalf = star ? ctx.measureText(star).width / 2 : 0;
  // centered on the dashed line, but never past the canvas edge
  const starX = star ? Math.min(w - 3 - starHalf, Math.max(3 + starHalf, xz)) : 0;
  for (const s of [20, 10, 5, 2, 1, 0.5, 0.3].filter((s) => s <= sHi && s >= sLo)) {
    polyline(ctx, [[X(s), B.y1], [X(s), B.y1 + 4]]);
    ctx.font = FONT;
    const half = ctx.measureText(String(s)).width / 2;
    // a number that would touch the σ* label gives way to it
    if (star && X(s) + half + 10 > starX - starHalf && X(s) - half - 10 < starX + starHalf) continue;
    text(ctx, String(s), X(s), B.y1 + 17, "center", COLORS.level);
  }
  // where the sandbox's descent starts and ends, on a row of their own
  for (const [s, word] of [[sTop, "start"], [sEnd, "end"]]) {
    if (s <= sHi && s >= sLo) text(ctx, word, X(s), B.y1 + 29, "center", COLORS.level, "10px system-ui, sans-serif");
  }
  if (star) text(ctx, star, starX, B.y1 + 17, "center", COLORS.ink, BOLD);
  text(ctx, "noise level σ (log scale)   —   annealing runs left → right", (x0 + x1) / 2, h - 9, "center", COLORS.level);
  ctx.restore();
}

// ---- §2: x₁ of a few particles over time -----------------------------------

/**
 * Horizontal coordinate of a few particles against the step number. The two
 * modes are horizontal bands; a jump from one band to the other is a crossing,
 * marked with a ring. The vertical range covers both bands plus three standard
 * deviations of a component of p_σ (`spread`), so at large σ the paths fit too.
 */
export function traceChart(ctx, w, h, { traces, colors, marks = [], t0, t1, means, spread = 1 }) {
  const F = frame(ctx, w, h, { l: 70, r: 12, t: 22, b: 22 });
  const pad = Math.max(6, 3 * spread);
  const lo = Math.min(...means) - pad;
  const hi = Math.max(...means) + pad;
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
  // the three names sit at their lines, but at least 12 px apart (bands close together at small d or large σ)
  const yz = Y(0);
  const yr = Math.min(Y(Math.max(...means)), yz - 12);
  const yl = Math.max(Y(Math.min(...means)), yz + 12);
  text(ctx, "right mode", F.x0 - 6, yr + 4, "right", COLORS.ink);
  text(ctx, "left mode", F.x0 - 6, yl + 4, "right", COLORS.ink);
  text(ctx, "x₁ = 0", F.x0 - 6, yz + 4, "right", COLORS.level);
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
    // each label centered on its cell, without its "σ=" / "η=" when the cell is too narrow, and inside the canvas
    const put = (name, v, y, color) => {
      ctx.font = FONT;
      const full = `${name}=${v}`;
      const s = ctx.measureText(full).width <= cw + gap - 2 ? full : v;
      const half = ctx.measureText(s).width / 2;
      text(ctx, s, Math.min(w - 1 - half, Math.max(1 + half, x0 + cw / 2)), y, "center", color);
    };
    put("ℓ", String(ell), 11, COLORS.ink);
    put("σ", fmt(p.sigma), 24, COLORS.level);
    put("η", fmt(p.eta), h - 8, COLORS.level);
  });
  ctx.restore();
}

/**
 * log p_σ(x, 0) along the horizontal axis (the top 30 nats). `valley` comes
 * from valleyOf(): its barrier is drawn where it is, as a bracket from the
 * valley up to the level of the lower peak. The labels have a row of their
 * own above the curve.
 */
export function slicePlot(ctx, w, h, comps, valley, lo = -16, hi = 16) {
  const F = frame(ctx, w, h, { ...PAD, t: 24 });
  const N = 300;
  const vals = [];
  for (let i = 0; i <= N; i++) vals.push(logDensity(comps, lo + ((hi - lo) * i) / N, 0));
  const vmax = Math.max(...vals);
  const vmin = Math.max(Math.min(...vals), vmax - 30);
  const X = (x) => F.x0 + ((x - lo) / (hi - lo)) * (F.x1 - F.x0);
  const Y = (v) => F.y1 - ((Math.max(v, vmin) - vmin) / (vmax - vmin || 1)) * (F.y1 - F.y0);
  const BAR = "#475569";
  ctx.save();
  ctx.strokeStyle = COLORS.ink;
  ctx.lineWidth = 1.6;
  polyline(ctx, vals.map((v, i) => [X(lo + ((hi - lo) * i) / N), Y(v)]));
  ctx.strokeStyle = COLORS.muted;
  ctx.lineWidth = 1;
  polyline(ctx, [[F.x0, F.y1], [F.x1, F.y1]]);
  for (const t of [-15, -10, -5, 0, 5, 10, 15]) text(ctx, String(t), X(t), h - 6, "center", COLORS.level);
  const { barrier, peaks, valley: v } = valley;
  if (v) {
    // the climb out of the lighter mode: its peak's level, carried over to the valley, and the drop below it
    const low = peaks[0].l <= peaks[1].l ? peaks[0] : peaks[1];
    const xv = X(v.x);
    ctx.strokeStyle = BAR;
    ctx.setLineDash([2, 3]);
    polyline(ctx, [[X(low.x), Y(low.l)], [xv, Y(low.l)]]);
    ctx.setLineDash([]);
    ctx.lineWidth = 1.6;
    polyline(ctx, [[xv, Y(low.l)], [xv, Y(v.l)]]);
    polyline(ctx, [[xv - 4, Y(low.l)], [xv + 4, Y(low.l)]]);
    polyline(ctx, [[xv - 4, Y(v.l)], [xv + 4, Y(v.l)]]);
  }
  const BOLD = "600 12px system-ui, sans-serif";
  const right = v
    ? `barrier ≈ ${barrier.toFixed(barrier < 0.095 ? 2 : 1)} nats: the climb out of the lighter mode (bracket)`
    : "one peak, no valley: barrier 0";
  const rb = textBox(ctx, right, F.x1 - 2, 13, "right", BOLD);
  const title = "log p_σ(x₁, 0) along the axis through both modes";
  const tb = textBox(ctx, title, F.x0 + 4, 13, "left");
  text(ctx, tb.x1 + 12 <= rb.x0 ? title : "log p_σ(x₁, 0)", F.x0 + 4, 13, "left", COLORS.level);
  text(ctx, right, F.x1 - 2, 13, "right", v ? BAR : COLORS.ink, BOLD);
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
    ctx.font = (active ? "600 " : "") + "10px system-ui, sans-serif";
    const txt = cw > 58 ? `σ=${fmt(p.sigma)}` : fmt(p.sigma);
    if (cw > 26) {
      // dark on the light part; white where the active level's dark fill runs under it
      ctx.fillStyle = COLORS.ink;
      ctx.fillText(txt, x0 + cw / 2, h / 2 + 3.5);
      if (active && frac > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0, 0, cw * frac, h);
        ctx.clip();
        ctx.fillStyle = "#fff";
        ctx.fillText(txt, x0 + cw / 2, h / 2 + 3.5);
        ctx.restore();
      }
    }
  });
  ctx.restore();
}
