// §2 — Langevin at one noise level: 400 particles, 8 of them highlighted with
// their paths and their x₁ over time. Shows the dilemma: at small σ the
// particles almost never cross; at large σ they cross freely but sample a
// blurred p_σ. Each look at one σ runs for BUDGET steps and then pauses, the
// budget of the table on the page; ▶ Keep going lifts it.

import { state, set } from "../ui/state.js";
import { RNG } from "../math/rng.js";
import { perturb, rightFraction, marginalX, barrierHeight } from "../math/gmm.js";
import { langevinStep, safeStep, fractionRight } from "../samplers/langevin.js";
import { COLORS, View, fitCanvas, drawHeatmap, drawParticles, drawAxesOverlay, label, halfWidthFor, outsideNote } from "../viz/canvas.js";
import { histogram, histogramTop, traceChart } from "../viz/plots.js";
import { $, mixture, eventToWorld, Animator } from "./common.js";

const N = 400;
const HL = 8; // particles 0..7 are highlighted
const HL_COLORS = ["#2563eb", "#059669", "#c026d3", "#ca8a04", "#0891b2", "#dc2626", "#4f46e5", "#0f766e"];
const TRAIL = 30; // steps of path shown on the plane
const WINDOW = 2000; // steps shown in the trace chart
const STEPS_PER_FRAME = 4;
const BUDGET = 2000; // steps per look at one σ

const view = new View();
const sim = { seed: 0 };
let anim;

/** Put all particles at the start chosen in the menu, or at a clicked point. */
export function reset(at = null) {
  const mix = mixture();
  sim.rng = new RNG(++sim.seed);
  sim.xs = new Float64Array(N);
  sim.ys = new Float64Array(N);
  const left = mix[0];
  for (let i = 0; i < N; i++) {
    if (at) {
      sim.xs[i] = at[0] + 0.3 * sim.rng.normal();
      sim.ys[i] = at[1] + 0.3 * sim.rng.normal();
    } else if (state.trajInit === "uniform") {
      sim.xs[i] = sim.rng.uniform(-8, 8);
      sim.ys[i] = sim.rng.uniform(-8, 8);
    } else if (state.trajInit === "middle") {
      sim.xs[i] = 0.3 * sim.rng.normal();
      sim.ys[i] = 0.3 * sim.rng.normal();
    } else {
      sim.xs[i] = left.mx + 0.4 * sim.rng.normal();
      sim.ys[i] = left.my + 0.4 * sim.rng.normal();
    }
  }
  // side: −1 left, +1 right, 0 undecided. A crossing is counted when a particle
  // passes ±d/4 on the other side (hysteresis, so jitter at x₁ = 0 is not a crossing).
  sim.band = state.sep / 4;
  sim.side = Int8Array.from(sim.xs, (x) => (x > sim.band ? 1 : x < -sim.band ? -1 : 0));
  sim.t = 0;
  sim.trails = Array.from({ length: HL }, (_, k) => [[sim.xs[k], sim.ys[k]]]);
  sim.traces = Array.from({ length: HL }, (_, k) => [[0, sim.xs[k]]]);
  sim.marks = Array.from({ length: HL }, () => []);
  sim.looks = [];
  newLook();
}

/** Start a new look (new σ, noise switch, reset): restart the crossing count and run BUDGET more steps. */
export function newLook() {
  sim.since = sim.t;
  sim.crossings = 0;
  sim.stopAt = sim.t + BUDGET;
  // the spread of p_σ in each look still in the trace window sets its vertical range
  sim.looks.push({ t: sim.t, spread: Math.sqrt(state.std ** 2 + state.sigmaTraj ** 2) });
  if (anim) anim.play();
  draw();
}

function step() {
  const mix = mixture();
  const comps = perturb(mix, state.sigmaTraj);
  langevinStep(comps, safeStep(mix, state.sigmaTraj), sim.xs, sim.ys, sim.rng, state.trajNoise ? 1 : 0);
  sim.t++;
  const { xs, ys, side, band } = sim;
  for (let i = 0; i < N; i++) {
    const s = xs[i] > band ? 1 : xs[i] < -band ? -1 : 0;
    if (s !== 0 && s !== side[i]) {
      if (side[i] !== 0) {
        sim.crossings++;
        if (i < HL) sim.marks[i].push([sim.t, xs[i]]);
      }
      side[i] = s;
    }
  }
  for (let k = 0; k < HL; k++) {
    sim.trails[k].push([xs[k], ys[k]]);
    if (sim.trails[k].length > TRAIL) sim.trails[k].shift();
    if (sim.t % 2 === 0) sim.traces[k].push([sim.t, xs[k]]);
    while (sim.traces[k].length && sim.traces[k][0][0] < sim.t - WINDOW) sim.traces[k].shift();
    while (sim.marks[k].length && sim.marks[k][0][0] < sim.t - WINDOW) sim.marks[k].shift();
  }
}

export function draw() {
  const mix = mixture();
  const sigma = state.sigmaTraj;
  const comps = perturb(mix, sigma);

  // the plane: p_σ, the population, the highlighted paths
  const { ctx, w, h } = fitCanvas($("single-plane"));
  view.setHalfWidth(halfWidthFor(state.sep, state.std, sigma)).size(w, h);
  drawHeatmap(ctx, view, comps);
  const rest = { xs: sim.xs.subarray(HL), ys: sim.ys.subarray(HL) };
  const outside = drawParticles(ctx, view, rest.xs, rest.ys, COLORS.fixed, 1.5);
  for (let k = 0; k < HL; k++) {
    ctx.save();
    ctx.strokeStyle = HL_COLORS[k];
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    sim.trails[k].forEach(([x, y], i) => (i ? ctx.lineTo(view.px(x), view.py(y)) : ctx.moveTo(view.px(x), view.py(y))));
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = HL_COLORS[k];
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(view.px(sim.xs[k]), view.py(sim.ys[k]), 5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
  drawAxesOverlay(ctx, view);
  if (outside) label(ctx, outsideNote(outside), w - 6, 14, "right");

  // x₁ over time for the highlighted particles
  const tc = fitCanvas($("single-trace"));
  const t0 = Math.max(0, sim.t - WINDOW);
  while (sim.looks.length > 1 && sim.looks[1].t <= t0) sim.looks.shift(); // looks that left the window
  traceChart(tc.ctx, tc.w, tc.h, {
    traces: sim.traces,
    marks: sim.marks,
    colors: HL_COLORS,
    t0,
    t1: Math.max(WINDOW, sim.t),
    means: [mix[0].mx, mix[1].mx],
    spread: Math.max(...sim.looks.map((lk) => lk.spread)),
  });

  // histogram of all particles against p_σ and p_data, on a vertical scale set
  // by σ and the target (histogramTop), not by this frame's bars. p_data plays
  // no part in it: at large σ its narrow peaks would flatten everything else,
  // so they are cut at the top.
  const data = perturb(mix, 0);
  const bins = 64;
  const hc = fitCanvas($("single-hist"));
  histogram(hc.ctx, hc.w, hc.h, sim.xs, {
    color: COLORS.fixed,
    lo: view.xmin,
    hi: view.xmax,
    bins,
    ymax: histogramTop(comps, N, (view.xmax - view.xmin) / bins),
    legend: true,
    curves: [
      { f: (x) => marginalX(data, x), color: COLORS.truth, label: "p_data (the goal)" },
      { f: (x) => marginalX(comps, x), color: COLORS.level, dash: [5, 4], label: "p_σ (where this level leads)" },
    ],
  });

  // numbers
  $("single-right").textContent = `${(100 * fractionRight(sim.xs)).toFixed(0)}%`;
  $("single-psigma").textContent = `${(100 * rightFraction(comps)).toFixed(0)}%`;
  $("single-goal").textContent = `${(100 * rightFraction(data)).toFixed(0)}%`;
  $("single-barrier").textContent = barrierHeight(comps).toFixed(1);
  const perParticle = sim.crossings / N;
  $("single-cross").textContent = perParticle < 10 ? perParticle.toFixed(2) : perParticle.toFixed(0);
  $("single-cross-note").textContent = `crossings per particle in the last ${sim.t - sim.since} steps`;
  const look = (sim.t - sim.since).toLocaleString("en-US");
  const budget = BUDGET.toLocaleString("en-US");
  $("single-status").textContent = sim.stopAt === Infinity
    ? `${look} steps at this σ, past the ${budget}-step budget.`
    : sim.t >= sim.stopAt
      ? `Paused at ${budget} steps, the budget of the table below. ▶ Keep going for more.`
      : `Step ${look} of ${budget} at this σ.`;
}

export function init() {
  anim = new Animator($("single-plane").closest(".panel"), () => {
    for (let i = 0; i < STEPS_PER_FRAME && sim.t < sim.stopAt; i++) step();
    draw();
    return sim.t < sim.stopAt; // false pauses at the end of the look
  }, {
    autoplay: true,
    onState: (on) => {
      $("single-play").textContent = on ? "❚❚ Pause" : sim.t >= sim.stopAt ? "▶ Keep going" : "▶ Play";
    },
  });
  $("single-play").addEventListener("click", () => {
    if (!anim.playing && sim.t >= sim.stopAt) sim.stopAt = Infinity; // past the budget, on request
    anim.toggle();
  });
  $("single-reset").addEventListener("click", () => reset());
  for (const b of document.querySelectorAll("[data-sigma-traj]")) {
    b.addEventListener("click", () => set({ sigmaTraj: Number(b.dataset.sigmaTraj) }));
  }
  $("single-plane").addEventListener("click", (ev) => reset(eventToWorld(ev, $("single-plane"), view)));
  reset();
}
