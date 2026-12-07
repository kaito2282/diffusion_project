// §4 — the final test: fixed-level vs. annealed Langevin with the same start,
// the same noise, the same final level and the same budget. Also draws the
// ladder thumbnails at the end of §3, which highlight the annealed sampler's
// current level.

import { state, set } from "../ui/state.js";
import { perturb, rightFraction, marginalX } from "../math/gmm.js";
import { initialParticles, LangevinRun, worstStepRatio } from "../samplers/langevin.js";
import { COLORS, View, fitCanvas, drawHeatmap, drawParticles, drawAxesOverlay, label, halfWidthFor, outsideNote } from "../viz/canvas.js";
import { histogram, histogramTop, lineChart, ladderPlot, ladderBar } from "../viz/plots.js";
import { BASE, PRESETS, describePatch } from "../presets.js";
import { $, mixture, plans } from "./common.js";

const BINS = 56;
let sim = null;
const anim = { playing: false, finishing: false };
const views = { fixed: new View(), annealed: new View() };
let applyingPreset = false;

export function rebuild() {
  stop();
  const mix = mixture();
  const p = plans();
  const init = initialParticles(state.init, state.n, state.seed, mix);
  const runs = {
    fixed: new LangevinRun({ mix, plan: p.fixed, init, seed: state.seed }),
    annealed: new LangevinRun({ mix, plan: p.annealed, init, seed: state.seed }),
  };
  const T = runs.annealed.totalSteps;
  // exact right fraction of the level the annealed sampler is at after t steps
  const levelFrac = p.annealed.map((q) => rightFraction(perturb(mix, q.sigma)));
  const stairs = [];
  for (let t = 0; t <= T; t++) stairs.push(levelFrac[Math.min(Math.floor(t / state.K), state.L - 1)]);
  const vlines = [];
  for (let l = 1; l < state.L; l++) vlines.push(l * state.K);
  sim = {
    mix, plans: p, runs, T, stairs, vlines,
    sigma1: perturb(mix, state.sigmaMin),
    truth: rightFraction(perturb(mix, state.sigmaMin)),
    // one vertical scale for both histograms for the whole run, set by the
    // final level σ_1: the curves stand still and the two sides compare directly
    histTop: histogramTop(perturb(mix, state.sigmaMin), state.n,
      (2 * halfWidthFor(state.sep, state.std, state.sigmaMin)) / BINS),
  };
  updateSchedulePanel();
  draw();
}

function updateSchedulePanel() {
  const { annealed, fixed } = sim.plans;
  $("budget").innerHTML = `budget L·K = <b>${state.L * state.K}</b> steps per particle, each`;
  for (const el of document.querySelectorAll(".goal-val")) el.textContent = sim.truth.toFixed(3);
  const r = Math.max(worstStepRatio(sim.mix, annealed), worstStepRatio(sim.mix, fixed));
  const el = $("stability");
  el.className = "warn";
  el.textContent = "";
  if (r >= 1) {
    el.classList.add("bad");
    el.textContent = `⚠ Unstable: at some level η_ℓ ≥ 2(s² + σ_ℓ²) (worst η/2v = ${r.toFixed(2)}). Expect divergence.`;
  } else if (r > 0.2) {
    el.textContent = `⚠ Large steps (η/2v up to ${r.toFixed(2)}): on a Gaussian this inflates the stationary variance by ${(100 * (1 / (1 - r) - 1)).toFixed(0)}%.`;
  }
  if (state.sigmaMax < state.sigmaMin) el.textContent += " σ_L is below σ_1: using σ_L = σ_1.";
  const initName = { uniform: "uniform start", gaussian: "centered Gaussian start", left: "left start", right: "right start" }[state.init];
  $("settings-summary").textContent =
    ` — d = ${state.sep}, s = ${state.std}, π = ${state.wRight} · σ ${Math.max(state.sigmaMax, state.sigmaMin).toPrecision(3)} → ${state.sigmaMin.toPrecision(3)} (${state.ladder}), ` +
    `L = ${state.L}, K = ${state.K}, δ = ${state.delta.toPrecision(3)} · N = ${state.n}, ${initName}, seed ${state.seed}`;
}

function drawSide(key) {
  const run = sim.runs[key];
  const color = COLORS[key];
  const cur = run.current;

  const big = $(`big-${key}`);
  big.textContent = run.diverged ? "diverged" : run.fractionRight().toFixed(3);
  big.classList.toggle("diverged", run.diverged);

  const bar = fitCanvas($(`bar-${key}`));
  ladderBar(bar.ctx, bar.w, bar.h, { plan: run.plan, level: run.level, inLevel: run.inLevel, done: run.done, color });

  const ell = run.plan.length - Math.min(run.level, run.plan.length - 1);
  const levelText = run.plan.length > 1 ? `level ℓ = ${ell}/${run.plan.length} · ` : "one level · ";
  $(`status-${key}`).innerHTML =
    `${levelText}σ = <b>${cur.sigma.toPrecision(3)}</b> · η = ${cur.eta.toPrecision(3)} · step <b>${run.t}</b> / ${run.totalSteps}`;

  const { ctx, w, h } = fitCanvas($(`plane-${key}`));
  const view = views[key].setHalfWidth(halfWidthFor(state.sep, state.std, cur.sigma)).size(w, h);
  drawHeatmap(ctx, view, run.comps);
  const outside = drawParticles(ctx, view, run.xs, run.ys, color);
  drawAxesOverlay(ctx, view); // labels on top of the particles
  if (outside) label(ctx, outsideNote(outside), w - 6, 14, "right");

  const hc = fitCanvas($(`hist-${key}`));
  const curves = [{ f: (x) => marginalX(sim.sigma1, x), color: COLORS.truth, label: "exact p_σ₁" }];
  if (cur.sigma !== state.sigmaMin) {
    const comps = run.comps;
    curves.push({ f: (x) => marginalX(comps, x), color: COLORS.level, dash: [5, 4], label: "exact, current level" });
  }
  histogram(hc.ctx, hc.w, hc.h, run.xs, { color, curves, lo: view.xmin, hi: view.xmax, bins: BINS, ymax: sim.histTop, legend: true });
}

function drawFraction() {
  const { ctx, w, h } = fitCanvas($("frac"));
  lineChart(ctx, w, h, {
    T: sim.T,
    series: ["fixed", "annealed"].map((key) => {
      const run = sim.runs[key];
      // a run that blew up stops; its line ends in a cross
      return { data: run.history, color: COLORS[key], end: run.diverged ? `diverged at step ${run.t}` : null };
    }),
    hlines: [{ y: sim.truth, color: COLORS.truth, label: `goal ${sim.truth.toFixed(3)}` }],
    // the band is the exact split of the level the annealed run is at; a diverged run is at no level after it stopped
    stairs: state.L > 1
      ? [{ data: sim.runs.annealed.diverged ? sim.stairs.slice(0, sim.runs.annealed.t + 1) : sim.stairs, color: COLORS.annealed }]
      : [],
    vlines: sim.vlines,
  });
  $("legend-band").hidden = state.L <= 1; // one level: no band to explain
}

/** The ladder thumbnails at the end of §3. */
function drawLadder() {
  const { ctx, w, h } = fitCanvas($("ladder"));
  const run = sim.runs.annealed;
  ladderPlot(ctx, w, h, { mix: sim.mix, plan: sim.plans.annealed, active: run.t > 0 ? run.level : -1 });
}

export function draw() {
  drawSide("fixed");
  drawSide("annealed");
  drawFraction();
  drawLadder();
}

function stepBoth() {
  const a = sim.runs.fixed.step();
  const b = sim.runs.annealed.step();
  return a || b;
}

function loop() {
  if (!anim.playing) return;
  let alive = true;
  if (anim.finishing) {
    const t0 = performance.now();
    while (alive && performance.now() - t0 < 30) alive = stepBoth();
  } else {
    for (let i = 0; i < state.speed && alive; i++) alive = stepBoth();
  }
  draw();
  if (!alive) return stop();
  requestAnimationFrame(loop);
}

function play(finishing = false) {
  if (sim.runs.annealed.over && sim.runs.fixed.over) rebuild();
  anim.finishing = finishing;
  if (anim.playing) return; // already looping; only the mode changed
  anim.playing = true;
  $("play").textContent = "❚❚ Pause";
  requestAnimationFrame(loop);
}

function stop() {
  anim.playing = false;
  anim.finishing = false;
  $("play").textContent = "▶ Play";
}

// ---- scenarios ------------------------------------------------------------

function presetNote(p) {
  const changes = Object.keys(p.patch).length
    ? `Default settings, except ${describePatch(p.patch)}.`
    : "All parameters at their defaults.";
  return `${p.note}<span class="changes">${changes} Selecting a scenario resets every other parameter to its default.</span>`;
}

function renderPresets() {
  const box = $("presets");
  PRESETS.forEach((p, i) => {
    const b = document.createElement("button");
    b.textContent = p.label;
    b.addEventListener("click", () => {
      for (const o of box.children) o.classList.remove("active");
      b.classList.add("active");
      $("preset-note").innerHTML = presetNote(p);
      applyingPreset = true;
      set({ ...BASE, ...p.patch });
      applyingPreset = false;
      rebuild(); // also when nothing changed: picking a scenario restarts it
      play();
    });
    box.appendChild(b);
    if (i === 0) b.classList.add("active");
  });
  $("preset-note").innerHTML = presetNote(PRESETS[0]);
}

/** Parameters changed by hand (not by a scenario button). */
export function onParams() {
  if (!applyingPreset) {
    for (const o of $("presets").children) o.classList.remove("active");
    $("preset-note").innerHTML =
      `Custom settings.<span class="changes">Open "All parameters" to see them; pick a scenario to return to a known case.</span>`;
  }
  rebuild();
}

export function init() {
  $("play").addEventListener("click", () => (anim.playing ? stop() : play()));
  $("finish").addEventListener("click", () => play(true));
  $("stepbtn").addEventListener("click", () => {
    stop();
    stepBoth();
    draw();
  });
  $("reset").addEventListener("click", () => rebuild());
  renderPresets();
  rebuild();
}

export const KEYS = new Set(["sep", "std", "wRight", "init", "n", "L", "K", "sigmaMax", "sigmaMin", "ladder", "delta", "seed"]);
