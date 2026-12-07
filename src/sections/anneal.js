// §3 — "You are the noise scheduler". 500 particles run Langevin continuously
// at whatever σ the slider says. Their right-side fraction is traced on the
// two-phase chart (exact split and barrier of p_σ versus σ): lowered slowly,
// the particles follow the exact split while it still moves (large σ, low
// barrier); lowered at once (a quench), they keep the split of σ = 10 and meet
// a barrier they can no longer cross.

import { state, set } from "../ui/state.js";
import { RNG } from "../math/rng.js";
import { perturb, rightFraction, barrierHeight } from "../math/gmm.js";
import { langevinStep, safeStep, fractionRight, initialParticles } from "../samplers/langevin.js";
import { COLORS, View, fitCanvas, drawHeatmap, drawParticles, drawAxesOverlay, label, halfWidthFor, outsideNote } from "../viz/canvas.js";
import { splitChart } from "../viz/plots.js";
import { $, mixture, Animator } from "./common.js";

const N = 500;
const STEPS_PER_FRAME = 5;
export const SIGMA_TOP = 10;
export const SIGMA_END = 0.5;
export const SLOW_STEPS = 1000; // a slow anneal: from the current σ to 0.5, geometric, in this many steps
const TRAIL_MAX = 6000;

const view = new View();
const sb = { seed: 0, auto: null, syncing: false };
let anim;

function setSigma(sigma) {
  sb.syncing = true;
  set({ sigmaAnneal: sigma });
  sb.syncing = false;
}

export function reset() {
  const mix = mixture();
  sb.auto = null;
  setSigma(SIGMA_TOP);
  const init = initialParticles(state.annealInit, N, ++sb.seed, mix);
  sb.xs = init.xs;
  sb.ys = init.ys;
  sb.rng = new RNG(sb.seed);
  sb.t = 0;
  sb.trail = [{ s: SIGMA_TOP, f: fractionRight(sb.xs) }];
  draw();
}

function frame() {
  const mix = mixture();
  let sigma = state.sigmaAnneal;
  for (let i = 0; i < STEPS_PER_FRAME; i++) {
    if (sb.auto) {
      sigma = --sb.auto.left > 0 ? sigma * sb.auto.ratio : SIGMA_END;
      if (sb.auto.left <= 0) sb.auto = null;
    }
    langevinStep(perturb(mix, sigma), safeStep(mix, sigma), sb.xs, sb.ys, sb.rng);
    sb.t++;
    if (sb.t % 2 === 0) {
      sb.trail.push({ s: sigma, f: fractionRight(sb.xs) });
      if (sb.trail.length > TRAIL_MAX) sb.trail.shift();
    }
  }
  if (sigma !== state.sigmaAnneal) setSigma(sigma);
  draw();
}

export function draw() {
  const mix = mixture();
  const sigma = state.sigmaAnneal;
  const comps = perturb(mix, sigma);
  const frac = fractionRight(sb.xs);

  const c = fitCanvas($("split"));
  splitChart(c.ctx, c.w, c.h, {
    mix,
    trail: sb.trail,
    current: { s: sigma, f: frac },
    sTop: SIGMA_TOP,
    sEnd: SIGMA_END,
    goal: rightFraction(perturb(mix, 0)),
  });

  const { ctx, w, h } = fitCanvas($("anneal-plane"));
  view.setHalfWidth(halfWidthFor(state.sep, state.std, sigma)).size(w, h);
  drawHeatmap(ctx, view, comps);
  const outside = drawParticles(ctx, view, sb.xs, sb.ys, COLORS.annealed, 1.6);
  drawAxesOverlay(ctx, view);
  if (outside) label(ctx, outsideNote(outside), w - 6, 14, "right");

  $("anneal-sigma").textContent = sigma.toPrecision(3);
  $("anneal-right").textContent = `${(100 * frac).toFixed(0)}%`;
  $("anneal-psigma").textContent = `${(100 * rightFraction(comps)).toFixed(0)}%`;
  $("anneal-barrier").textContent = barrierHeight(comps).toFixed(1);
  $("anneal-steps").textContent = sb.t;
  $("anneal-mode").textContent = sb.auto ? "annealing slowly…" : "";
}

/** The slider moved. If the user moved it, manual control takes over. */
export function onSigma() {
  if (sb.syncing) return;
  sb.auto = null;
  sb.trail.push({ s: state.sigmaAnneal, f: fractionRight(sb.xs) });
  draw();
}

export function init() {
  anim = new Animator($("split").closest(".panel"), frame, {
    autoplay: true,
    onState: (on) => ($("anneal-play").textContent = on ? "❚❚ Pause" : "▶ Run"),
  });
  $("anneal-play").addEventListener("click", () => anim.toggle());
  $("anneal-reset").addEventListener("click", () => {
    reset();
    anim.play();
  });
  $("anneal-slow").addEventListener("click", () => {
    // geometric in σ, from wherever the slider is to 0.5, in SLOW_STEPS steps
    sb.auto = { ratio: Math.pow(SIGMA_END / state.sigmaAnneal, 1 / SLOW_STEPS), left: SLOW_STEPS };
    anim.play();
  });
  $("anneal-quench").addEventListener("click", () => {
    sb.auto = null;
    setSigma(SIGMA_END);
    sb.trail.push({ s: SIGMA_END, f: fractionRight(sb.xs) });
    anim.play();
    draw();
  });
  reset();
}
