// Fixed-level and annealed Langevin dynamics on an analytic Gaussian mixture.
//
// Both samplers are the same inner loop (Lecture 2, slide 43):
//
//   x̃_{n+1} = x̃_n + η_ℓ s(x̃_n, σ_ℓ) + √(2 η_ℓ) ε_n,   ε_n ~ N(0, I)
//
// and differ only in the "plan" — the list of (σ, η, number of steps):
//
//   annealed : σ_L > … > σ_1, K steps each, η_ℓ = δ σ_ℓ² / σ_1²   (slide 44)
//   fixed    : σ_1 only,       L·K steps,    η   = δ
//
// So both end at the same smallest level σ_1 with the same step size there,
// and both spend exactly L·K score evaluations per particle.

import { RNG } from "../math/rng.js";
import { perturb, score, rightFraction } from "../math/gmm.js";

/** Noise ladder σ_L, …, σ_1 in the order it is walked (largest first). */
export function noiseLadder(sigmaMax, sigmaMin, L, kind = "geometric") {
  if (L === 1) return [sigmaMin];
  const out = [];
  for (let i = 0; i < L; i++) {
    const t = i / (L - 1); // 0 → σ_max, 1 → σ_min
    out.push(
      kind === "linear"
        ? sigmaMax + (sigmaMin - sigmaMax) * t
        : sigmaMax * Math.pow(sigmaMin / sigmaMax, t),
    );
  }
  return out;
}

export function annealedPlan({ sigmaMax, sigmaMin, L, K, delta, ladder = "geometric" }) {
  const s1sq = sigmaMin * sigmaMin;
  return noiseLadder(sigmaMax, sigmaMin, L, ladder).map((sigma) => ({
    sigma,
    eta: (delta * sigma * sigma) / s1sq,
    steps: K,
  }));
}

export function fixedPlan({ sigmaMin, L, K, delta }) {
  return [{ sigma: sigmaMin, eta: delta, steps: L * K }];
}

/** Initial particle positions; identical for both samplers given the seed. */
export function initialParticles(kind, n, seed, mix) {
  const rng = new RNG(seed ^ 0x9e3779b9);
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  const left = mix.reduce((a, c) => (c.mx < a.mx ? c : a));
  const right = mix.reduce((a, c) => (c.mx > a.mx ? c : a));
  for (let i = 0; i < n; i++) {
    switch (kind) {
      case "gaussian": // N(0, 3² I): symmetric, centered between the modes
        xs[i] = 3 * rng.normal();
        ys[i] = 3 * rng.normal();
        break;
      case "left": // every particle near the left mode
        xs[i] = left.mx + 0.5 * rng.normal();
        ys[i] = left.my + 0.5 * rng.normal();
        break;
      case "right":
        xs[i] = right.mx + 0.5 * rng.normal();
        ys[i] = right.my + 0.5 * rng.normal();
        break;
      default: // "uniform" on the square [−8, 8]²
        xs[i] = rng.uniform(-8, 8);
        ys[i] = rng.uniform(-8, 8);
    }
  }
  return { xs, ys };
}

/**
 * A Langevin run that can be advanced one step at a time (for animation) or
 * run to completion (for repeated-seed experiments).
 */
export class LangevinRun {
  constructor({ mix, plan, init, seed }) {
    this.mix = mix;
    this.plan = plan;
    this.xs = Float64Array.from(init.xs);
    this.ys = Float64Array.from(init.ys);
    this.n = this.xs.length;
    this.rng = new RNG(seed);
    this.totalSteps = plan.reduce((a, p) => a + p.steps, 0);
    this.level = 0; // index into plan
    this.inLevel = 0; // steps taken at the current level
    this.t = 0; // total steps taken
    this.comps = perturb(mix, plan[0].sigma);
    this.diverged = false;
    this.history = [this.fractionRight()]; // right fraction after each step
  }

  get done() {
    return this.t >= this.totalSteps;
  }

  get current() {
    return this.plan[Math.min(this.level, this.plan.length - 1)];
  }

  step() {
    if (this.done) return false;
    const { eta } = this.plan[this.level];
    const noise = Math.sqrt(2 * eta);
    const g = [0, 0];
    const { xs, ys, comps, rng } = this;
    let blowUp = false;
    for (let i = 0; i < this.n; i++) {
      score(comps, xs[i], ys[i], g);
      xs[i] += eta * g[0] + noise * rng.normal();
      ys[i] += eta * g[1] + noise * rng.normal();
      if (!(Math.abs(xs[i]) < 1e6)) blowUp = true; // also catches NaN
    }
    if (blowUp) this.diverged = true;
    this.t++;
    this.inLevel++;
    if (this.inLevel >= this.plan[this.level].steps && this.level < this.plan.length - 1) {
      this.level++; // hand the particles down to the next, smaller level
      this.inLevel = 0;
      this.comps = perturb(this.mix, this.plan[this.level].sigma);
    }
    this.history.push(this.fractionRight());
    return true;
  }

  run() {
    while (this.step());
    return this;
  }

  fractionRight() {
    let c = 0;
    for (let i = 0; i < this.n; i++) if (this.xs[i] > 0) c++;
    return c / this.n;
  }

  /** Right fraction of the level the run is currently at (exact). */
  currentTargetFraction() {
    return rightFraction(this.comps);
  }
}

/**
 * Stability check for the unadjusted Langevin step. Along any direction the
 * log-density of p_σ curves at most like 1/v_min with v_min = min_k s_k² + σ²,
 * and on a Gaussian of variance v the step is stable only if η < 2v.
 * Returns the worst ratio η / (2 v_min) over the plan (≥ 1 → diverges).
 */
export function worstStepRatio(mix, plan) {
  const s2min = Math.min(...mix.map((c) => c.s2));
  let worst = 0;
  for (const p of plan) worst = Math.max(worst, p.eta / (2 * (s2min + p.sigma * p.sigma)));
  return worst;
}
