// Correctness checks for the math core. Run with: npm test  (node --test)
import { test } from "node:test";
import assert from "node:assert/strict";
import { RNG } from "../src/math/rng.js";
import {
  twoModeMixture, perturb, logDensity, score, normCdf, rightFraction, marginalX,
  posterior, equalPosteriorX, barrierHeight,
} from "../src/math/gmm.js";
import {
  annealedPlan, fixedPlan, initialParticles, LangevinRun, noiseLadder,
  langevinStep, safeStep, fractionRight,
} from "../src/samplers/langevin.js";

const mix = twoModeMixture({ sep: 10, std: 1, wRight: 0.8 });

test("score equals the finite-difference gradient of log p_σ", () => {
  const h = 1e-5;
  for (const sigma of [0.3, 1, 5]) {
    const comps = perturb(mix, sigma);
    for (const [x, y] of [[0, 0], [-4.2, 1.3], [6, -2], [0.7, 3], [-15, 9]]) {
      const [gx, gy] = score(comps, x, y);
      const fx = (logDensity(comps, x + h, y) - logDensity(comps, x - h, y)) / (2 * h);
      const fy = (logDensity(comps, x, y + h) - logDensity(comps, x, y - h)) / (2 * h);
      assert.ok(Math.abs(gx - fx) < 1e-5 * (1 + Math.abs(fx)), `gx σ=${sigma} (${x},${y})`);
      assert.ok(Math.abs(gy - fy) < 1e-5 * (1 + Math.abs(fy)), `gy σ=${sigma} (${x},${y})`);
    }
  }
});

test("score stays finite far from every mode (log-sum-exp)", () => {
  const comps = perturb(mix, 0.1);
  const [gx, gy] = score(comps, 400, -300);
  assert.ok(Number.isFinite(gx) && Number.isFinite(gy));
});

test("p_σ integrates to one (grid quadrature)", () => {
  const comps = perturb(mix, 0.5);
  const h = 0.05;
  let s = 0;
  for (let x = -15; x <= 15; x += h) for (let y = -8; y <= 8; y += h) s += Math.exp(logDensity(comps, x, y));
  assert.ok(Math.abs(s * h * h - 1) < 1e-3);
});

test("normCdf matches known values", () => {
  assert.ok(Math.abs(normCdf(0) - 0.5) < 1e-7);
  assert.ok(Math.abs(normCdf(1.959963985) - 0.975) < 1e-6);
  assert.ok(Math.abs(normCdf(-1) - 0.158655254) < 1e-6);
});

test("exact right fraction agrees with Monte Carlo draws from p_σ", () => {
  const comps = perturb(twoModeMixture({ sep: 2, std: 1, wRight: 0.7 }), 1);
  const rng = new RNG(7);
  const n = 200000;
  let right = 0;
  for (let i = 0; i < n; i++) {
    const c = rng.uniform() < comps[0].w ? comps[0] : comps[1];
    if (c.mx + Math.sqrt(c.v) * rng.normal() > 0) right++;
  }
  assert.ok(Math.abs(right / n - rightFraction(comps)) < 0.005);
});

test("marginal of the horizontal coordinate integrates to one", () => {
  const comps = perturb(mix, 2);
  let s = 0;
  const h = 0.01;
  for (let x = -40; x <= 40; x += h) s += marginalX(comps, x) * h;
  assert.ok(Math.abs(s - 1) < 1e-6);
});

test("unadjusted Langevin on a Gaussian has variance v / (1 − η/(2v))", () => {
  // single component of variance v = 1, step η = 0.5 → stationary variance 4/3
  const g = [{ w: 1, mx: 0, my: 0, s2: 1 }];
  const eta = 0.5;
  const plan = [{ sigma: 0, eta, steps: 400 }];
  const init = initialParticles("gaussian", 20000, 3, g);
  const run = new LangevinRun({ mix: g, plan, init, seed: 3 }).run();
  let m2 = 0;
  for (const x of run.xs) m2 += x * x;
  const expected = 1 / (1 - eta / 2);
  assert.ok(Math.abs(m2 / run.n - expected) < 0.05, `${m2 / run.n} vs ${expected}`);
});

test("both samplers use the same number of score evaluations and end at σ_1", () => {
  const cfg = { sigmaMax: 10, sigmaMin: 0.5, L: 10, K: 100, delta: 0.05 };
  const a = annealedPlan(cfg);
  const f = fixedPlan(cfg);
  const steps = (p) => p.reduce((s, q) => s + q.steps, 0);
  assert.equal(steps(a), steps(f));
  assert.ok(Math.abs(a.at(-1).sigma - 0.5) < 1e-12);
  assert.ok(Math.abs(a.at(-1).eta - f[0].eta) < 1e-12);
  assert.ok(Math.abs(a[0].sigma - 10) < 1e-12);
});

test("noise ladder is descending for both spacings", () => {
  for (const kind of ["geometric", "linear"]) {
    const l = noiseLadder(20, 1, 8, kind);
    for (let i = 1; i < l.length; i++) assert.ok(l[i] < l[i - 1]);
  }
});

test("headline result: annealed recovers the 0.2/0.8 weights, fixed does not", () => {
  const cfg = { sigmaMax: 10, sigmaMin: 0.5, L: 10, K: 100, delta: 0.05 };
  const truth = rightFraction(perturb(mix, 0.5));
  const init = initialParticles("uniform", 1000, 1, mix);
  const fr = new LangevinRun({ mix, plan: fixedPlan(cfg), init, seed: 1 }).run().fractionRight();
  const an = new LangevinRun({ mix, plan: annealedPlan(cfg), init, seed: 1 }).run().fractionRight();
  assert.ok(Math.abs(an - truth) < 0.05, `annealed ${an}`);
  assert.ok(Math.abs(fr - truth) > 0.2, `fixed ${fr}`);
});

test("posteriors sum to one and r_R = ½ exactly on the boundary line", () => {
  for (const sigma of [0.5, 1, 3]) {
    const comps = perturb(mix, sigma);
    for (const [x, y] of [[-6, 0], [0, 2], [3.3, -1]]) {
      const r = posterior(comps, x, y);
      assert.ok(Math.abs(r[0] + r[1] - 1) < 1e-12);
    }
    const xs = equalPosteriorX(comps);
    assert.ok(Math.abs(posterior(comps, xs, 1.7)[1] - 0.5) < 1e-9, `σ=${sigma}`);
    // the heavier right mode pushes the line to the left of the midpoint
    assert.ok(xs < 0);
  }
});

test("without the noise term, Langevin is gradient ascent: it stops at the nearest center", () => {
  const comps = perturb(mix, 0.5);
  const xs = Float64Array.from([-2, -7, 1, 8]);
  const ys = Float64Array.from([1, -2, 0.5, 3]);
  const rng = new RNG(1);
  for (let t = 0; t < 400; t++) langevinStep(comps, safeStep(mix, 0.5), xs, ys, rng, 0);
  const target = [-5, -5, 5, 5];
  xs.forEach((x, i) => assert.ok(Math.abs(x - target[i]) < 1e-3 && Math.abs(ys[i]) < 1e-3, `particle ${i}`));
});

test("the demo step size is a fixed fraction of the narrowest variance at each σ", () => {
  for (const sigma of [0.1, 1, 10]) {
    const v = 1 + sigma * sigma;
    assert.ok(Math.abs(safeStep(mix, sigma) / v - 0.1) < 1e-12);
  }
});

test("barrier grows as σ shrinks while the split approaches the weights (§3 chart)", () => {
  let prev = { b: -1, f: 0 };
  for (const sigma of noiseLadder(10, 0.5, 10)) {
    const comps = perturb(mix, sigma);
    const b = barrierHeight(comps);
    const f = rightFraction(comps);
    assert.ok(b > prev.b && f > prev.f - 1e-12, `σ=${sigma}`);
    prev = { b, f };
  }
  // the split is essentially final while crossing is still easy
  const at19 = perturb(mix, 1.89);
  assert.ok(Math.abs(rightFraction(at19) - 0.8) < 0.01 && barrierHeight(at19) < 3);
  // why: with z = (d/2)/√(s²+σ²), split error = (π_R − π_L) Φ(−z) exactly, barrier ≈ z²/2
  for (const sigma of [0.5, 1, 1.89, 3, 10]) {
    const comps = perturb(mix, sigma);
    const z = 5 / Math.sqrt(1 + sigma * sigma);
    assert.ok(Math.abs(0.8 - rightFraction(comps) - 0.6 * normCdf(-z)) < 1e-12, `split σ=${sigma}`);
    if (sigma < 2) assert.ok(Math.abs(barrierHeight(comps) - (z * z) / 2) < 0.1, `barrier σ=${sigma}`);
  }
});

test("barrier ≈ z²/2 + ½ log(π_R/π_L) − log 2 for other weights too (zero constant for 0.2/0.8)", () => {
  // peak ≈ π_R, valley ≈ 2√(π_R π_L) e^{−z²/2} (both up to the same normalization);
  // the valley's offset from x₁ = 0 adds (½ log(π_L/π_R))²/(2z²) ≤ 0.08 here
  for (const wRight of [0.5, 0.8, 0.9]) {
    const m = twoModeMixture({ sep: 10, std: 1, wRight });
    for (const sigma of [0.5, 1, 1.5]) {
      const z = 5 / Math.sqrt(1 + sigma * sigma);
      const pred = (z * z) / 2 + 0.5 * Math.log(wRight / (1 - wRight)) - Math.log(2);
      assert.ok(Math.abs(barrierHeight(perturb(m, sigma)) - pred) < 0.12, `π=${wRight} σ=${sigma}`);
    }
  }
});

test("§3 sandbox: a slow descent follows the split, a quench freezes it", () => {
  const run = (seed, descent) => {
    const { xs, ys } = initialParticles("left", 300, seed, mix);
    const rng = new RNG(seed);
    const at = (sigma) => langevinStep(perturb(mix, sigma), safeStep(mix, sigma), xs, ys, rng);
    for (let t = 0; t < 300; t++) at(10);
    for (let t = 0; t < descent; t++) at(10 * Math.pow(0.5 / 10, (t + 1) / descent));
    for (let t = 0; t < 300; t++) at(0.5);
    return fractionRight(xs);
  };
  const mean = (f) => [1, 2, 3].reduce((a, s) => a + f(s), 0) / 3;
  const slow = mean((s) => run(s, 1000));
  const quench = mean((s) => run(s, 0));
  assert.ok(slow > 0.76, `slow ${slow}`);
  assert.ok(quench > 0.55 && quench < 0.68, `quench ${quench}`);
});
