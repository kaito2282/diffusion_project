// Reproduces the observation table in README.md:
//   node scripts/presets.mjs
// For each preset of the web page: seeds 1..10, N = 1000 particles, final
// fraction of particles with x > 0, mean ± sample std over seeds, next to the
// exact value under p_{σ_1}.
import { twoModeMixture, perturb, rightFraction, barrierHeight } from "../src/math/gmm.js";
import { annealedPlan, fixedPlan, initialParticles, LangevinRun } from "../src/samplers/langevin.js";

const BASE = { sep: 10, std: 1, wRight: 0.8, init: "uniform", n: 1000, L: 10, K: 100,
  sigmaMax: 10, sigmaMin: 0.5, ladder: "geometric", delta: 0.05 };
const PRESETS = [
  ["Default", {}],
  ["All start on the left", { init: "left" }],
  ["10× budget", { K: 1000 }],
  ["σ_L too small", { init: "left", sigmaMax: 1.5 }],
  ["Too few levels", { L: 2, K: 500 }],
  ["δ too large", { delta: 1 }],
  ["Close modes", { sep: 4 }],
];
const SEEDS = 10;
const fmt = (a) => {
  const ok = a.filter(Number.isFinite);
  const m = ok.reduce((x, y) => x + y, 0) / ok.length;
  const sd = Math.sqrt(ok.reduce((x, y) => x + (y - m) ** 2, 0) / (ok.length - 1));
  return `${m.toFixed(3)} ± ${sd.toFixed(3)}`;
};
console.log("| scenario | barrier at σ₁ (nats) | exact | fixed level | annealed |");
console.log("|---|---|---|---|---|");
for (const [name, patch] of PRESETS) {
  const c = { ...BASE, ...patch };
  const mix = twoModeMixture(c);
  const truth = rightFraction(perturb(mix, c.sigmaMin));
  const res = { fixed: [], annealed: [] };
  const div = { fixed: 0, annealed: 0 };
  const plans = { fixed: fixedPlan(c), annealed: annealedPlan(c) };
  for (let s = 1; s <= SEEDS; s++) {
    const init = initialParticles(c.init, c.n, s, mix);
    for (const k of ["fixed", "annealed"]) {
      const r = new LangevinRun({ mix, plan: plans[k], init, seed: s }).run();
      res[k].push(r.fractionRight());
      if (r.diverged) div[k]++;
    }
  }
  const cell = (k) => (div[k] === SEEDS ? "diverges" : fmt(res[k]) + (div[k] ? ` (${div[k]} diverged)` : ""));
  console.log(`| ${name} | ${barrierHeight(perturb(mix, c.sigmaMin)).toFixed(1)} | ${truth.toFixed(3)} | ${cell("fixed")} | ${cell("annealed")} |`);
}
