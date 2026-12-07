// Reproduces the observation table in README.md:
//   node scripts/presets.mjs
// For each preset of the web page: seeds 1..10, N = 1000 particles, final
// fraction of particles with x > 0, mean ± sample std over seeds, next to the
// exact value under p_{σ_1}.
import { twoModeMixture, perturb, rightFraction, barrierHeight } from "../src/math/gmm.js";
import { annealedPlan, fixedPlan, initialParticles, LangevinRun } from "../src/samplers/langevin.js";
import { BASE, PRESETS, describePatch } from "../src/presets.js";

const SEEDS = 10;
const fmt = (a) => {
  const ok = a.filter(Number.isFinite);
  const m = ok.reduce((x, y) => x + y, 0) / ok.length;
  const sd = Math.sqrt(ok.reduce((x, y) => x + (y - m) ** 2, 0) / (ok.length - 1));
  return `${m.toFixed(3)} ± ${sd.toFixed(3)}`;
};
console.log("| scenario | barrier at σ₁ (nats) | exact | fixed level | annealed |");
console.log("|---|---|---|---|---|");
for (const { label, patch } of PRESETS) {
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
      res[k].push(r.diverged ? NaN : r.fractionRight()); // a run that blew up has no fraction
      if (r.diverged) div[k]++;
    }
  }
  const cell = (k) => (div[k] === SEEDS ? "diverges" : fmt(res[k]) + (div[k] ? ` (${div[k]} diverged)` : ""));
  const name = Object.keys(patch).length ? `${label} (${describePatch(patch)})` : label;
  console.log(`| ${name} | ${barrierHeight(perturb(mix, c.sigmaMin)).toFixed(1)} | ${truth.toFixed(3)} | ${cell("fixed")} | ${cell("annealed")} |`);
}
