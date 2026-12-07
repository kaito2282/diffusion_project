// Reproduces the numbers quoted for §2 and §3 (see README, "Observations"):
//   node scripts/sandbox.mjs
// All runs use the exact score of the default target (d = 10, s = 1, π = 0.8),
// the demo step size η = 0.1 (s² + σ²), and seeds 1..10.
import { RNG } from "../src/math/rng.js";
import { twoModeMixture, perturb, rightFraction, barrierHeight } from "../src/math/gmm.js";
import { langevinStep, safeStep, fractionRight, initialParticles, noiseLadder } from "../src/samplers/langevin.js";

const mix = twoModeMixture({ sep: 10, std: 1, wRight: 0.8 });
const SEEDS = 10;
const ms = (a) => {
  const m = a.reduce((x, y) => x + y, 0) / a.length;
  const sd = Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / (a.length - 1));
  return `${m.toFixed(3)} ± ${sd.toFixed(3)}`;
};

// (1) exact split and barrier along the default ladder
console.log("## (1) exact right-side fraction and barrier of p_σ along the default ladder");
console.log("| σ | exact right fraction | barrier (nats) |\n|---|---|---|");
for (const s of noiseLadder(10, 0.5, 10)) {
  const c = perturb(mix, s);
  console.log(`| ${s.toPrecision(3)} | ${rightFraction(c).toFixed(3)} | ${barrierHeight(c).toFixed(1)} |`);
}

// (2) one noise level, all particles start in the left (light) mode
console.log("\n## (2) one level, N = 400 from the left mode, 2000 steps");
console.log("| σ | exact p_σ | final right fraction | crossings per particle |\n|---|---|---|---|");
for (const sigma of [0.5, 1, 1.5, 2, 10]) {
  const comps = perturb(mix, sigma);
  const eta = safeStep(mix, sigma);
  const fr = [];
  const cr = [];
  for (let seed = 1; seed <= SEEDS; seed++) {
    const { xs, ys } = initialParticles("left", 400, seed, mix);
    const side = Array.from(xs, (x) => Math.sign(x));
    const rng = new RNG(seed);
    let crossings = 0;
    for (let t = 0; t < 2000; t++) {
      langevinStep(comps, eta, xs, ys, rng);
      for (let i = 0; i < xs.length; i++) {
        if (xs[i] > 2.5 && side[i] < 0) { side[i] = 1; crossings++; }
        else if (xs[i] < -2.5 && side[i] > 0) { side[i] = -1; crossings++; }
      }
    }
    fr.push(fractionRight(xs));
    cr.push(crossings / xs.length);
  }
  console.log(`| ${sigma} | ${rightFraction(comps).toFixed(3)} | ${ms(fr)} | ${ms(cr)} |`);
}

// (3) the scheduler: equilibrate at σ = 10, then lower σ to 0.5 slowly or at once
console.log("\n## (3) scheduler, N = 500 from the left mode: 300 steps at σ = 10, descent, then 500 steps at σ = 0.5");
console.log("| descent | final right fraction |\n|---|---|");
function scheduler(seed, descentSteps) {
  const { xs, ys } = initialParticles("left", 500, seed, mix);
  const rng = new RNG(seed);
  const run = (sigma) => langevinStep(perturb(mix, sigma), safeStep(mix, sigma), xs, ys, rng);
  for (let t = 0; t < 300; t++) run(10);
  for (let t = 0; t < descentSteps; t++) run(10 * Math.pow(0.5 / 10, (t + 1) / descentSteps));
  for (let t = 0; t < 500; t++) run(0.5);
  return fractionRight(xs);
}
for (const T of [0, 100, 250, 500, 1000, 1500, 2000]) {
  const fr = [];
  for (let seed = 1; seed <= SEEDS; seed++) fr.push(scheduler(seed, T));
  console.log(`| ${T === 0 ? "quench (jump to 0.5)" : `geometric over ${T} steps`} | ${ms(fr)} |`);
}

// (4) one level for much longer: crossing at σ = 0.5 is rare, not impossible
console.log("\n## (4) one level, N = 400 from the left mode, right fraction over a long run");
console.log("| σ | after 2000 steps | after 15,000 steps | after 60,000 steps |\n|---|---|---|---|");
for (const sigma of [0.5, 10]) {
  const comps = perturb(mix, sigma);
  const eta = safeStep(mix, sigma);
  const at = { 2000: [], 15000: [], 60000: [] };
  for (let seed = 1; seed <= SEEDS; seed++) {
    const { xs, ys } = initialParticles("left", 400, seed, mix);
    const rng = new RNG(seed);
    for (let t = 1; t <= 60000; t++) {
      langevinStep(comps, eta, xs, ys, rng);
      if (at[t]) at[t].push(fractionRight(xs));
    }
  }
  console.log(`| ${sigma} | ${ms(at[2000])} | ${ms(at[15000])} | ${ms(at[60000])} |`);
}
