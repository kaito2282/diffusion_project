// §5 — repeat the §4 comparison over seeds 1..R and summarize the final
// right-side fraction of each sampler against the exact value.

import { state } from "../ui/state.js";
import { perturb, rightFraction } from "../math/gmm.js";
import { initialParticles, LangevinRun } from "../samplers/langevin.js";
import { COLORS, fitCanvas } from "../viz/canvas.js";
import { stripPlot } from "../viz/plots.js";
import { $, mixture, plans } from "./common.js";

let results = null;
let token = 0;

async function run() {
  const my = ++token;
  $("run-seeds").disabled = true;
  const mix = mixture();
  const p = plans();
  const truth = rightFraction(perturb(mix, state.sigmaMin));
  const R = state.seeds;
  const res = { fixed: [], annealed: [], diverged: { fixed: 0, annealed: 0 }, truth, R, n: state.n };
  results = res;
  for (let s = 1; s <= R; s++) {
    const init = initialParticles(state.init, state.n, s, mix);
    for (const key of ["fixed", "annealed"]) {
      const r = new LangevinRun({ mix, plan: p[key], init, seed: s }).run();
      res[key].push(r.diverged ? NaN : r.fractionRight()); // a run that blew up has no fraction
      if (r.diverged) res.diverged[key]++;
    }
    if (my !== token) return; // settings changed mid-run
    $("seed-progress").textContent = `seed ${s} / ${R}`;
    $("seed-bar").style.width = `${(100 * s) / R}%`;
    draw();
    await new Promise((r) => setTimeout(r, 0));
  }
  $("seed-progress").textContent = `done: ${R} seeds × ${state.n} particles × ${state.L * state.K} steps`;
  $("run-seeds").disabled = false;
}

function stats(a) {
  const m = a.reduce((x, y) => x + y, 0) / a.length;
  const sd = a.length > 1 ? Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / (a.length - 1)) : 0;
  return { m, sd };
}

export function draw() {
  const { ctx, w, h } = fitCanvas($("strip"));
  const r = results;
  stripPlot(ctx, w, h, {
    truth: r ? r.truth : rightFraction(perturb(mixture(), state.sigmaMin)),
    groups: [
      { label: "fixed level", color: COLORS.fixed, values: r ? r.fixed.filter(Number.isFinite) : [] },
      { label: "annealed", color: COLORS.annealed, values: r ? r.annealed.filter(Number.isFinite) : [] },
    ],
  });
  if (!r || !r.fixed.length) {
    $("seed-table").innerHTML = '<p class="readout">Press Run. Each seed takes a fraction of a second with the default settings.</p>';
    return;
  }
  const row = (key, name) => {
    const vals = r[key].filter(Number.isFinite);
    if (!vals.length) return `<tr><td class="${key}">${name}</td><td colspan="3">diverged in every seed</td></tr>`;
    const { m, sd } = stats(vals);
    const dv = r.diverged[key] ? ` (${r.diverged[key]} diverged)` : "";
    return `<tr><td class="${key}">${name}${dv}</td><td>${m.toFixed(3)}</td><td>${sd.toFixed(3)}</td><td>${Math.abs(m - r.truth).toFixed(3)}</td></tr>`;
  };
  const binom = Math.sqrt((r.truth * (1 - r.truth)) / r.n);
  $("seed-table").innerHTML =
    `<table><thead><tr><th>final right-side fraction</th><th>mean</th><th>std over seeds</th><th>|mean − exact|</th></tr></thead><tbody>` +
    `<tr><td>exact under p<sub>σ₁</sub></td><td>${r.truth.toFixed(3)}</td><td>—</td><td>—</td></tr>` +
    row("fixed", "fixed level") +
    row("annealed", "annealed") +
    `</tbody></table>` +
    `<p class="readout">${r.fixed.length} of ${r.R} seeds, ${r.n} particles each. For scale: ${r.n} perfect independent draws from ` +
    `p<sub>σ₁</sub> would give a std of √(p(1−p)/N) = ${binom.toFixed(3)}. A small std with a large error means a bias, not bad luck.</p>`;
}

/** Settings changed: earlier results no longer apply. */
export function invalidate() {
  if (!results) return;
  token++;
  results = null;
  $("run-seeds").disabled = false;
  $("seed-bar").style.width = "0";
  $("seed-progress").textContent = "settings changed — press Run again";
  draw();
}

export function init() {
  $("run-seeds").addEventListener("click", run);
  draw();
}
