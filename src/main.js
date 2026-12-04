// Page wiring: §1 score explorer, §3 ladder, §4 side-by-side animation,
// §5 repeated seeds. All math lives in src/math and src/samplers.

import { state, set, onChange, bindInputs } from "./ui/state.js";
import { RNG } from "./math/rng.js";
import {
  twoModeMixture, perturb, score, logDensity, rightFraction, marginalX, barrierHeight,
} from "./math/gmm.js";
import {
  annealedPlan, fixedPlan, initialParticles, LangevinRun, worstStepRatio,
} from "./samplers/langevin.js";
import {
  COLORS, View, fitCanvas, drawHeatmap, drawScoreField, drawParticles, drawAxesOverlay,
} from "./viz/canvas.js";
import { histogram, lineChart, stripPlot, ladderPlot, slicePlot } from "./viz/plots.js";

const $ = (id) => document.getElementById(id);
const mixture = () => twoModeMixture(state);

/** Plans for the current settings (σ_L is clamped to be ≥ σ_1). */
function plans() {
  const c = {
    sigmaMax: Math.max(state.sigmaMax, state.sigmaMin),
    sigmaMin: state.sigmaMin,
    L: state.L,
    K: state.K,
    delta: state.delta,
    ladder: state.ladder,
  };
  return { annealed: annealedPlan(c), fixed: fixedPlan(c) };
}

// =========================================================================
// §1 Score explorer
// =========================================================================

const explorer = { view: new View(), burst: null, hover: null };

function drawExplorer() {
  const { ctx, w, h } = fitCanvas($("explorer"));
  const view = explorer.view.size(w, h);
  const comps = perturb(mixture(), state.sigmaExplore);
  drawHeatmap(ctx, view, comps);
  drawScoreField(ctx, view, comps);
  drawAxesOverlay(ctx, view);
  if (explorer.burst) drawParticles(ctx, view, explorer.burst.xs, explorer.burst.ys, "#c026d3", 2);
  const s = fitCanvas($("slice"));
  slicePlot(s.ctx, s.w, s.h, comps, barrierHeight(comps));
}

function explorerReadout(x, y) {
  const comps = perturb(mixture(), state.sigmaExplore);
  const [gx, gy] = score(comps, x, y);
  // posterior of the right component, r_R(x)
  const lr = Math.log(comps[1].w) - ((x - comps[1].mx) ** 2 + y * y) / (2 * comps[1].v);
  const ll = Math.log(comps[0].w) - ((x - comps[0].mx) ** 2 + y * y) / (2 * comps[0].v);
  const rR = 1 / (1 + Math.exp(ll - lr));
  $("explorer-readout").textContent =
    `x̃ = (${x.toFixed(2)}, ${y.toFixed(2)})   ∇log p_σ = (${gx.toFixed(2)}, ${gy.toFixed(2)})   ` +
    `|score| = ${Math.hypot(gx, gy).toFixed(2)}   r_R(x̃) = ${rR.toFixed(3)}   log p_σ = ${logDensity(comps, x, y).toFixed(2)}`;
}

function eventToWorld(ev, canvas, view) {
  const r = canvas.getBoundingClientRect();
  return [view.wx(ev.clientX - r.left), view.wy(ev.clientY - r.top)];
}

$("explorer").addEventListener("mousemove", (ev) => {
  const [x, y] = eventToWorld(ev, $("explorer"), explorer.view);
  explorer.hover = [x, y];
  explorerReadout(x, y);
});

// Click: drop 200 particles and run Langevin at the explorer's σ.
// Step size η = 0.1 (s² + σ²) keeps η / 2v = 0.05: stable, little bias.
$("explorer").addEventListener("click", (ev) => {
  const [x, y] = eventToWorld(ev, $("explorer"), explorer.view);
  const n = 200;
  explorer.burst = {
    xs: new Float64Array(n).fill(x),
    ys: new Float64Array(n).fill(y),
    rng: new RNG((Math.random() * 2 ** 31) | 0),
    t: 0,
  };
  if (!explorer.running) burstLoop();
});

$("burst-clear").addEventListener("click", () => {
  explorer.burst = null;
  $("burst-readout").textContent = "";
  drawExplorer();
});

function burstLoop() {
  const b = explorer.burst;
  if (!b || b.t >= 4000) {
    explorer.running = false;
    return;
  }
  explorer.running = true;
  const comps = perturb(mixture(), state.sigmaExplore);
  const eta = 0.1 * (state.std ** 2 + state.sigmaExplore ** 2);
  const noise = Math.sqrt(2 * eta);
  const g = [0, 0];
  for (let k = 0; k < 4; k++) {
    for (let i = 0; i < b.xs.length; i++) {
      score(comps, b.xs[i], b.ys[i], g);
      b.xs[i] += eta * g[0] + noise * b.rng.normal();
      b.ys[i] += eta * g[1] + noise * b.rng.normal();
    }
    b.t++;
  }
  let right = 0;
  for (const x of b.xs) if (x > 0) right++;
  $("burst-readout").textContent =
    `step ${b.t} · η = ${eta.toFixed(3)} · right side: ${((100 * right) / b.xs.length).toFixed(0)}% ` +
    `(exact under p_σ: ${(100 * rightFraction(comps)).toFixed(0)}%)`;
  drawExplorer();
  requestAnimationFrame(burstLoop);
}

// =========================================================================
// §4 Side-by-side comparison
// =========================================================================

let sim = null;
const anim = { playing: false, finishing: false };
const views = { fixed: new View(), annealed: new View() };

function buildSim() {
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
    mix,
    plans: p,
    runs,
    T,
    stairs,
    vlines,
    sigma1: perturb(mix, state.sigmaMin),
    truth: rightFraction(perturb(mix, state.sigmaMin)),
  };
  updateSchedulePanel();
}

function updateSchedulePanel() {
  const { annealed, fixed } = sim.plans;
  const a = annealed;
  $("budget").innerHTML =
    `Budget: L·K = <b>${state.L * state.K}</b> score evaluations per particle, for each sampler.<br>` +
    `Annealed η runs from ${a[0].eta.toPrecision(3)} (σ<sub>L</sub>) down to ${a.at(-1).eta.toPrecision(3)} (σ<sub>1</sub>); fixed uses η = ${fixed[0].eta.toPrecision(3)} throughout.`;
  const r = Math.max(worstStepRatio(sim.mix, a), worstStepRatio(sim.mix, fixed));
  const el = $("stability");
  el.className = "warn";
  if (r >= 1) {
    el.classList.add("bad");
    el.textContent = `Unstable: some level has η_ℓ ≥ 2(s² + σ_ℓ²) (worst ratio ${r.toFixed(2)}). Expect divergence.`;
  } else if (r > 0.2) {
    el.textContent = `Large steps (η/2v up to ${r.toFixed(2)}): on a Gaussian this inflates the stationary variance by ${(100 * (1 / (1 - r) - 1)).toFixed(0)}%.`;
  } else {
    el.textContent = "";
  }
  if (state.sigmaMax < state.sigmaMin) {
    el.textContent += " σ_L is below σ_1: using σ_L = σ_1.";
  }
}

function statusLine(run, label) {
  const p = run.current;
  const ell = run.plan.length - Math.min(run.level, run.plan.length - 1);
  const levelText = run.plan.length > 1 ? `level ℓ = ${ell} / ${run.plan.length} · ` : "";
  const frac = run.fractionRight();
  const div = run.diverged ? ' · <b style="color:#b91c1c">diverged</b>' : "";
  return (
    `${levelText}σ = ${p.sigma.toPrecision(3)} · η = ${p.eta.toPrecision(3)} · step ${run.t} / ${run.totalSteps}${div}<br>` +
    `${label} right side: <b>${frac.toFixed(3)}</b> &nbsp;(exact under p<sub>σ₁</sub>: ${sim.truth.toFixed(3)})`
  );
}

function drawSide(key) {
  const run = sim.runs[key];
  const color = COLORS[key];
  const { ctx, w, h } = fitCanvas($(`plane-${key}`));
  const view = views[key].size(w, h);
  drawHeatmap(ctx, view, run.comps);
  drawAxesOverlay(ctx, view);
  const outside = drawParticles(ctx, view, run.xs, run.ys, color);
  if (outside) {
    ctx.fillStyle = COLORS.level;
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`${outside} particles outside the view`, w - 6, 14);
  }
  $(`status-${key}`).innerHTML = statusLine(run, "");

  const hc = fitCanvas($(`hist-${key}`));
  const curves = [{ f: (x) => marginalX(sim.sigma1, x), color: COLORS.truth }];
  if (key === "annealed" && run.current.sigma !== state.sigmaMin) {
    const cur = run.comps;
    curves.push({ f: (x) => marginalX(cur, x), color: COLORS.level, dash: [5, 4] });
  }
  histogram(hc.ctx, hc.w, hc.h, run.xs, { color, curves });
}

function drawFraction() {
  const { ctx, w, h } = fitCanvas($("frac"));
  lineChart(ctx, w, h, {
    T: sim.T,
    series: [
      { data: sim.runs.fixed.history, color: COLORS.fixed },
      { data: sim.runs.annealed.history, color: COLORS.annealed },
    ],
    hlines: [{ y: sim.truth, color: COLORS.truth, label: `exact ${sim.truth.toFixed(3)}` }],
    stairs: state.L > 1 ? [{ data: sim.stairs, color: COLORS.annealed, dash: [2, 3] }] : [],
    vlines: sim.vlines,
  });
}

function drawLadder() {
  const { ctx, w, h } = fitCanvas($("ladder"));
  const run = sim.runs.annealed;
  ladderPlot(ctx, w, h, { mix: sim.mix, plan: sim.plans.annealed, active: run.t > 0 ? run.level : -1 });
}

function drawCompare() {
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
  drawCompare();
  if (!alive) return stop();
  requestAnimationFrame(loop);
}

function play(finishing = false) {
  if (sim.runs.annealed.done && sim.runs.fixed.done) {
    buildSim();
  }
  anim.playing = true;
  anim.finishing = finishing;
  $("play").textContent = "❚❚ Pause";
  requestAnimationFrame(loop);
}

function stop() {
  anim.playing = false;
  anim.finishing = false;
  $("play").textContent = "▶ Play";
}

$("play").addEventListener("click", () => (anim.playing ? stop() : play()));
$("finish").addEventListener("click", () => play(true));
$("stepbtn").addEventListener("click", () => {
  stop();
  stepBoth();
  drawCompare();
});
$("reset").addEventListener("click", () => {
  stop();
  buildSim();
  drawCompare();
});

// ---- presets ------------------------------------------------------------

const BASE = {
  sep: 10, std: 1, wRight: 0.8, init: "uniform", n: 1000, L: 10, K: 100,
  sigmaMax: 10, sigmaMin: 0.5, ladder: "geometric", delta: 0.05, seed: 1,
};

const PRESETS = [
  {
    label: "Default",
    patch: {},
    note: "Weights 0.2 / 0.8, symmetric uniform start. The fixed-level sampler keeps roughly the split it started with (≈ 0.5); the annealed sampler ends near the exact 0.8.",
  },
  {
    label: "All start on the left",
    patch: { init: "left" },
    note: "Every particle starts in the light (0.2) mode. Fixed-level Langevin never leaves it (fraction ≈ 0). Annealed: at the large-σ levels the barrier is gone and the particles redistribute.",
  },
  {
    label: "10× budget",
    patch: { K: 1000 },
    note: "Ten times more steps for both. The fixed-level fraction barely moves: the expected crossing time grows like e^barrier (≈ e^10 here), not like the number of steps.",
  },
  {
    label: "σ_L too small",
    patch: { init: "left", sigmaMax: 1.5 },
    note: "The ladder starts at σ_L = 1.5, where a barrier remains (check it in §1). Annealing helps only partly: it inherits some of the fixed-level failure.",
  },
  {
    label: "Too few levels",
    patch: { L: 2, K: 500 },
    note: "Only σ_L = 10 and σ_1 = 0.5. The top level equilibrates to the split of p_σL (≈ 0.61, the dotted line), and the jump straight to σ_1 freezes that split instead of the 0.8 of p_σ1.",
  },
  {
    label: "δ too large",
    patch: { delta: 1 },
    note: "η_L = δ σ_L²/σ_1² = 400 exceeds 2(s² + σ_L²) = 202: the annealed chain diverges at the top level. The fixed chain is stable but biased (wider modes, so it crosses more).",
  },
  {
    label: "Close modes",
    patch: { sep: 4 },
    note: "With d = 4 the barrier is under 2 nats: plain Langevin crosses often, and both samplers agree with the exact value.",
  },
];

function renderPresets() {
  const box = $("presets");
  PRESETS.forEach((p, i) => {
    const b = document.createElement("button");
    b.textContent = p.label;
    b.addEventListener("click", () => {
      for (const o of box.children) o.classList.remove("active");
      b.classList.add("active");
      $("preset-note").textContent = p.note;
      set({ ...BASE, ...p.patch });
      play();
    });
    box.appendChild(b);
    if (i === 0) b.classList.add("active");
  });
  $("preset-note").textContent = PRESETS[0].note;
}

// =========================================================================
// §5 Repeated seeds
// =========================================================================

let seedResults = null;

async function runSeeds() {
  const btn = $("run-seeds");
  btn.disabled = true;
  const mix = mixture();
  const p = plans();
  const truth = rightFraction(perturb(mix, state.sigmaMin));
  const R = state.seeds;
  const res = { fixed: [], annealed: [], diverged: { fixed: 0, annealed: 0 }, truth, R };
  seedResults = res;
  for (let s = 1; s <= R; s++) {
    const init = initialParticles(state.init, state.n, s, mix);
    for (const key of ["fixed", "annealed"]) {
      const run = new LangevinRun({ mix, plan: p[key], init, seed: s }).run();
      res[key].push(run.fractionRight());
      if (run.diverged) res.diverged[key]++;
    }
    $("seed-progress").textContent = `seed ${s} / ${R}`;
    drawSeeds();
    await new Promise((r) => setTimeout(r, 0));
  }
  $("seed-progress").textContent = `done: ${R} seeds × ${state.n} particles × ${state.L * state.K} steps`;
  btn.disabled = false;
}

function stats(a) {
  const m = a.reduce((x, y) => x + y, 0) / a.length;
  const sd = a.length > 1 ? Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / (a.length - 1)) : 0;
  return { m, sd };
}

function drawSeeds() {
  const { ctx, w, h } = fitCanvas($("strip"));
  const r = seedResults;
  stripPlot(ctx, w, h, {
    truth: r ? r.truth : rightFraction(perturb(mixture(), state.sigmaMin)),
    groups: [
      { label: "fixed level", color: COLORS.fixed, values: r ? r.fixed : [] },
      { label: "annealed", color: COLORS.annealed, values: r ? r.annealed : [] },
    ],
  });
  if (!r || !r.fixed.length) {
    $("seed-table").innerHTML = '<p class="readout">Press Run.</p>';
    return;
  }
  const row = (key, label) => {
    const { m, sd } = stats(r[key]);
    const dv = r.diverged[key] ? ` (${r.diverged[key]} diverged)` : "";
    return `<tr><td class="${key}">${label}${dv}</td><td>${m.toFixed(3)}</td><td>${sd.toFixed(3)}</td><td>${Math.abs(m - r.truth).toFixed(3)}</td></tr>`;
  };
  const binom = Math.sqrt((r.truth * (1 - r.truth)) / state.n);
  $("seed-table").innerHTML =
    `<table><thead><tr><th>right-side fraction</th><th>mean</th><th>std over seeds</th><th>|mean − exact|</th></tr></thead><tbody>` +
    `<tr><td>exact under p<sub>σ₁</sub></td><td>${r.truth.toFixed(3)}</td><td>—</td><td>—</td></tr>` +
    row("fixed", "fixed level") +
    row("annealed", "annealed") +
    `</tbody></table>` +
    `<p class="readout">${r.fixed.length} of ${r.R} seeds. For reference, ${state.n} perfect independent draws from p<sub>σ₁</sub> would give a std of √(p(1−p)/N) = ${binom.toFixed(3)}.</p>`;
}

$("run-seeds").addEventListener("click", runSeeds);

// =========================================================================
// Reactions to parameter changes
// =========================================================================

const EXPLORER_KEYS = new Set(["sep", "std", "wRight", "sigmaExplore"]);
const SIM_KEYS = new Set(["sep", "std", "wRight", "init", "n", "L", "K", "sigmaMax", "sigmaMin", "ladder", "delta", "seed"]);

onChange((keys) => {
  if (keys.some((k) => EXPLORER_KEYS.has(k))) drawExplorer();
  if (keys.some((k) => SIM_KEYS.has(k))) {
    stop();
    buildSim();
    drawCompare();
    if (seedResults) {
      seedResults = null;
      $("seed-progress").textContent = "settings changed — press Run again";
      drawSeeds();
    }
  }
});

let resizeTimer = 0;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    drawExplorer();
    drawCompare();
    drawSeeds();
  }, 100);
});

// =========================================================================
// Start
// =========================================================================

if (window.renderMathInElement) {
  window.renderMathInElement(document.body, {
    delimiters: [
      { left: "$$", right: "$$", display: true },
      { left: "$", right: "$", display: false },
    ],
    ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
  });
}
bindInputs();
renderPresets();
buildSim();
drawExplorer();
drawCompare();
drawSeeds();
