// Page wiring: §1 score explorer, §2 single-level trajectories, §3 ladder,
// §4 side-by-side animation, §5 repeated seeds. All math lives in src/math
// and src/samplers; nothing here changes what is computed, only what is shown.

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
  drawBoundary, drawArrow, label, halfWidthFor,
} from "./viz/canvas.js";
import {
  histogram, lineChart, stripPlot, ladderPlot, slicePlot, ladderBar, traceChart,
} from "./viz/plots.js";
import { BASE, PRESETS, describePatch } from "./presets.js";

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

function eventToWorld(ev, canvas, view) {
  const r = canvas.getBoundingClientRect();
  return [view.wx(ev.clientX - r.left), view.wy(ev.clientY - r.top)];
}

// =========================================================================
// §1 Score explorer
// =========================================================================

const explorer = { view: new View(), burst: null, hover: null, running: false };

function drawExplorer() {
  const { ctx, w, h } = fitCanvas($("explorer"));
  const view = explorer.view.size(w, h);
  const comps = perturb(mixture(), state.sigmaExplore);
  drawHeatmap(ctx, view, comps);
  if (state.showArrows) drawScoreField(ctx, view, comps);
  drawBoundary(ctx, view, comps);
  drawAxesOverlay(ctx, view);
  if (explorer.burst) drawParticles(ctx, view, explorer.burst.xs, explorer.burst.ys, COLORS.burst, 2);
  if (explorer.hover) {
    // the exact score at the cursor, as a highlighted arrow
    const [x, y] = explorer.hover;
    const [gx, gy] = score(comps, x, y);
    const m = Math.hypot(gx, gy);
    const px = view.px(x);
    const py = view.py(y);
    ctx.save();
    ctx.strokeStyle = COLORS.burst;
    ctx.fillStyle = COLORS.burst;
    ctx.lineWidth = 2.5;
    if (m > 1e-9) {
      const len = 70 * Math.tanh(m / 2);
      drawArrow(ctx, px, py, px + (gx / m) * len, py - (gy / m) * len, 8);
    }
    ctx.beginPath();
    ctx.arc(px, py, 3.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }
  const s = fitCanvas($("slice"));
  slicePlot(s.ctx, s.w, s.h, comps, barrierHeight(comps));
}

function showTooltip(ev, x, y) {
  const comps = perturb(mixture(), state.sigmaExplore);
  const [gx, gy] = score(comps, x, y);
  const lr = Math.log(comps[1].w) - ((x - comps[1].mx) ** 2 + y * y) / (2 * comps[1].v);
  const ll = Math.log(comps[0].w) - ((x - comps[0].mx) ** 2 + y * y) / (2 * comps[0].v);
  const rR = 1 / (1 + Math.exp(ll - lr));
  const tip = $("tooltip");
  tip.innerHTML =
    `x̃ = (${x.toFixed(2)}, ${y.toFixed(2)})<br>` +
    `<b>score</b> = (${gx.toFixed(2)}, ${gy.toFixed(2)}), |score| = ${Math.hypot(gx, gy).toFixed(2)}<br>` +
    `r<sub>R</sub>(x̃) = ${rR.toFixed(3)} &nbsp; r<sub>L</sub>(x̃) = ${(1 - rR).toFixed(3)}<br>` +
    `log p<sub>σ</sub>(x̃) = ${logDensity(comps, x, y).toFixed(2)}`;
  tip.hidden = false;
  tip.style.left = `${ev.clientX + 16}px`;
  tip.style.top = `${ev.clientY + 16}px`;
}

$("explorer").addEventListener("mousemove", (ev) => {
  const [x, y] = eventToWorld(ev, $("explorer"), explorer.view);
  explorer.hover = [x, y];
  showTooltip(ev, x, y);
  if (!explorer.running) drawExplorer();
});
$("explorer").addEventListener("mouseleave", () => {
  explorer.hover = null;
  $("tooltip").hidden = true;
  if (!explorer.running) drawExplorer();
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
  $("burst-readout").innerHTML =
    `step ${b.t} · η = ${eta.toFixed(3)}<br>right side: <b>${((100 * right) / b.xs.length).toFixed(0)}%</b> ` +
    `(exact under p<sub>σ</sub>: ${(100 * rightFraction(comps)).toFixed(0)}%)`;
  drawExplorer();
  requestAnimationFrame(burstLoop);
}

// =========================================================================
// §2 Single-level Langevin trajectories
// =========================================================================

const TRAJ_N = 8;
const TRAJ_COLORS = ["#2563eb", "#d9622b", "#059669", "#c026d3", "#ca8a04", "#0891b2", "#dc2626", "#4f46e5"];
const TRAJ_WINDOW = 2000; // steps shown in the trace
const traj = { view: new View(), playing: false, started: false };

function resetTraj() {
  const mix = mixture();
  const at = state.trajInit === "right" ? mix[1].mx : state.trajInit === "middle" ? 0 : mix[0].mx;
  const rng = new RNG(2024);
  traj.rng = rng;
  traj.t = 0;
  traj.rightSteps = 0;
  traj.crossings = 0;
  traj.parts = Array.from({ length: TRAJ_N }, () => {
    const x = at + 0.3 * rng.normal();
    const y = 0.3 * rng.normal();
    return { x, y, trail: [[x, y]], trace: [[0, x]], side: Math.abs(x) > state.sep / 4 ? Math.sign(x) : 0 };
  });
  drawTraj();
}

function trajStep() {
  const comps = perturb(mixture(), state.sigmaTraj);
  const eta = 0.1 * (state.std ** 2 + state.sigmaTraj ** 2);
  const noise = state.trajNoise ? Math.sqrt(2 * eta) : 0;
  const band = state.sep / 4; // hysteresis: a crossing counts once x₁ passes ±d/4
  const g = [0, 0];
  traj.t++;
  for (const p of traj.parts) {
    score(comps, p.x, p.y, g);
    p.x += eta * g[0] + noise * traj.rng.normal();
    p.y += eta * g[1] + noise * traj.rng.normal();
    p.trail.push([p.x, p.y]);
    if (p.trail.length > 120) p.trail.shift();
    if (traj.t % 2 === 0) {
      p.trace.push([traj.t, p.x]);
      while (p.trace.length && p.trace[0][0] < traj.t - TRAJ_WINDOW) p.trace.shift();
    }
    if (p.x > band) {
      if (p.side < 0) traj.crossings++;
      p.side = 1;
    } else if (p.x < -band) {
      if (p.side > 0) traj.crossings++;
      p.side = -1;
    }
    if (p.x > 0) traj.rightSteps++;
  }
}

function drawTraj() {
  const comps = perturb(mixture(), state.sigmaTraj);
  const { ctx, w, h } = fitCanvas($("traj-plane"));
  const view = traj.view.size(w, h);
  drawHeatmap(ctx, view, comps);
  drawAxesOverlay(ctx, view);
  traj.parts.forEach((p, k) => {
    ctx.save();
    ctx.strokeStyle = TRAJ_COLORS[k];
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    p.trail.forEach(([x, y], i) => (i ? ctx.lineTo(view.px(x), view.py(y)) : ctx.moveTo(view.px(x), view.py(y))));
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = TRAJ_COLORS[k];
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(view.px(p.x), view.py(p.y), 5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  });
  const tc = fitCanvas($("traj-trace"));
  const mix = mixture();
  traceChart(tc.ctx, tc.w, tc.h, {
    traces: traj.parts.map((p) => p.trace),
    colors: TRAJ_COLORS,
    t0: Math.max(0, traj.t - TRAJ_WINDOW),
    t1: Math.max(TRAJ_WINDOW, traj.t),
    means: [mix[0].mx, mix[1].mx],
  });
  $("traj-steps").textContent = traj.t;
  $("traj-cross").textContent = traj.crossings;
  $("traj-barrier").textContent = barrierHeight(comps).toFixed(1);
  $("traj-right").textContent = traj.t ? `${((100 * traj.rightSteps) / (traj.t * TRAJ_N)).toFixed(0)}%` : "–";
}

function trajLoop() {
  if (!traj.playing) return;
  for (let i = 0; i < 4; i++) trajStep();
  drawTraj();
  requestAnimationFrame(trajLoop);
}

function trajPlay(on) {
  traj.playing = on;
  traj.started = true;
  $("traj-play").textContent = on ? "❚❚ Pause" : "▶ Play";
  if (on) requestAnimationFrame(trajLoop);
}

$("traj-play").addEventListener("click", () => trajPlay(!traj.playing));
$("traj-reset").addEventListener("click", resetTraj);

// start the trajectories the first time §2 scrolls into view
new IntersectionObserver((entries, obs) => {
  if (entries.some((e) => e.isIntersecting)) {
    if (!traj.started) trajPlay(true);
    obs.disconnect();
  }
}, { threshold: 0.4 }).observe($("traj-plane"));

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
    mix, plans: p, runs, T, stairs, vlines,
    sigma1: perturb(mix, state.sigmaMin),
    truth: rightFraction(perturb(mix, state.sigmaMin)),
  };
  updateSchedulePanel();
}

function updateSchedulePanel() {
  const { annealed, fixed } = sim.plans;
  $("budget").innerHTML = `budget L·K = <b>${state.L * state.K}</b> score evaluations per particle, each`;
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

  const big = run.diverged ? "diverged" : run.fractionRight().toFixed(3);
  $(`big-${key}`).textContent = big;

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
  if (outside) label(ctx, `${outside} particles outside the view`, w - 6, 14, "right");

  const hc = fitCanvas($(`hist-${key}`));
  const curves = [{ f: (x) => marginalX(sim.sigma1, x), color: COLORS.truth }];
  if (cur.sigma !== state.sigmaMin) {
    const comps = run.comps;
    curves.push({ f: (x) => marginalX(comps, x), color: COLORS.level, dash: [5, 4] });
  }
  histogram(hc.ctx, hc.w, hc.h, run.xs, { color, curves, lo: view.xmin, hi: view.xmax, legend: true });
}

function drawFraction() {
  const { ctx, w, h } = fitCanvas($("frac"));
  lineChart(ctx, w, h, {
    T: sim.T,
    series: [
      { data: sim.runs.fixed.history, color: COLORS.fixed },
      { data: sim.runs.annealed.history, color: COLORS.annealed },
    ],
    hlines: [{ y: sim.truth, color: COLORS.truth, label: `goal ${sim.truth.toFixed(3)}` }],
    stairs: state.L > 1 ? [{ data: sim.stairs, color: COLORS.annealed }] : [],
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
  if (sim.runs.annealed.done && sim.runs.fixed.done) buildSim();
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

let applyingPreset = false;

function presetNote(p) {
  const changes = Object.keys(p.patch).length
    ? `Default settings, except ${describePatch(p.patch)}.`
    : "All parameters at their defaults.";
  return `${p.note}<span class="changes">${changes} Selecting a preset resets every other parameter to its default.</span>`;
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
      play();
    });
    box.appendChild(b);
    if (i === 0) b.classList.add("active");
  });
  $("preset-note").innerHTML = presetNote(PRESETS[0]);
}

function markCustom() {
  for (const o of $("presets").children) o.classList.remove("active");
  $("preset-note").innerHTML =
    `Custom settings.<span class="changes">Open "All parameters" to see them; pick a preset to return to a known scenario.</span>`;
}

// =========================================================================
// §5 Repeated seeds
// =========================================================================

let seedResults = null;
let seedToken = 0;

async function runSeeds() {
  const token = ++seedToken;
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
    if (token !== seedToken) return; // settings changed mid-run
    $("seed-progress").textContent = `seed ${s} / ${R}`;
    $("seed-bar").style.width = `${(100 * s) / R}%`;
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
      { label: "fixed level", color: COLORS.fixed, values: r ? r.fixed.filter(Number.isFinite) : [] },
      { label: "annealed", color: COLORS.annealed, values: r ? r.annealed.filter(Number.isFinite) : [] },
    ],
  });
  if (!r || !r.fixed.length) {
    $("seed-table").innerHTML = '<p class="readout">Press Run. Each seed takes a fraction of a second with the default settings.</p>';
    return;
  }
  const row = (key, label) => {
    const vals = r[key].filter(Number.isFinite);
    if (!vals.length) return `<tr><td class="${key}">${label}</td><td colspan="3">diverged in every seed</td></tr>`;
    const { m, sd } = stats(vals);
    const dv = r.diverged[key] ? ` (${r.diverged[key]} diverged)` : "";
    return `<tr><td class="${key}">${label}${dv}</td><td>${m.toFixed(3)}</td><td>${sd.toFixed(3)}</td><td>${Math.abs(m - r.truth).toFixed(3)}</td></tr>`;
  };
  const binom = Math.sqrt((r.truth * (1 - r.truth)) / state.n);
  $("seed-table").innerHTML =
    `<table><thead><tr><th>final right-side fraction</th><th>mean</th><th>std over seeds</th><th>|mean − exact|</th></tr></thead><tbody>` +
    `<tr><td>exact under p<sub>σ₁</sub></td><td>${r.truth.toFixed(3)}</td><td>—</td><td>—</td></tr>` +
    row("fixed", "fixed level") +
    row("annealed", "annealed") +
    `</tbody></table>` +
    `<p class="readout">${r.fixed.length} of ${r.R} seeds, ${state.n} particles each. For scale: ${state.n} perfect independent draws from ` +
    `p<sub>σ₁</sub> would give a std of √(p(1−p)/N) = ${binom.toFixed(3)}. A small std with a large error means a bias, not bad luck.</p>`;
}

$("run-seeds").addEventListener("click", runSeeds);

// =========================================================================
// Reactions to parameter changes
// =========================================================================

const TARGET_KEYS = new Set(["sep", "std", "wRight"]);
const EXPLORER_KEYS = new Set(["sep", "std", "wRight", "sigmaExplore", "showArrows"]);
const SIM_KEYS = new Set(["sep", "std", "wRight", "init", "n", "L", "K", "sigmaMax", "sigmaMin", "ladder", "delta", "seed"]);

onChange((keys) => {
  if (keys.some((k) => EXPLORER_KEYS.has(k))) drawExplorer();
  if (keys.some((k) => TARGET_KEYS.has(k) || k === "trajInit")) resetTraj();
  else if (keys.some((k) => k === "sigmaTraj" || k === "trajNoise")) drawTraj(); // keep running, new level
  if (keys.some((k) => SIM_KEYS.has(k))) {
    if (!applyingPreset) markCustom();
    stop();
    buildSim();
    drawCompare();
    if (seedResults) {
      seedToken++;
      seedResults = null;
      $("run-seeds").disabled = false;
      $("seed-bar").style.width = "0";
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
    drawTraj();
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
resetTraj();
drawExplorer();
drawCompare();
drawSeeds();
