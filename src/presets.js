// Scenarios for §4, shared by the page (src/main.js) and by the script that
// produces the README table (scripts/presets.mjs). Each preset is the default
// configuration BASE with one or two parameters changed, so every scenario
// isolates the effect of what it changes.

export const BASE = {
  sep: 10, std: 1, wRight: 0.8, init: "uniform", n: 1000, L: 10, K: 100,
  sigmaMax: 10, sigmaMin: 0.5, ladder: "geometric", delta: 0.05, seed: 1,
};

export const PRESETS = [
  {
    label: "Default",
    patch: {},
    note: "Weights 0.2 / 0.8, uniform start. The fixed level keeps the split it started with (≈ 0.5); the annealed sampler ends near the exact 0.8.",
  },
  {
    label: "All start on the left",
    patch: { init: "left" },
    note: "Every particle starts in the light (0.2) mode. The fixed level almost never leaves it (under 1% on the right after 1000 steps). Annealed: at the top levels the door is open and the particles redistribute.",
  },
  {
    label: "10× budget",
    patch: { K: 1000 },
    note: "Ten times more steps for both. The fixed level barely moves: the time to cross grows like e^barrier (e^8.6 here), not like the number of steps.",
  },
  {
    label: "σ_L too small",
    patch: { init: "left", sigmaMax: 1.5 },
    note: "The ladder starts at σ_L = 1.5, already in the gray zone of the §3 chart, where the barrier is already 2.5 nats. Every particle starts on the left and must cross a half-shut door, so annealing fixes the split only partly.",
  },
  {
    label: "Too few levels",
    patch: { L: 2, K: 500 },
    note: "Only σ_L = 10 and σ_1 = 0.5 — a quench. The top level settles to the split of p_σL (≈ 0.61, the blue band), and the jump to σ_1 freezes it, like the Quench button in §3.",
  },
  {
    label: "Rushed",
    patch: { K: 5 },
    note: "Only 5 steps per level, 50 in total: like dragging the §3 slider faster than the particles can follow. Annealed lags behind the blue band and ends near 0.73 — still far better than the fixed level with the same 50 steps.",
  },
  {
    label: "δ too large",
    patch: { delta: 1 },
    note: "η_L = δ σ_L²/σ_1² = 400 exceeds 2(s² + σ_L²) = 202: the annealed chain diverges at the top level. The fixed chain is stable but biased (wider modes, so it crosses more).",
  },
  {
    label: "Close modes",
    patch: { sep: 4 },
    note: "With d = 4 the barrier at σ_1 = 0.5 is only 0.3 nats: the door never closes, plain Langevin crosses often, and both samplers agree with the exact value.",
  },
];

const NAMES = {
  sep: "d", std: "s", wRight: "π", init: "initial distribution", n: "N", L: "L", K: "K",
  sigmaMax: "σ_L", sigmaMin: "σ_1", ladder: "spacing", delta: "δ", seed: "seed",
};

/** "K = 1000, L = 2" — what a preset changes relative to BASE. */
export function describePatch(patch) {
  const parts = Object.entries(patch).map(([k, v]) => `${NAMES[k] || k} = ${v}`);
  return parts.length ? parts.join(", ") : "none";
}
