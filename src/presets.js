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
    note: "Weights 0.2 / 0.8, symmetric uniform start. Fixed-level Langevin keeps roughly the split it started with (≈ 0.5); the annealed sampler ends near the exact 0.8.",
  },
  {
    label: "All start on the left",
    patch: { init: "left" },
    note: "Every particle starts in the light (0.2) mode. Fixed-level Langevin never leaves it (fraction ≈ 0). Annealed: at the large-σ levels the barrier is gone and the particles redistribute.",
  },
  {
    label: "10× budget",
    patch: { K: 1000 },
    note: "Ten times more steps for both samplers. The fixed-level fraction barely moves: the expected crossing time grows like e^barrier (≈ e^10 here), not like the number of steps.",
  },
  {
    label: "σ_L too small",
    patch: { init: "left", sigmaMax: 1.5 },
    note: "The ladder starts at σ_L = 1.5, where a barrier remains (check it in §1). Annealing helps only partly: it inherits some of the fixed-level failure.",
  },
  {
    label: "Too few levels",
    patch: { L: 2, K: 500 },
    note: "Only σ_L = 10 and σ_1 = 0.5. The top level equilibrates to the split of p_σL (≈ 0.61, the blue band in the chart), and the jump straight to σ_1 freezes that split instead of reaching the 0.8 of p_σ1.",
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

const NAMES = {
  sep: "d", std: "s", wRight: "π", init: "initial distribution", n: "N", L: "L", K: "K",
  sigmaMax: "σ_L", sigmaMin: "σ_1", ladder: "spacing", delta: "δ", seed: "seed",
};

/** "K = 1000, L = 2" — what a preset changes relative to BASE. */
export function describePatch(patch) {
  const parts = Object.entries(patch).map(([k, v]) => `${NAMES[k] || k} = ${v}`);
  return parts.length ? parts.join(", ") : "none";
}
