# Langevin vs. Annealed Langevin — why the score is not enough

Interactive visualization for *Mathematical Principles of Diffusion Models* (Fall 2026).

**Live site:** https://kaito2282.github.io/diffusion_project/

The guiding question: if we know the score $\nabla_x \log p(x)$ *exactly*, why can't Langevin dynamics
sample a multimodal distribution in a finite number of steps — and how does annealing over noise
levels (NCSN, Song & Ermon 2019) fix it?

Everything runs in the browser from closed-form expressions; no network is trained.

---

## 1. Topic and mathematical background

**Target.** A 2-D mixture of two isotropic Gaussians on the horizontal axis,
$p_{\text{data}} = (1-\pi)\,\mathcal N(\mu_L, s^2 I) + \pi\,\mathcal N(\mu_R, s^2 I)$,
$\mu_{L,R} = (\mp d/2, 0)$. Default: $d=10$, $s=1$, $\pi=0.8$.

**Perturbed densities.** Adding $\sigma\epsilon$ convolves each component with $\mathcal N(0,\sigma^2 I)$:
$p_\sigma = \sum_k \pi_k\,\mathcal N(\mu_k, (s^2+\sigma^2) I)$.
Its score is exact:

$$\nabla \log p_\sigma(x) = \sum_k r_k(x)\,\frac{\mu_k - x}{s^2+\sigma^2},\qquad r_k(x) = \frac{\pi_k\,\mathcal N(x;\mu_k,(s^2+\sigma^2)I)}{p_\sigma(x)}.$$

Inside a mode $r_k \approx 1$, so the score there does **not depend on the weight** $\pi_k$.

**Langevin dynamics** (lecture 2, slide 6): $x_{n+1} = x_n + \eta\, s(x_n) + \sqrt{2\eta}\,\epsilon_n$.
The weights can only be learned by crossing between modes; the expected crossing time grows roughly like
$e^{\text{barrier}}$, where the barrier is the drop in $\log p_\sigma$ between a mode and the valley.

**Annealed Langevin dynamics** (lecture 2, slides 42–44): for $\ell = L,\dots,1$ run $K$ Langevin steps on
$p_{\sigma_\ell}$ with $\eta_\ell = \delta\,\sigma_\ell^2/\sigma_1^2$, handing the particles to the next level.

**Fair comparison.** The fixed-level sampler runs $L\cdot K$ steps at $\sigma_1$ with $\eta=\delta$. Both samplers
start from identical points, use the same noise sequence, end at the same level with the same step size, and
use $L\cdot K$ score evaluations per particle. The reference is $p_{\sigma_1}$ (what both target), whose
right-side fraction is exact: $P(x_1>0) = \sum_k \pi_k\,\Phi\big(\mu_{k,1}/\sqrt{s^2+\sigma_1^2}\big)$.

## 2. How to use

Designed for a desktop browser (≥ 1280 px wide); at 1440×900 the whole §4 stage fits on one screen.

| Section | What to do |
|---|---|
| §1 Score | Move $\sigma$, $d$, $s$, $\pi$. Hover: tooltip with the exact score, the posteriors $r_R, r_L$ and $\log p_\sigma$, plus the score drawn as an arrow. The dashed line is $r_R=\tfrac12$ — the only thing $\pi$ moves. **Click** to drop 200 particles and run Langevin at that $\sigma$. Below: $\log p_\sigma(x_1,0)$ and the barrier height. |
| §2 Langevin | 8 particles at one noise level, with trails and a trace of $x_1$ over time; counters for steps, crossings, barrier and time spent on the right. Change $\sigma$ while it runs (0.5: stuck; 2: crossing); switch the noise term off to see plain gradient ascent. |
| §3 Annealing | The noise ladder used in §4: marginal of $p_{\sigma_\ell}$, $\sigma_\ell$, $\eta_\ell$ per level; the active level is highlighted during a run. |
| §4 Compare | Pick a **scenario** on the left (each comes with its explanation and the parameters it changes), then Play / Step / Run to end. Big numbers: current right-side fraction vs. the goal. Bars: progress through the noise levels. The annealed view zooms out while $\sigma$ is large. Chart: right-side fraction over steps; the blue band is the exact value at the annealed sampler's current level. "All parameters" opens every setting; a warning appears when the step size is large or unstable. |
| §5 Seeds | Repeats §4 for seeds $1..R$ and reports mean ± std of the final right-side fraction next to the exact value. |

Run locally: `python3 -m http.server 8000` in this folder, then open http://localhost:8000.
(Opening `index.html` as a file does not work: ES modules need an HTTP server.)

## 3. Implementation

Plain HTML/CSS/JavaScript (ES modules) and Canvas 2D; KaTeX from a CDN for equations. No build step.

```
index.html            text, equations, layout
style.css
src/presets.js        §4 scenarios (shared with scripts/presets.mjs)
src/math/rng.js       seeded PRNG (mulberry32) + Box–Muller normals
src/math/gmm.js       p_σ, score (log-sum-exp), Φ, exact right fraction, x-marginal, barrier height
src/samplers/langevin.js  noise ladder, annealed/fixed plans, LangevinRun (step-wise), stability check
src/viz/canvas.js     zoomable view, heatmap, score arrows, r_R = ½ boundary, particles
src/viz/plots.js      histogram, line chart, seed strip plot, ladder, level bar, x₁ traces, log-density slice
src/ui/state.js       one parameter store bound to all inputs
src/main.js           page wiring and animation
tests/math.test.js    correctness checks (node --test)
scripts/presets.mjs   reproduces the table below
```

Key details:
- **Score** is computed with responsibilities normalized by log-sum-exp, so it stays finite far from both modes.
- **Same noise for both samplers:** each run owns an RNG with the same seed and draws two normals per particle
  per step in the same order, so the two samplers see identical $\epsilon_n$ (common random numbers).
- **Stability check:** the curvature of $-\log p_\sigma$ is at most $1/(s^2+\sigma^2)$, and Langevin on a
  Gaussian of variance $v$ is stable iff $\eta < 2v$; the page warns when $\eta_\ell/2(s^2+\sigma_\ell^2)$ is large.
- **Tests** (`npm test`, Node ≥ 18): score vs. finite differences of $\log p_\sigma$; $p_\sigma$ and its marginal
  integrate to 1; exact right fraction vs. Monte Carlo; Langevin on a Gaussian reproduces the known biased
  stationary variance $v/(1-\eta/2v)$; equal budgets and matching final level of both plans; the headline result.

## 4. Observations and interpretation

Produced by `node scripts/presets.mjs`: for each preset, seeds 1–10, $N=1000$ particles, the final fraction
of particles with $x_1>0$, reported as mean ± sample std over the 10 seeds. "Exact" is the right-side fraction
of $p_{\sigma_1}$. Unless noted: $d=10$, $s=1$, $\pi=0.8$, uniform start on $[-8,8]^2$, $\sigma_L=10$,
$\sigma_1=0.5$, geometric ladder, $L=10$, $K=100$, $\delta=0.05$. For scale, 1000 independent exact draws
would have std $\sqrt{0.8\cdot0.2/1000}\approx 0.013$.

| scenario | barrier at σ₁ (nats) | exact | fixed level | annealed |
|---|---|---|---|---|
| Default | 10.0 | 0.800 | 0.507 ± 0.014 | 0.789 ± 0.012 |
| All start on the left (initial distribution = left) | 10.0 | 0.800 | 0.004 ± 0.002 | 0.789 ± 0.012 |
| 10× budget (K = 1000) | 10.0 | 0.800 | 0.521 ± 0.011 | 0.796 ± 0.014 |
| σ_L too small (initial distribution = left, σ_L = 1.5) | 10.0 | 0.800 | 0.004 ± 0.002 | 0.442 ± 0.017 |
| Too few levels (L = 2, K = 500) | 10.0 | 0.800 | 0.507 ± 0.014 | 0.614 ± 0.014 |
| δ too large (δ = 1) | 10.0 | 0.800 | 0.604 ± 0.019 | diverges |
| Close modes (d = 4) | 1.7 | 0.778 | 0.773 ± 0.011 | 0.771 ± 0.015 |

1. **The score finds the modes but not their weights.** Fixed-level Langevin keeps the split of its
   initialization: ≈ 0.5 from a symmetric start, ≈ 0 when every particle starts on the left. Its spread over
   seeds is as small as the annealed one's, so this is a bias, not noise.
2. **More steps barely help.** Ten times the budget moves the fixed-level fraction from 0.507 to 0.521: with a
   10-nat barrier, crossings are rare events whose waiting time grows like $e^{10}$, not like the step count.
3. **Annealing works**, and within about one binomial standard error of the exact value.
4. **The top of the ladder must remove the barrier.** With $\sigma_L=1.5$ a barrier remains, and annealing
   inherits part of the failure (0.442 from a left start).
5. **Consecutive levels must overlap.** With only $\sigma_L=10$ and $\sigma_1=0.5$, the result 0.614 equals the
   exact right fraction of $p_{\sigma_L}$ (0.614), not of $p_{\sigma_1}$: the split was set at the top level and
   frozen by the jump. Intermediate levels are what move the split from 0.61 to 0.80.
6. **Step size matters at both ends.** $\eta_L = \delta\sigma_L^2/\sigma_1^2 = 400 > 2(s^2+\sigma_L^2) = 202$ makes
   the annealed chain diverge at the top level. The fixed chain with $\eta = 1$ is stable but biased: its modes
   are wider than $p_{\sigma_1}$'s, so it crosses more (0.604).
7. **When modes overlap, plain Langevin is enough** (barrier 1.7 nats): both agree with the exact value.

Seed 1 of each scenario is what the page shows when you pick it, so the live numbers differ slightly from the
means above (e.g. Default: fixed 0.522, annealed 0.783).

## 5. References

- Y. Song, S. Ermon. *Generative Modeling by Estimating Gradients of the Data Distribution.* NeurIPS 2019.
- C.-H. Lai, Y. Song, D. Kim, Y. Mitsufuji, S. Ermon. *The Principles of Diffusion Models.* 2025.
- Course lecture 2, *Score-Based Perspective: From EBMs to NCSN*.
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021.
- G. O. Roberts, R. L. Tweedie. *Exponential convergence of Langevin distributions and their discrete approximations.* Bernoulli, 1996.
