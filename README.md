# Langevin vs. Annealed Langevin — why the score is not enough

Interactive visualization for *Mathematical Principles of Diffusion Models* (Fall 2026).

- **Website:** https://kaito2282.github.io/diffusion_project/
- **Source code:** https://github.com/kaito2282/diffusion_project

Given the **exact** score of a two-mode Gaussian mixture, plain Langevin dynamics finds both modes but, in a finite
run, gets their **weights** wrong; annealed Langevin dynamics (NCSN, Song & Ermon 2019) gets them right. The page
turns the toy experiment Song & Ermon use to motivate annealing (§3.2.2, Fig. 3) into an interactive one, measures
it, and explains *why* annealing works. Everything is computed in the browser from closed-form expressions; no
network is trained.

## 1. Topic and mathematical background

**Target and noise.** $p_{\text{data}} = \pi_L\,\mathcal N(\mu_L, s^2 I) + \pi_R\,\mathcal N(\mu_R, s^2 I)$ with
$\mu_{L,R} = (\mp d/2, 0)$, $\pi_R = \pi$, $\pi_L = 1-\pi$ (default $d = 10$, $s = 1$, $\pi = 0.8$). Noise of scale
$\sigma$ gives $p_\sigma = \sum_k \pi_k\,\mathcal N(\mu_k, (s^2+\sigma^2)I)$, whose score is exact and stands in for a
trained network:

$$\nabla \log p_\sigma(x) = \sum_k r_k(x)\,\frac{\mu_k - x}{s^2+\sigma^2},\qquad r_k(x) = \frac{\pi_k\,\mathcal N(x;\mu_k,(s^2+\sigma^2)I)}{p_\sigma(x)}.$$

Inside a well-separated mode $r_k \approx 1$, so the score there does **not depend on the weight**: it finds modes but
does not count them. Every sampler is graded by its **split**, the fraction of samples with $x_1 > 0$ (0.8 for the
default target).

**Langevin dynamics** $x \leftarrow x + \eta\,\nabla\log p_\sigma(x) + \sqrt{2\eta}\,\epsilon$,
$\epsilon \sim \mathcal N(0, I)$, samples $p_\sigma$ in the limit (lecture 2). But fixing the weights needs particles
to cross between modes, and the crossing time grows like $e^{\text{barrier}}$. The **barrier** is the drop in
$\log p_\sigma$ from the lighter mode's peak to the valley: 0 while $p_\sigma$ has one peak ($\sigma > 3.2$ for the
default target), 8.6 nats at $\sigma = 0.5$.

**One noise level cannot do both.** At small $\sigma$ the target is right but crossing is too slow. At large
$\sigma$ crossing is free but the target is wrong: $p_\sigma$ puts
$P_\sigma(x_1>0) = \pi_L\Phi(-z) + \pi_R\Phi(z)$ on the right, with $z = (d/2)/\sqrt{s^2+\sigma^2}$ and $\Phi$ the
standard normal CDF (0.614 at $\sigma = 10$).

**Why annealing works.** Split and barrier are both functions of $z$. The split still to move is exactly
$(\pi_R-\pi_L)\Phi(-z)$, and once the modes separate the barrier is about $z^2/2 - \log 4$ (for weights 0.2/0.8).
As $\sigma$ falls from 10, the split moves 0.61 → 0.79 while the barrier is under 1 nat ($\sigma \gtrsim 2.1$).
When the barrier is high, only 0.01 is left to move (0.001 at 3 nats). Lowering $\sigma$ slowly lets the particles
follow; a quench (jumping straight to a small $\sigma$) freezes the split of the level it left.

**Annealed Langevin** (lecture 2): for $\ell = L, \dots, 1$, run $K$ Langevin steps on $p_{\sigma_\ell}$ with
$\eta_\ell = \delta\,\sigma_\ell^2/\sigma_1^2$, handing the particles down the ladder. On a Gaussian of variance $v$ the
step is stable only for $\eta < 2v$, so the top levels need $\eta_\ell < 2(s^2+\sigma_\ell^2)$.

## 2. How to use

Open the website in a desktop browser (1280 px wide or more). Sections start animating when they scroll into view.

| Section | What to do |
|---|---|
| §1 Score | Move $\sigma$ and the target ($d$, $s$, $\pi$; shared by the whole page). Hover over the plot for the exact score, $r_R$, $r_L$ and $\log p_\sigma$. The lower plot marks the barrier with a bracket. |
| §2 One noise level | Pick $\sigma$ (0.5, 2, 10). 400 particles run 2000 steps, then pause; **▶ Keep going** continues. Watch the right-side share, the crossings in the trace, and the histogram against $p_{\text{data}}$ and $p_\sigma$. |
| §3 Why annealing works | Press **Anneal slowly** or **Quench to 0.5**, or drag $\sigma$ yourself. The chart shows where the particles should be (black), where they are (blue), and the barrier. |
| §4 Final test | Pick a scenario, then **Play** or **Run to end**: fixed level vs. annealed with the same start, noise and budget. **All parameters** opens every setting. |
| §5 Seeds | **Run** repeats §4 over seeds and reports mean ± std next to the exact value. |

To run it locally: `python3 -m http.server 8000` in this folder, then open http://localhost:8000. ES modules need a
server, so opening `index.html` as a file does not work.

## 3. Key implementation details

Plain HTML, CSS and JavaScript (ES modules) on Canvas 2D, with KaTeX from a CDN for the equations. There is no build
step.

```
src/math/gmm.js            p_σ, exact score (log-sum-exp), r_k, exact split, barrier (valleyOf)
src/math/rng.js            seeded PRNG and Gaussian draws
src/samplers/langevin.js   langevinStep (the update rule), noise ladder, fixed/annealed plans, LangevinRun
src/sections/*.js          one file per page section (explorer, single, anneal, compare, seeds)
src/viz/*.js               canvas drawing and charts
tests/math.test.js         17 correctness tests (npm test)
scripts/*.mjs              reproduce the tables below (node scripts/sandbox.mjs, node scripts/presets.mjs)
```

- **One update rule.** `langevinStep` is the only implementation of the update; every section and script calls it.
- **Exact score**, computed with log-sum-exp so it stays finite far from both modes.
- **Fair comparison.** Both samplers start from the same points, draw the same noise (same seed, same order), end
  at $\sigma_1$ with $\eta = \delta$, and use $L \cdot K$ score evaluations. They are graded against the exact split
  of $p_{\sigma_1}$.
- **Step sizes.** §2 and §3 use $\eta = 0.1\,(s^2+\sigma^2)$; §4 uses $\eta_\ell = \delta\sigma_\ell^2/\sigma_1^2$ and
  warns near the stability limit.
- **Computed, not fitted.** The §3 chart evaluates the exact split and barrier on a grid of $\sigma$.
- **Tests** check the score against finite differences, normalization, the split formula (to $10^{-12}$) against
  Monte Carlo, the barrier formula, the stationary variance $v/(1-\eta/(2v))$ of the discretized update, equal
  budgets, and the headline result.

## 4. Main observations and interpretation

All runs use the exact score of the default target; "±" is the standard deviation over seeds 1–10.

**One noise level** (`node scripts/sandbox.mjs`). 400 particles start in the light left mode and run 2000 steps at
one $\sigma$.

| σ | exact split of $p_\sigma$ | split reached | crossings per particle |
|---|---|---|---|
| 0.5 | 0.800 | 0.018 ± 0.007 | 0.018 |
| 1 | 0.800 | 0.415 ± 0.028 | 0.49 |
| 1.5 | 0.798 | 0.792 ± 0.022 | 2.5 |
| 2 | 0.792 | 0.791 ± 0.024 | 7.0 |
| 10 | 0.614 | 0.614 ± 0.030 | 139 |

At small $\sigma$ the target is right, but the particles cannot reach it in time (0.407 after 60,000 steps at
$\sigma = 0.5$). At large $\sigma$ they reach their target, but it is the wrong one. At $\sigma = 1.5$–2 the split is
right, but each mode is 1.8–2.2 times too wide.

**Speed of descent** (§3 sandbox, same script). 500 particles from the left mode; $\sigma$ goes from 10 to 0.5.

| descent | quench | 100 steps | 250 steps | 500 steps | 1000 steps | 2000 steps |
|---|---|---|---|---|---|---|
| final split | 0.620 ± 0.017 | 0.748 ± 0.023 | 0.780 ± 0.022 | 0.783 ± 0.023 | 0.798 ± 0.015 | 0.792 ± 0.016 |

A quench keeps the split of $\sigma = 10$ (0.614 exact). A slow descent tracks the moving split and ends near 0.80.
From 250 steps on, the results lie within about two standard errors of one another.

**Final test** (`node scripts/presets.mjs`). Default settings: $N = 1000$, uniform start, $\sigma$ 10 → 0.5 in
$L = 10$ geometric levels, $K = 100$, $\delta = 0.05$; exact split 0.800.

| scenario | fixed level | annealed | interpretation |
|---|---|---|---|
| Default | 0.507 ± 0.014 | 0.789 ± 0.012 | the score finds modes, not weights |
| All start on the left | 0.004 ± 0.002 | 0.789 ± 0.012 | the fixed level keeps its initial split |
| 10× budget ($K = 1000$) | 0.521 ± 0.011 | 0.796 ± 0.014 | the cost is exponential in the barrier |
| σ_L too small (1.5, left start) | 0.004 ± 0.002 | 0.442 ± 0.017 | the top level must remove the barrier |
| Too few levels ($L = 2$, $K = 500$) | 0.507 ± 0.014 | 0.614 ± 0.014 | a jump between levels is a quench |
| Rushed ($K = 5$) | 0.505 ± 0.014 | 0.728 ± 0.018 | each level needs enough steps |
| δ too large ($\delta = 1$) | 0.604 ± 0.019 | diverges | $\eta_L = 400 > 2(s^2+\sigma_L^2) = 202$ |
| Close modes ($d = 4$; exact 0.778) | 0.773 ± 0.011 | 0.771 ± 0.015 | barrier 0.3 nats: one level is enough |

The fixed level's spread over seeds is as small as the annealed one's: its error is a bias, not noise. With
$K = 100$ the annealed sampler ends 0.011 short (a small tracking lag); with $K = 1000$ it is within noise. The page
shows seed 1, so its numbers differ slightly (Default: 0.522 and 0.783).

## 5. References

- Y. Song, S. Ermon. *Generative Modeling by Estimating Gradients of the Data Distribution.* NeurIPS 2019.
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. *Score-Based Generative Modeling through
  Stochastic Differential Equations.* ICLR 2021.
- C.-H. Lai, Y. Song, D. Kim, Y. Mitsufuji, S. Ermon. *The Principles of Diffusion Models.* 2025.
- Course lecture 2, *Score-Based Perspective: From EBMs to NCSN*.
- G. O. Roberts, R. L. Tweedie. *Exponential convergence of Langevin distributions and their discrete
  approximations.* Bernoulli, 1996.
