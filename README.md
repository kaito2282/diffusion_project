# Sampling in Score-Based Models: Langevin vs. Annealed Langevin

Interactive visualization for *Mathematical Principles of Diffusion Models* (Fall 2026).

- **Website:** https://kaito2282.github.io/diffusion_project/
- **Source code:** https://github.com/kaito2282/diffusion_project

Given the **exact** score of a two-mode Gaussian mixture, plain Langevin dynamics finds both modes but, in a finite
run, gets their **weights** wrong; annealed Langevin dynamics (NCSN; Song & Ermon, 2019) gets them right. The
website turns the toy experiment Song & Ermon use to motivate annealing (§3.2.2, Fig. 3) into an interactive one,
measures the error, and explains why annealing removes it. All quantities are computed in the browser from
closed-form expressions; no network is trained.

## 1. Topic and mathematical background

**Target and noise.** $p_{\text{data}} = \pi_L\thinspace\mathcal N(\mu_L, s^2 I) + \pi_R\thinspace\mathcal N(\mu_R, s^2 I)$ with
$\mu_{L,R} = (\mp d/2, 0)$, $\pi_R = \pi$, $\pi_L = 1-\pi$ (default $d = 10$, $s = 1$, $\pi = 0.8$). Adding Gaussian
noise of scale $\sigma$ gives $p_\sigma = \sum_k \pi_k\thinspace\mathcal N(\mu_k, (s^2+\sigma^2)I)$, whose score is known in
closed form and stands in for a trained score network:

$$\nabla \log p_\sigma(x) = \sum_k r_k(x)\thinspace\frac{\mu_k - x}{s^2+\sigma^2},\qquad r_k(x) = \frac{\pi_k\thinspace\mathcal N(x;\mu_k,(s^2+\sigma^2)I)}{p_\sigma(x)}.$$

Inside a well-separated mode $r_k \approx 1$, so the score there reduces to $(\mu_k - x)/(s^2+\sigma^2)$ and does
**not depend on the weights**: it locates the modes but carries no information about their mass. Samplers are
compared by their **split**, the fraction of samples with $x_1 > 0$ (0.8 for the default target).

**Langevin dynamics** $x \leftarrow x + \eta\thinspace\nabla\log p_\sigma(x) + \sqrt{2\eta}\thinspace\epsilon$,
$\epsilon \sim \mathcal N(0, I)$, samples $p_\sigma$ as $\eta \to 0$ and the number of steps grows (lecture 2).
Correcting the weights, however, requires particles to cross between the modes, and the expected crossing time
grows like $e^{\text{barrier}}$ (Kramers' law). The **barrier** is the drop in $\log p_\sigma$ from the lighter
mode's peak to the valley: 0 while $p_\sigma$ has a single peak ($\sigma > 3.2$ for the default target), 8.6 nats
at $\sigma = 0.5$.

**A single noise level faces a trade-off.** At small $\sigma$ the target is right but crossing is too slow. At
large $\sigma$ crossing is easy but the target is wrong: $p_\sigma$ puts mass
$P_\sigma(x_1>0) = \pi_L\Phi(-z) + \pi_R\Phi(z)$ on the right, with $z = (d/2)/\sqrt{s^2+\sigma^2}$ and $\Phi$ the
standard normal CDF (0.614 at $\sigma = 10$, instead of 0.8).

**Why annealing works.** The split and the barrier depend on $\sigma$ only through $z$. The split of $p_\sigma$
falls short of $\pi_R$ by exactly $(\pi_R-\pi_L)\Phi(-z)$, and once the modes separate, the barrier is about
$z^2/2 - \log 4$ (for weights 0.2/0.8). As $\sigma$ falls from 10, the split moves from 0.61 to 0.79 while the
barrier is still below 1 nat ($\sigma \gtrsim 2.1$); beyond 1 nat, less than 0.01 is left to move (about 0.001 at
3 nats). Lowering $\sigma$ slowly lets the particles follow the split while crossing is still easy; a quench
(jumping straight to a small $\sigma$) freezes the split of the level it starts from.

**Annealed Langevin dynamics** (lecture 2). For noise levels $\sigma_L > \dots > \sigma_1$, run $K$ Langevin steps
on each $p_{\sigma_\ell}$ in turn with $\eta_\ell = \delta\thinspace\sigma_\ell^2/\sigma_1^2$, starting each level from the
particles of the previous one. On a Gaussian of variance $v$ the update is stable only for $\eta < 2v$; here this
requires $\eta_\ell < 2(s^2+\sigma_\ell^2)$, which is tightest at the top level.

## 2. How to use

Open the website in a desktop browser at least 1280 px wide.

| Section | What to do |
|---|---|
| §1 Score | Set $\sigma$ and the target ($d$, $s$, $\pi$; shared by all sections). Hover over the plot to read the exact score, $r_R$, $r_L$ and $\log p_\sigma$; the lower plot marks the barrier with a bracket. |
| §2 One noise level | Pick $\sigma$ (0.5, 2 or 10). 400 particles run 2000 steps and pause; **▶ Keep going** continues the run. Compare the split, the crossings in the trace, and the histogram against $p_{\text{data}}$ and $p_\sigma$. |
| §3 Why annealing works | Press **Anneal slowly** or **Quench to 0.5**, or drag $\sigma$. The chart shows the exact split of $p_\sigma$ (black), the particles' split (blue) and, below it, the barrier. |
| §4 Final test | Pick a scenario, then **Play** or **Run to end**: a fixed level against the annealed sampler, with the same start, noise and budget. **All parameters** shows every setting. |
| §5 Seeds | **Run** repeats §4 over 20 seeds and reports mean ± std next to the exact value. |

To run it locally, start `python3 -m http.server 8000` in the repository folder and open http://localhost:8000.
ES modules need a server, so opening `index.html` as a file does not work.

## 3. Key implementation details

Plain HTML, CSS and JavaScript (ES modules) with Canvas 2D; KaTeX, loaded from a CDN, typesets the equations.
There is no build step and no package to install.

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
- **Exact score.** Computed with log-sum-exp, so it stays finite far from both modes.
- **Fair comparison.** Both samplers start from the same points, draw the same noise (same seed, same order), end
  at $\sigma_1$ with $\eta = \delta$, and use $L \cdot K$ score evaluations. Both are graded against the exact split
  of $p_{\sigma_1}$.
- **Step sizes.** §2 and §3 use $\eta = 0.1\thinspace(s^2+\sigma^2)$; §4 uses $\eta_\ell = \delta\sigma_\ell^2/\sigma_1^2$ and
  warns near the stability limit.
- **Reference curves.** The §3 chart evaluates the exact split and barrier of $p_\sigma$ on a grid of $\sigma$.
- **Tests** check the score against finite differences, the normalization of $p_\sigma$, the split against Monte
  Carlo and against $(\pi_R-\pi_L)\Phi(-z)$ (to $10^{-12}$), the barrier formula, the stationary variance
  $v/(1-\eta/(2v))$ of the discretized update, equal budgets, and the main result on the default target.

## 4. Main observations and interpretation

All runs use the exact score and, unless stated otherwise, the default target. Values are mean ± standard
deviation over seeds 1–10.

**One noise level** (`node scripts/sandbox.mjs`). 400 particles start in the lighter (left) mode and run 2000
steps at a fixed $\sigma$ with $\eta = 0.1\thinspace(s^2+\sigma^2)$.

| σ | exact split of $p_\sigma$ | split reached | crossings per particle |
|---|---|---|---|
| 0.5 | 0.800 | 0.018 ± 0.007 | 0.018 |
| 1 | 0.800 | 0.415 ± 0.028 | 0.49 |
| 1.5 | 0.798 | 0.792 ± 0.022 | 2.5 |
| 2 | 0.792 | 0.791 ± 0.024 | 7.0 |
| 10 | 0.614 | 0.614 ± 0.030 | 139 |

At small $\sigma$ the target is right, but the particles cannot reach it in time (0.407 after 60,000 steps at
$\sigma = 0.5$). At large $\sigma$ they reach their target, but the target is wrong. At $\sigma = 1.5$–2 the split
is right, but each mode is 1.8–2.2 times too wide.

**Annealing speed** (same script). 500 particles start in the left mode and run 300 steps at $\sigma = 10$;
$\sigma$ then falls geometrically to 0.5 over the given number of steps (a quench jumps at once), followed by 500
steps at $\sigma = 0.5$.

| schedule | quench | 100 steps | 250 steps | 500 steps | 1000 steps | 2000 steps |
|---|---|---|---|---|---|---|
| final split | 0.620 ± 0.017 | 0.748 ± 0.023 | 0.780 ± 0.022 | 0.783 ± 0.023 | 0.798 ± 0.015 | 0.792 ± 0.016 |

A quench keeps the split of $\sigma = 10$ (0.614 exact). A slow schedule follows the moving split and ends near
0.80; from 250 steps on, the results agree within about two standard errors.

**Final test** (`node scripts/presets.mjs`). Default settings: $N = 1000$ particles with a uniform start, $\sigma$
from 10 to 0.5 in $L = 10$ geometric levels, $K = 100$ steps per level, $\delta = 0.05$; exact split 0.800. The
fixed level runs the same $L \cdot K$ steps at $\sigma_1$.

| scenario | fixed level | annealed | interpretation |
|---|---|---|---|
| Default | 0.507 ± 0.014 | 0.789 ± 0.012 | the fixed level keeps its starting split |
| All start on the left | 0.004 ± 0.002 | 0.789 ± 0.012 | annealing does not depend on the start |
| 10× budget ($K = 1000$) | 0.521 ± 0.011 | 0.796 ± 0.014 | the cost is exponential in the barrier |
| $\sigma_L$ too small ($\sigma_L = 1.5$, left start) | 0.004 ± 0.002 | 0.442 ± 0.017 | the top level must remove the barrier |
| Too few levels ($L = 2$, $K = 500$) | 0.507 ± 0.014 | 0.614 ± 0.014 | a jump between levels acts as a quench |
| Rushed ($K = 5$) | 0.505 ± 0.014 | 0.728 ± 0.018 | each level needs enough steps |
| δ too large ($\delta = 1$) | 0.604 ± 0.019 | diverges | unstable: $\eta_L = 400 > 2(s^2+\sigma_L^2) = 202$ |
| Close modes ($d = 4$; exact 0.778) | 0.773 ± 0.011 | 0.771 ± 0.015 | barrier 0.3 nats: one level suffices |

The fixed level's spread over seeds is as small as the annealed one's, so its error is a bias, not noise. With
$K = 100$ the annealed sampler ends 0.011 below the exact value (a small tracking lag); with $K = 1000$ the gap is
within noise. The website shows seed 1, so its numbers differ slightly (Default: 0.522 and 0.783).

## 5. References

- Y. Song, S. Ermon. *Generative Modeling by Estimating Gradients of the Data Distribution.* NeurIPS 2019.
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. *Score-Based Generative Modeling through
  Stochastic Differential Equations.* ICLR 2021.
- C.-H. Lai, Y. Song, D. Kim, Y. Mitsufuji, S. Ermon. *The Principles of Diffusion Models.* 2025.
- Lecture 2, *Score-Based Perspective: From EBMs to NCSN.* Mathematical Principles of Diffusion Models, Fall 2026.
- G. O. Roberts, R. L. Tweedie. *Exponential convergence of Langevin distributions and their discrete
  approximations.* Bernoulli 2(4), 341–363, 1996.
- H. A. Kramers. *Brownian motion in a field of force and the diffusion model of chemical reactions.* Physica 7(4),
  284–304, 1940.
