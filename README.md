# Langevin vs. Annealed Langevin — why the score is not enough

Interactive visualization for *Mathematical Principles of Diffusion Models* (Fall 2026).

**Live site:** https://kaito2282.github.io/diffusion_project/

The guiding question: if we know the score $\nabla_x \log p(x)$ *exactly*, why can't Langevin dynamics
sample a multimodal distribution in a finite number of steps — and why does annealing over noise levels
(NCSN, Song & Ermon 2019) fix it?

The starting point is the toy experiment Song & Ermon use to motivate annealing (§3.2.2 and Fig. 3 of their
paper): samples from $\tfrac15\mathcal N((-5,-5),I)+\tfrac45\mathcal N((5,5),I)$ drawn with the exact score, where
plain Langevin gets the relative weights of the two modes wrong and annealed Langevin recovers them. Their figure
shows *that* it happens; this page makes it interactive, measures it, and takes the *why* apart.

The page tells this as one story, one step per section:

1. **Score** — inside each mode the score points to that mode's center; the mode weights barely enter it.
2. **One noise level** — at small $\sigma$ particles cross between modes too rarely to fix the weights within any
   practical budget; at large $\sigma$ they cross freely but sample a blurred $p_\sigma$ with the wrong weights; in
   between the weights come out right but each mode is about twice too wide. No single level gets both the split
   and the shape.
3. **Why annealing works** — as $\sigma$ decreases, two things change, one after the other. First the split of
   $p_\sigma$ moves (0.61 → 0.79 between $\sigma = 10$ and $\approx 2.1$) while the barrier is still low, so particles
   can follow it; then the barrier rises to 8.6 nats, but only 0.01 of the split is left to move, so almost nothing
   needs to cross. Lowering $\sigma$ slowly lets the particles track the split; jumping (a quench) freezes it near
   0.61 (0.62 measured). You can try both with a slider ("you are the noise scheduler").
4. **Final test** — fixed-level vs. annealed Langevin with the same start, noise and budget, plus scenarios
   in which annealing is done badly.
5. **Seeds** — the same comparison repeated over seeds.

Everything runs in the browser from closed-form expressions; no network is trained.

---

## 1. Topic and mathematical background

**Target.** A 2-D mixture of two isotropic Gaussians on the horizontal axis,
$p_{\text{data}} = \pi_L\,\mathcal N(\mu_L, s^2 I) + \pi_R\,\mathcal N(\mu_R, s^2 I)$ with
$\pi_L = 1-\pi$, $\pi_R = \pi$ and $\mu_{L,R} = (\mp d/2, 0)$. Default: $d=10$, $s=1$, $\pi=0.8$ — the weights of the NCSN toy example, with the
modes placed on one axis (10 apart instead of $10\sqrt2$) so that everything that matters happens along $x_1$.
A correct sampler puts 80% of its samples on the right; that fraction is the grade used throughout.

**Perturbed densities.** Adding $\sigma\epsilon$ convolves each component with $\mathcal N(0,\sigma^2 I)$:
$p_\sigma = \sum_k \pi_k\,\mathcal N(\mu_k, (s^2+\sigma^2) I)$.
Its score is exact and stands in for a trained network $s_\phi(x,\sigma)$:

$$\nabla \log p_\sigma(x) = \sum_k r_k(x)\,\frac{\mu_k - x}{s^2+\sigma^2},\qquad r_k(x) = \frac{\pi_k\,\mathcal N(x;\mu_k,(s^2+\sigma^2)I)}{p_\sigma(x)}.$$

Once the modes are well apart ($\sigma \lesssim 2$ for the default target), $r_k \approx 1$ inside mode $k$, so the
score there does **not depend on the weight** $\pi_k$. The weights only shift the line $r_R = \tfrac12$, which sits
at $x_1^\star = -(s^2+\sigma^2)\log(\pi_R/\pi_L)/d$, and with it the valley where the score changes direction. At
large $\sigma$ the blurred modes overlap and the weights shape the whole field.

**Langevin dynamics** (lecture 2, slide 6): $x \leftarrow x + \eta\,\nabla\log p_\sigma(x) + \sqrt{2\eta}\,\epsilon$
with a fresh $\epsilon\sim\mathcal N(0,I)$ at every step, the Euler–Maruyama discretization of $dx = \nabla\log p_\sigma\,dt + \sqrt2\,dw$, whose stationary law is
$p_\sigma$. Two caveats:
- *Mixing time.* Unless the start already has the right split, the weights are fixed only by particles crossing
  between modes. The expected crossing time grows roughly like $e^{\text{barrier}}$. The barrier is the drop in
  $\log p_\sigma$ along the axis from the lower peak (the lighter mode's) to the valley: the climb that moves the
  split toward the heavier mode, which is the direction every sampler here has to go. It is 0 while $p_\sigma$ has a
  single peak ($\sigma > 3.2$ for the default target) and 8.6 nats at $\sigma = 0.5$; the heavier mode's own well is
  $\log 4 \approx 1.4$ nats deeper.
- *Discretization.* On a Gaussian of variance $v$ the update is stable only for $\eta < 2v$, and its stationary
  variance is $v/(1-\eta/(2v))$ rather than $v$.

**The dilemma of one noise level.** Small $\sigma$: $p_\sigma \approx p_{\text{data}}$, but the barrier is high and,
within any practical budget, particles keep roughly the split they started with. Large $\sigma$: no barrier, but
$p_\sigma$ is a blurred $p_{\text{data}}$ whose split is wrong ($0.614$ at $\sigma=10$ instead of $0.8$), because the
blurred components spill across $x_1 = 0$: $P_\sigma(x_1>0) = \pi_L\,\Phi(-z) + \pi_R\,\Phi(z)$ with
$z = (d/2)/\sqrt{s^2+\sigma^2}$, where $P_\sigma$ is probability under $p_\sigma$ and $\Phi$ the standard normal CDF.
In between ($\sigma \approx 1.5$–2) the split comes out right within 2000 steps, but each mode of $p_\sigma$ is
1.8–2.2 times too wide.

**Why annealing works.** Both the split and the barrier of $p_\sigma$ are exact functions of $\sigma$. As $\sigma$
decreases, the split reaches $0.794$ at $\sigma \approx 1.9$, where the barrier is still only $1.4$ nats; the barrier
passes $5$ nats only around $\sigma \approx 1$, where the split is already $0.800$ (tables under "Observations"
below). So the split is settled while crossing is still easy. This ordering is structural: with
$z = (d/2)/\sqrt{s^2+\sigma^2}$, the split error of $p_\sigma$ is exactly $(\pi_R-\pi_L)\,\Phi(-z) \approx
(\pi_R-\pi_L)\,\varphi(z)/z$ ($\varphi$ the standard normal density), and once the modes have separated
($\sigma \lesssim 2$ here) the barrier is $z^2/2 - \tfrac12|\log(\pi_R/\pi_L)| - \log 2$ up to a small correction.
For 0.2/0.8 that is $z^2/2 - \log 4$ (8.61 vs. 8.63 nats at $\sigma=0.5$; 1.35 vs. 1.40 at $\sigma=1.89$). The error
that remains to be fixed shrinks like $e^{-\text{barrier}}$ while the time needed to fix it grows like
$e^{+\text{barrier}}$: 0.01 is left at 1 nat, 0.001 at 3 nats, 0.0001 at 5 nats. Lowering $\sigma$ slowly, the
particles stay near $p_\sigma$ at every level and arrive at the right split; jumping to a small $\sigma$ (a
*quench*) freezes the split of the level they left.

**Annealed Langevin dynamics** (lecture 2, slides 42–44): for $\ell = L,\dots,1$ run $K$ Langevin steps on
$p_{\sigma_\ell}$ with $\eta_\ell = \delta\,\sigma_\ell^2/\sigma_1^2$, handing the particles to the next level.
(Notation follows the lecture: $\sigma_L$ is the largest level. Algorithm 1 of Song & Ermon numbers the levels the
other way, $\sigma_1$ largest, and writes the step as $\tfrac{\alpha_i}{2}s_\theta + \sqrt{\alpha_i}\,\mathbf z_t$
with their $\mathbf z_t$ our $\epsilon$, i.e. $\alpha_i = 2\eta$; the rule $\alpha_i \propto \sigma_i^2$ keeps the drift-to-noise ratio independent of $\sigma$,
since $\|s(x,\sigma)\| \propto 1/\sigma$.) The
ladder turns "lower $\sigma$ slowly" into a schedule; its failure modes (start too low, too few levels, too few
steps per level, too large a step) each have a scenario on the page.

**Fair comparison.** The fixed-level sampler runs $L\cdot K$ steps at $\sigma_1$ with $\eta=\delta$. Both samplers
start from identical points, use the same noise sequence, end at the same level with the same step size, and
use $L\cdot K$ score evaluations per particle. The reference is $p_{\sigma_1}$ (what both target), whose
right-side fraction is exact (formula above with $\sigma = \sigma_1$).

**Where this leads (lecture 3).** Letting the ladder become continuous turns the noising into the
variance-exploding SDE; sampling then follows its reverse-time SDE, and Langevin steps like these return as the
"corrector" of predictor–corrector samplers (Song et al., 2021).

## 2. How to use

Designed for a desktop browser (≥ 1280 px wide). Sections §2 and §3 start animating when they scroll into
view and pause when they leave it. §2 also pauses after 2000 steps at each $\sigma$.

| Section | What to do |
|---|---|
| §1 Score | Move $\sigma$, $d$, $s$, $\pi$ (the target controls apply to the whole page). Hover: the exact score at the cursor as an arrow, plus a tooltip with the score, the posteriors $r_R, r_L$ and $\log p_\sigma$. The dashed line is $r_R=\tfrac12$ — once the modes are well apart, the only thing $\pi$ moves. Below: $\log p_\sigma(x_1,0)$, with the barrier drawn as a bracket from the valley up to the lower peak's level. |
| §2 One noise level | 400 particles run Langevin at one $\sigma$ (buttons 0.5 / 2 / 10 or the slider); 8 are highlighted with short trails. Each $\sigma$ gets a look of 2000 steps, the budget of the table, and then the run pauses; **▶ Keep going** lifts the budget, and a new $\sigma$, the noise switch, Reset or a click on the plot starts a new look. The trace chart shows $x_1$ of those 8 over the last 2000 steps, with each crossing circled (up to 60 in the window; at large $\sigma$ there are too many to mark); its vertical range covers both modes plus three standard deviations of $p_\sigma$. The histogram compares all particles with $p_{\text{data}}$ (solid) and $p_\sigma$ (dashed). Its vertical scale depends only on $\sigma$ and the target, so the curves stand still while the bars move. The top is the tallest bar expected if every particle sat in one mode, plus counting noise. At large $\sigma$ the narrow $p_{\text{data}}$ peaks run off the top, and a bar cut at the top gets a dark cap. Cards: right-side fraction now, what $p_\sigma$ and $p_{\text{data}}$ put on the right, barrier, crossings per particle since $\sigma$ was set. Click the plot to drop all particles at a point; untick the noise term to see gradient ascent. |
| §3 Why annealing works | Two cards state the two phases; the chart draws them against $\sigma$, decreasing to the right. Top panel: the exact share of $p_\sigma$ on the right (black, where the particles should be) and the particles' share (blue path, where they are). Bottom panel: the barrier. A dashed line divides phase ① (white: the split still moves, the barrier is low) from phase ② (gray: the split barely moves, the barrier rises). 500 particles run Langevin at the slider's $\sigma$. **Anneal slowly** lowers $\sigma$ from wherever the slider is to 0.5, geometrically, over 1000 steps; **Quench** jumps to 0.5; or drag the slider yourself. Below: the algorithm and the §4 noise ladder ($x_1$-marginal of $p_{\sigma_\ell}$ per level, active level highlighted during a §4 run). |
| §4 Final test | Pick a **scenario** on the left (each comes with its explanation and the parameters it changes), then Play / Step / Run to end. Big numbers: current right-side fraction vs. the goal. Bars: progress through the noise levels. The annealed view zooms out while $\sigma$ is large. Both histograms share one vertical scale for the whole run, set by $\sigma_1$ and the target, so their curves stand still and the two sides compare directly. Chart: right-side fraction over steps; the blue band is the exact split of the annealed sampler's current level. A run that diverges stops there, and its line ends in a cross. "All parameters" opens every setting; a warning appears when the step size is large or unstable. |
| §5 Seeds | Repeats §4 for seeds $1..R$ and reports mean ± std of the final right-side fraction next to the exact value. |

Run locally: `python3 -m http.server 8000` in this folder, then open http://localhost:8000.
(Opening `index.html` as a file does not work: ES modules need an HTTP server.)

## 3. Implementation

Plain HTML/CSS/JavaScript (ES modules) and Canvas 2D; KaTeX from a CDN for equations. No build step.

```
index.html                 text, equations, layout
style.css
src/math/rng.js            seeded PRNG (mulberry32) + Box–Muller normals
src/math/gmm.js            p_σ, score (log-sum-exp), posteriors, r_R = ½ line, Φ, exact right fraction,
                           x₁-marginal, barrier height
src/samplers/langevin.js   langevinStep (the update rule), noise ladder, annealed/fixed plans,
                           LangevinRun (step-wise), stability check
src/presets.js             §4 scenarios (shared with scripts/presets.mjs)
src/viz/canvas.js          zoomable view, heatmap, score arrows, r_R = ½ boundary, particles
src/viz/plots.js           histogram, split/barrier chart, x₁ traces, line chart, seed strip plot,
                           ladder, level bar, log-density slice
src/ui/state.js            one parameter store bound to all inputs
src/sections/common.js     shared helpers; Animator (animation that pauses off-screen)
src/sections/explorer.js   §1
src/sections/single.js     §2
src/sections/anneal.js     §3 sandbox
src/sections/compare.js    §4 (+ the ladder figure at the end of §3)
src/sections/seeds.js      §5
src/main.js                start-up and routing of parameter changes to sections
tests/math.test.js         correctness checks (node --test)
scripts/presets.mjs        reproduces the §4 table below
scripts/sandbox.mjs        reproduces the §2 and §3 tables below
```

Key details:
- **One update rule everywhere.** `langevinStep` in `src/samplers/langevin.js` is the only implementation of
  $x \leftarrow x + \eta\nabla\log p_\sigma(x) + \sqrt{2\eta}\,\epsilon$; §2, §3, §4, §5 and the scripts all call it.
- **Score** is computed with responsibilities normalized by log-sum-exp, so it stays finite far from both modes.
- **Same noise for both samplers:** each run owns an RNG with the same seed and draws two normals per particle
  per step in the same order, so the two samplers see identical $\epsilon_n$ (common random numbers).
- **Step sizes.** §2 and §3 use $\eta = 0.1\,(s^2+\sigma^2)$: a fixed fraction of the narrowest variance of
  $p_\sigma$, so the discretization bias is the same (≈ 5% variance) at every $\sigma$. §4 uses the NCSN rule
  $\eta_\ell = \delta\sigma_\ell^2/\sigma_1^2$, and warns when $\eta_\ell/(2(s^2+\sigma_\ell^2))$ is large (the
  curvature of $-\log p_\sigma$ is at most $1/(s^2+\sigma^2)$).
- **Crossings** (§2) are counted with hysteresis: a particle must pass $x_1 = \pm d/4$ on the other side, so
  jitter around $x_1 = 0$ is not counted.
- **The §3 chart** is computed, not fitted: split and barrier of $p_\sigma$ on a log grid of $\sigma$. The line
  between the two phases is the largest $\sigma$ at which the exact split is within 0.01 of $p_{\text{data}}$'s
  ($\sigma \approx 2.1$ by default, where the split is 0.790 and the barrier 1.0 nats); the labels are recomputed
  when the target changes. The barrier is 0 wherever $p_\sigma$ has a single peak. A label that bounds the barrier
  ("below 1.0 nats") rounds up, so it holds for every $\sigma$ in its zone (the barrier only grows as $\sigma$
  falls).
- **Tests** (`npm test`, Node ≥ 18): score vs. finite differences of $\log p_\sigma$; $p_\sigma$ and its marginal
  integrate to 1; exact right fraction vs. Monte Carlo; posteriors and the $r_R=\tfrac12$ line; noiseless
  Langevin converges to the peak on its side of the valley; Langevin on a Gaussian reproduces the biased stationary
  variance $v/(1-\eta/(2v))$; equal budgets and matching final level of both plans; the barrier is 0 while $p_\sigma$
  has one peak and grows along the ladder as the split approaches the weights, and never falls as $\sigma$ falls
  (48 targets across the slider ranges, which the §3 labels rely on); the barrier formula
  $z^2/2-\tfrac12|\log(\pi_R/\pi_L)|-\log 2$ for four weights; the headline result; slow descent vs.
  quench in the §3 sandbox; the fixed histogram top of §2 and §4 (above $p_\sigma$ everywhere, and rarely below the
  tallest bar even with every particle in one mode).

## 4. Observations and interpretation

All runs use the exact score of the default target ($d=10$, $s=1$, $\pi=0.8$) unless noted. "±" is the sample
standard deviation over seeds 1–10.

### §2 — no single noise level gets both the split and the shape

`node scripts/sandbox.mjs`, part (2): 400 particles start in the left (light) mode and run 2000 Langevin steps
at a single $\sigma$ with $\eta = 0.1(s^2+\sigma^2)$. "Crossings per particle" counts passages from $x_1 < -2.5$
to $x_1 > 2.5$ or back.

| σ | exact p_σ | final right fraction | crossings per particle |
|---|---|---|---|
| 0.5 | 0.800 | 0.018 ± 0.007 | 0.018 ± 0.007 |
| 1 | 0.800 | 0.415 ± 0.028 | 0.485 ± 0.035 |
| 1.5 | 0.798 | 0.792 ± 0.022 | 2.468 ± 0.074 |
| 2 | 0.792 | 0.791 ± 0.024 | 6.968 ± 0.134 |
| 10 | 0.614 | 0.614 ± 0.030 | 139.124 ± 0.453 |

- $\sigma = 0.5$: the target is right (0.800), but after 2000 steps only 1.8% of the particles have reached the
  right side.
- Crossing at $\sigma = 0.5$ is rare, not impossible. Part (4) keeps the same runs going: about 7 of the 400
  particles cross in the first 2000 steps and fewer later, as the left mode empties (5.4 per 2000 steps on average
  over 60,000 steps). The right side fills slowly and after 60,000 steps holds only 40.7%. The climb out of the light
  mode is 8.6 nats. This is why the page pauses §2 after 2000 steps and says "can't reach it in time", not "can't
  reach it".

  | σ | after 2000 steps | after 15,000 steps | after 60,000 steps |
  |---|---|---|---|
  | 0.5 | 0.018 ± 0.007 | 0.126 ± 0.017 | 0.407 ± 0.029 |
  | 10 | 0.614 ± 0.030 | 0.612 ± 0.026 | 0.627 ± 0.025 |
- $\sigma = 10$: about 139 crossings per particle; the particles match $p_\sigma$ (0.614; after 60,000 steps 0.627,
  the same within the ±0.025 scatter of one seed) — which is not $p_{\text{data}}$, and whose histogram is one broad
  bump.
- $\sigma = 1.5$ and $2$: the split comes out nearly right (0.792, 0.791), but each mode of $p_\sigma$ has standard deviation
  $\sqrt{3.25}\approx 1.8$ and $\sqrt{5}\approx 2.2$ instead of 1. The page shows this in the histogram, which is
  why §2 has one.

### §3 — why annealing works

Part (1): the exact split and barrier of $p_\sigma$ at the levels of the default ladder ($\sigma_L=10$, $\sigma_1=0.5$,
$L=10$, geometric).

| σ | exact right fraction | barrier (nats) |
|---|---|---|
| 10.0 | 0.614 | 0.0 |
| 7.17 | 0.653 | 0.0 |
| 5.14 | 0.698 | 0.0 |
| 3.68 | 0.743 | 0.0 |
| 2.64 | 0.777 | 0.3 |
| 1.89 | 0.794 | 1.4 |
| 1.36 | 0.799 | 3.0 |
| 0.973 | 0.800 | 5.1 |
| 0.697 | 0.800 | 7.0 |
| 0.500 | 0.800 | 8.6 |

Down to $\sigma \approx 3.2$, $p_\sigma$ has a single peak, so there is no barrier at all. The split moves
(0.614 → 0.794) while the barrier is at most 1.4 nats, and is within 0.001 of 0.800 (≥ 0.799) by the time the
barrier passes 3 nats. Annealing exploits exactly this ordering. On the page it is the two zones of the §3 chart:
the dashed line sits at $\sigma \approx 2.1$ (split 0.790, barrier 1.0 nats).

Part (3): 500 particles from the left mode, 300 steps at $\sigma=10$, then $\sigma$ lowered geometrically from 10 to
0.5 over the given number of steps, then 500 steps at $\sigma=0.5$.

| descent | final right fraction |
|---|---|
| quench (jump to 0.5) | 0.620 ± 0.017 |
| geometric over 100 steps | 0.748 ± 0.023 |
| geometric over 250 steps | 0.780 ± 0.022 |
| geometric over 500 steps | 0.783 ± 0.023 |
| geometric over 1000 steps | 0.798 ± 0.015 |
| geometric over 1500 steps | 0.796 ± 0.016 |
| geometric over 2000 steps | 0.792 ± 0.016 |

A quench keeps the split of $\sigma = 10$ (0.620 measured, 0.614 exact): the door closes before anything can move. A
slow descent tracks the black curve of the §3 chart and ends near the right split. 100 steps is clearly too fast
(0.748); from 250 steps on, the results lie within about two standard errors of one another (0.780–0.798; the
standard error of a 10-seed mean is about 0.006). "Anneal slowly" on the page uses 1000 steps.

### §4 — the final test

`node scripts/presets.mjs`: for each scenario, seeds 1–10, $N=1000$ particles, the final fraction of particles
with $x_1>0$. "Exact" is the right-side fraction of $p_{\sigma_1}$. Unless noted: uniform start on $[-8,8]^2$,
$\sigma_L=10$, $\sigma_1=0.5$, geometric ladder, $L=10$, $K=100$, $\delta=0.05$. For scale, 1000 independent exact
draws would have std $\sqrt{0.8\cdot0.2/1000}\approx 0.013$.

| scenario | barrier at σ₁ (nats) | exact | fixed level | annealed |
|---|---|---|---|---|
| Default | 8.6 | 0.800 | 0.507 ± 0.014 | 0.789 ± 0.012 |
| All start on the left (initial distribution = left) | 8.6 | 0.800 | 0.004 ± 0.002 | 0.789 ± 0.012 |
| 10× budget (K = 1000) | 8.6 | 0.800 | 0.521 ± 0.011 | 0.796 ± 0.014 |
| σ_L too small (initial distribution = left, σ_L = 1.5) | 8.6 | 0.800 | 0.004 ± 0.002 | 0.442 ± 0.017 |
| Too few levels (L = 2, K = 500) | 8.6 | 0.800 | 0.507 ± 0.014 | 0.614 ± 0.014 |
| Rushed (K = 5) | 8.6 | 0.800 | 0.505 ± 0.014 | 0.728 ± 0.018 |
| δ too large (δ = 1) | 8.6 | 0.800 | 0.604 ± 0.019 | diverges |
| Close modes (d = 4) | 0.3 | 0.778 | 0.773 ± 0.011 | 0.771 ± 0.015 |

1. **The score finds the modes but not their weights.** Fixed-level Langevin keeps the split of its
   initialization: ≈ 0.5 from a symmetric start, 0.004 when every particle starts on the left. Its spread over
   seeds is as small as the annealed one's, so this is a bias, not noise.
2. **More steps barely help.** Ten times the budget moves the fixed-level fraction from 0.507 to 0.521: with a
   8.6-nat barrier, crossings are rare events whose waiting time grows like $e^{8.6}$, not like the step count.
3. **Annealing works:** 0.789 and 0.796 against the exact 0.800. The gap at $K=100$ is not noise but a small
   tracking lag: 0.011 is about three standard errors of a 10-seed mean (0.012/√10 ≈ 0.004). With $K=1000$ steps
   per level it shrinks to 0.004, within noise.
4. **The top of the ladder must remove the barrier.** With $\sigma_L=1.5$ the barrier is already 2.5 nats at the
   top, and annealing inherits part of the failure (0.442 from a left start).
5. **Consecutive levels must overlap.** With only $\sigma_L=10$ and $\sigma_1=0.5$, the result 0.614 equals the
   exact right fraction of $p_{\sigma_L}$ (0.614), not of $p_{\sigma_1}$: the jump is a quench, as in §3.
6. **Each level needs enough steps.** With $K=5$ (50 steps in total) the annealed sampler lags behind the split
   of each level and ends at 0.728 — between the quench and the full schedule, and still far above the fixed level
   with the same 50 steps (0.505).
7. **Step size matters at both ends.** $\eta_L = \delta\sigma_L^2/\sigma_1^2 = 400 > 2(s^2+\sigma_L^2) = 202$ makes
   the annealed chain diverge at the top level. The fixed chain with $\eta = 1$ is stable but biased: its modes
   are wider than $p_{\sigma_1}$'s, so it crosses more (0.604).
8. **When modes overlap, plain Langevin is enough** (barrier 0.3 nats at $\sigma_1$): both agree with the exact
   value.

Seed 1 of each scenario is what the page shows when you pick it, so the live numbers differ slightly from the
means above (e.g. Default: fixed 0.522, annealed 0.783).

## 5. References

- Y. Song, S. Ermon. *Generative Modeling by Estimating Gradients of the Data Distribution.* NeurIPS 2019.
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021.
- C.-H. Lai, Y. Song, D. Kim, Y. Mitsufuji, S. Ermon. *The Principles of Diffusion Models.* 2025.
- Course lecture 2, *Score-Based Perspective: From EBMs to NCSN*.
- G. O. Roberts, R. L. Tweedie. *Exponential convergence of Langevin distributions and their discrete approximations.* Bernoulli, 1996.
