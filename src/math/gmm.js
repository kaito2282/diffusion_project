// Two-dimensional Gaussian mixture with isotropic components, and everything
// we need about it in closed form.
//
//   p_data(x) = Σ_k π_k N(x; μ_k, s_k² I)
//
// Perturbing with Gaussian noise of level σ (x̃ = x + σ ε) convolves each
// component with N(0, σ² I), so the perturbed density stays a mixture:
//
//   p_σ(x̃) = Σ_k π_k N(x̃; μ_k, (s_k² + σ²) I)
//
// Its score is a responsibility-weighted average of component scores:
//
//   ∇ log p_σ(x̃) = Σ_k r_k(x̃) (μ_k − x̃) / v_k,   v_k = s_k² + σ²,
//   r_k(x̃) = π_k N(x̃; μ_k, v_k I) / p_σ(x̃)      (posterior of component k)
//
// No network is trained: this exact score plays the role of s_φ*(x̃, σ).

/**
 * A two-mode mixture on the horizontal axis.
 *   sep    distance between the two means: μ_L = (−sep/2, 0), μ_R = (+sep/2, 0)
 *   std    component standard deviation s (both components)
 *   wRight mixture weight of the right component (left gets 1 − wRight)
 */
export function twoModeMixture({ sep, std, wRight }) {
  return [
    { w: 1 - wRight, mx: -sep / 2, my: 0, s2: std * std },
    { w: wRight, mx: sep / 2, my: 0, s2: std * std },
  ];
}

/** Components of p_σ: same weights and means, variances s_k² + σ². */
export function perturb(mix, sigma) {
  const sig2 = sigma * sigma;
  return mix.map((c) => ({ w: c.w, mx: c.mx, my: c.my, v: c.s2 + sig2 }));
}

/** log N(x; μ, v I) in two dimensions. */
function logNormal2(x, y, c) {
  const dx = x - c.mx;
  const dy = y - c.my;
  return -(dx * dx + dy * dy) / (2 * c.v) - Math.log(2 * Math.PI * c.v);
}

/** log p_σ(x, y), computed with log-sum-exp so far tails do not underflow. */
export function logDensity(comps, x, y) {
  let m = -Infinity;
  const l = new Array(comps.length);
  for (let k = 0; k < comps.length; k++) {
    l[k] = Math.log(comps[k].w) + logNormal2(x, y, comps[k]);
    if (l[k] > m) m = l[k];
  }
  let s = 0;
  for (let k = 0; k < comps.length; k++) s += Math.exp(l[k] - m);
  return m + Math.log(s);
}

/**
 * Score ∇ log p_σ at (x, y), written into out = [gx, gy].
 * Responsibilities r_k are a softmax of log π_k + log N_k, normalized by
 * subtracting the largest logit (numerically stable far from every mode).
 */
export function score(comps, x, y, out = [0, 0]) {
  const K = comps.length;
  let m = -Infinity;
  const l = scratch(K);
  for (let k = 0; k < K; k++) {
    l[k] = Math.log(comps[k].w) + logNormal2(x, y, comps[k]);
    if (l[k] > m) m = l[k];
  }
  let z = 0;
  for (let k = 0; k < K; k++) {
    l[k] = Math.exp(l[k] - m);
    z += l[k];
  }
  let gx = 0;
  let gy = 0;
  for (let k = 0; k < K; k++) {
    const r = l[k] / z; // r_k(x)
    const c = comps[k];
    gx += (r * (c.mx - x)) / c.v;
    gy += (r * (c.my - y)) / c.v;
  }
  out[0] = gx;
  out[1] = gy;
  return out;
}

let scratchBuf = new Float64Array(8);
function scratch(K) {
  if (scratchBuf.length < K) scratchBuf = new Float64Array(K);
  return scratchBuf;
}

/** Posterior probabilities r_k(x) = π_k N(x; μ_k, v_k I) / p_σ(x). */
export function posterior(comps, x, y) {
  const l = comps.map((c) => Math.log(c.w) + logNormal2(x, y, c));
  const m = Math.max(...l);
  const e = l.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / z);
}

/**
 * For two components with equal variance v (true here: both have s² + σ²),
 * the set where r_L = r_R = ½ is the vertical line
 *   x₁* = (μ_L + μ_R)/2 − v log(π_R / π_L) / (μ_R − μ_L).
 * The weights move only this line; the score on either side does not see them.
 */
export function equalPosteriorX(comps) {
  const [L, R] = comps[0].mx < comps[1].mx ? comps : [comps[1], comps[0]];
  return (L.mx + R.mx) / 2 - (L.v * Math.log(R.w / L.w)) / (R.mx - L.mx);
}

/** Standard normal CDF Φ via erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7). */
export function normCdf(t) {
  const z = Math.abs(t) / Math.SQRT2;
  const k = 1 / (1 + 0.3275911 * z);
  const poly =
    k * (0.254829592 + k * (-0.284496736 + k * (1.421413741 + k * (-1.453152027 + k * 1.061405429))));
  const erf = 1 - poly * Math.exp(-z * z);
  return t >= 0 ? 0.5 * (1 + erf) : 0.5 * (1 - erf);
}

/**
 * P(x > 0) under p_σ — the exact "fraction on the right side":
 *   Σ_k π_k Φ(μ_k,x / √v_k)
 */
export function rightFraction(comps) {
  let p = 0;
  for (const c of comps) p += c.w * normCdf(c.mx / Math.sqrt(c.v));
  return p;
}

/** Density of the horizontal coordinate under p_σ: Σ_k π_k N(x; μ_k,x, v_k). */
export function marginalX(comps, x) {
  let p = 0;
  for (const c of comps) {
    const d = x - c.mx;
    p += (c.w * Math.exp(-(d * d) / (2 * c.v))) / Math.sqrt(2 * Math.PI * c.v);
  }
  return p;
}

/**
 * The valley between the two modes along the horizontal axis (y = 0).
 * Returns { barrier, peaks: [{ x, l }], valley: { x, l } | null }, l = log p_σ.
 *
 * barrier = log p_σ at the LOWER of the two peaks minus log p_σ at the valley:
 * the climb out of the lighter mode. That is the climb that moves the split
 * toward the heavier mode, which is the direction every sampler on the page has
 * to go (from the light 0.2 mode to the heavy 0.8 one); the heavier mode's own
 * well is deeper by about |log(π_R/π_L)|. Langevin needs a time that grows
 * roughly like exp(barrier) to make the climb (Kramers).
 *
 * When p_σ has a single peak there is no valley and the barrier is 0. Every
 * peak and valley lies between the outermost means: outside them every
 * component, and so p_σ, falls off monotonically.
 */
export function valleyOf(comps, n = 600) {
  const xs = comps.map((c) => c.mx);
  const lo = Math.min(...xs);
  const hi = Math.max(...xs);
  const X = (i) => lo + ((hi - lo) * i) / n;
  const l = [];
  for (let i = 0; i <= n; i++) l.push(logDensity(comps, X(i), 0));
  const peaks = [];
  for (let i = 0; i <= n; i++) {
    if ((i === 0 || l[i] >= l[i - 1]) && (i === n || l[i] > l[i + 1])) peaks.push(i);
  }
  if (peaks.length < 2) return { barrier: 0, peaks: peaks.map((i) => ({ x: X(i), l: l[i] })), valley: null };
  const a = peaks[0];
  const b = peaks[peaks.length - 1];
  let v = a;
  for (let i = a; i <= b; i++) if (l[i] < l[v]) v = i;
  return {
    barrier: Math.max(0, Math.min(l[a], l[b]) - l[v]),
    peaks: [{ x: X(a), l: l[a] }, { x: X(b), l: l[b] }],
    valley: { x: X(v), l: l[v] },
  };
}

/** The barrier of valleyOf(): the climb out of the lighter mode, in nats; 0 with one peak. */
export function barrierHeight(comps) {
  return valleyOf(comps).barrier;
}
