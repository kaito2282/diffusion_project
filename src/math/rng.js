// Seeded pseudo-random numbers.
//
// Every run is reproducible from its seed. Both samplers in a comparison are
// given generators with the same seed, so they start from identical points and
// (because they draw the same number of normals in the same order) receive the
// same noise sequence z_0, z_1, ... — "common random numbers". Any difference
// in their outputs is then caused by the noise schedule, not by luck.

/** mulberry32: small, fast 32-bit generator returning uniforms in [0, 1). */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class RNG {
  constructor(seed) {
    this.next = mulberry32(seed);
    this.spare = null;
  }

  uniform(lo = 0, hi = 1) {
    return lo + (hi - lo) * this.next();
  }

  /** Standard normal N(0, 1) by the Box–Muller transform. */
  normal() {
    if (this.spare !== null) {
      const s = this.spare;
      this.spare = null;
      return s;
    }
    let u1 = this.next();
    while (u1 <= 0) u1 = this.next();
    const u2 = this.next();
    const r = Math.sqrt(-2 * Math.log(u1));
    this.spare = r * Math.sin(2 * Math.PI * u2);
    return r * Math.cos(2 * Math.PI * u2);
  }
}
