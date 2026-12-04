// Helpers shared by the section modules.

import { state } from "../ui/state.js";
import { twoModeMixture } from "../math/gmm.js";
import { annealedPlan, fixedPlan } from "../samplers/langevin.js";

export const $ = (id) => document.getElementById(id);

/** The target p_data for the current slider values. */
export const mixture = () => twoModeMixture(state);

/** Plans of §4 for the current settings (σ_L is clamped to be ≥ σ_1). */
export function plans() {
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

export function eventToWorld(ev, canvas, view) {
  const r = canvas.getBoundingClientRect();
  return [view.wx(ev.clientX - r.left), view.wy(ev.clientY - r.top)];
}

/**
 * requestAnimationFrame loop that only runs while the given element is on
 * screen, so sections you scrolled past do not keep computing.
 * frame() returns false to stop playing. With autoplay, playback starts the
 * first time the element becomes visible.
 */
export class Animator {
  constructor(el, frame, { autoplay = false, onState = () => {} } = {}) {
    this.frame = frame;
    this.onState = onState;
    this.playing = false;
    this.visible = false;
    this.raf = 0;
    this.autoplay = autoplay;
    new IntersectionObserver((entries) => {
      this.visible = entries.some((e) => e.isIntersecting);
      if (this.visible && this.autoplay) {
        this.autoplay = false;
        this.play();
      }
      this.kick();
    }, { threshold: 0.15 }).observe(el);
  }
  play() {
    this.playing = true;
    this.onState(true);
    this.kick();
  }
  pause() {
    this.playing = false;
    this.onState(false);
  }
  toggle() {
    this.playing ? this.pause() : this.play();
  }
  kick() {
    if (this.playing && this.visible && !this.raf) this.raf = requestAnimationFrame(() => this.tick());
  }
  tick() {
    this.raf = 0;
    if (!this.playing || !this.visible) return;
    if (this.frame() === false) return this.pause();
    this.kick();
  }
}
