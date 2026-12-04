// One shared parameter store. Every input carrying data-bind="key" edits
// state[key]; every element carrying data-show="key" displays it. Inputs bound
// to the same key (e.g. the target controls repeated in §1 and §4) stay in sync.

export const state = {
  // target distribution p_data
  sep: 10,
  std: 1,
  wRight: 0.8,
  // §1 score explorer
  sigmaExplore: 1,
  showArrows: true,
  // §2 one noise level
  sigmaTraj: 0.5,
  trajNoise: true,
  trajInit: "left",
  // §3 the scheduler sandbox
  sigmaAnneal: 10,
  annealInit: "left",
  // §4 comparison
  init: "uniform",
  n: 1000,
  L: 10,
  K: 100,
  sigmaMax: 10,
  sigmaMin: 0.5,
  ladder: "geometric",
  delta: 0.05,
  seed: 1,
  speed: 5,
  // §5 repeated seeds
  seeds: 20,
};

const listeners = [];
export function onChange(fn) {
  listeners.push(fn);
}

/** Update values; listeners hear only about keys whose value actually changed. */
export function set(patch) {
  const keys = Object.keys(patch).filter((k) => state[k] !== patch[k]);
  Object.assign(state, patch);
  syncInputs();
  if (keys.length) for (const fn of listeners) fn(keys);
}

function fromInput(el) {
  if (el.type === "checkbox") return el.checked;
  if (el.tagName === "SELECT" && el.dataset.num === undefined) return el.value;
  const v = Number(el.value);
  return el.dataset.scale === "log" ? Math.pow(10, v) : v;
}

function toInput(el, v) {
  if (el.dataset.scale === "log") return String(Math.log10(v));
  return String(v);
}

function format(el, v) {
  if (typeof v !== "number") return v;
  const d = el.dataset.fmt;
  return d === undefined ? String(v) : v.toFixed(Number(d));
}

export function syncInputs(root = document) {
  for (const el of root.querySelectorAll("[data-bind]")) {
    const v = state[el.dataset.bind];
    if (el.type === "checkbox") el.checked = Boolean(v);
    else if (document.activeElement !== el || el.type !== "number") el.value = toInput(el, v);
  }
  for (const el of root.querySelectorAll("[data-show]")) {
    el.textContent = format(el, state[el.dataset.show]);
  }
}

export function bindInputs(root = document) {
  for (const el of root.querySelectorAll("[data-bind]")) {
    const ev = el.tagName === "SELECT" || el.type === "number" || el.type === "checkbox" ? "change" : "input";
    el.addEventListener(ev, () => {
      const v = fromInput(el);
      if (typeof v === "number" && !Number.isFinite(v)) return;
      set({ [el.dataset.bind]: v });
    });
  }
  syncInputs(root);
}
