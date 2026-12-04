// Entry point: renders the equations, binds the controls, starts each section
// and routes parameter changes to the sections that depend on them.
//
//   §1 sections/explorer.js  the score of the perturbed mixture
//   §2 sections/single.js    Langevin at one noise level: stuck or blurred
//   §3 sections/anneal.js    "you are the noise scheduler" + the split/barrier chart
//   §4 sections/compare.js   the final test, side by side (+ the §3 ladder)
//   §5 sections/seeds.js     repeated seeds
//
// All math lives in src/math and src/samplers.

import { onChange, bindInputs } from "./ui/state.js";
import * as explorer from "./sections/explorer.js";
import * as single from "./sections/single.js";
import * as anneal from "./sections/anneal.js";
import * as compare from "./sections/compare.js";
import * as seeds from "./sections/seeds.js";

const TARGET = new Set(["sep", "std", "wRight"]);
const LADDER = new Set(["L", "sigmaMax", "sigmaMin", "ladder"]);

onChange((keys) => {
  const has = (set) => keys.some((k) => set.has(k));
  if (has(explorer.KEYS)) explorer.draw();

  if (has(TARGET) || keys.includes("trajInit")) single.reset();
  else if (keys.includes("sigmaTraj")) single.onSigma();
  else if (keys.includes("trajNoise")) single.draw();

  if (has(TARGET) || keys.includes("annealInit")) anneal.reset();
  else if (keys.includes("sigmaAnneal")) anneal.onSigma();
  else if (has(LADDER)) anneal.draw(); // ladder ticks on the §3 chart

  if (has(compare.KEYS)) {
    compare.onParams();
    seeds.invalidate();
  }
});

let resizeTimer = 0;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    explorer.draw();
    single.draw();
    anneal.draw();
    compare.draw();
    seeds.draw();
  }, 100);
});

if (window.renderMathInElement) {
  window.renderMathInElement(document.body, {
    delimiters: [
      { left: "$$", right: "$$", display: true },
      { left: "$", right: "$", display: false },
    ],
    ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
  });
}
bindInputs();
explorer.init();
single.init();
compare.init(); // before anneal: the §3 chart shows the §4 ladder
anneal.init();
seeds.init();
