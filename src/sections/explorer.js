// §1 — the score of the perturbed mixture: density, arrows, the r_R = ½ line,
// and the log-density along the axis through both modes.

import { state } from "../ui/state.js";
import { perturb, score, logDensity, posterior, barrierHeight } from "../math/gmm.js";
import {
  COLORS, View, fitCanvas, drawHeatmap, drawScoreField, drawAxesOverlay, drawBoundary, drawArrow,
} from "../viz/canvas.js";
import { slicePlot } from "../viz/plots.js";
import { $, mixture, eventToWorld } from "./common.js";

const view = new View();
let hover = null;

export function draw() {
  const { ctx, w, h } = fitCanvas($("explorer"));
  view.size(w, h);
  const comps = perturb(mixture(), state.sigmaExplore);
  drawHeatmap(ctx, view, comps);
  if (state.showArrows) drawScoreField(ctx, view, comps);
  drawBoundary(ctx, view, comps);
  drawAxesOverlay(ctx, view);
  if (hover) {
    // the exact score at the cursor, as a highlighted arrow
    const [x, y] = hover;
    const [gx, gy] = score(comps, x, y);
    const m = Math.hypot(gx, gy);
    const px = view.px(x);
    const py = view.py(y);
    ctx.save();
    ctx.strokeStyle = COLORS.burst;
    ctx.fillStyle = COLORS.burst;
    ctx.lineWidth = 2.5;
    if (m > 1e-9) {
      const len = 70 * Math.tanh(m / 2);
      drawArrow(ctx, px, py, px + (gx / m) * len, py - (gy / m) * len, 8);
    }
    ctx.beginPath();
    ctx.arc(px, py, 3.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }
  const s = fitCanvas($("slice"));
  slicePlot(s.ctx, s.w, s.h, comps, barrierHeight(comps));
}

function showTooltip(ev, x, y) {
  const comps = perturb(mixture(), state.sigmaExplore);
  const [gx, gy] = score(comps, x, y);
  const [rL, rR] = posterior(comps, x, y);
  const tip = $("tooltip");
  tip.innerHTML =
    `x̃ = (${x.toFixed(2)}, ${y.toFixed(2)})<br>` +
    `<b>score</b> = (${gx.toFixed(2)}, ${gy.toFixed(2)}), |score| = ${Math.hypot(gx, gy).toFixed(2)}<br>` +
    `r<sub>R</sub>(x̃) = ${rR.toFixed(3)} &nbsp; r<sub>L</sub>(x̃) = ${rL.toFixed(3)}<br>` +
    `log p<sub>σ</sub>(x̃) = ${logDensity(comps, x, y).toFixed(2)}`;
  tip.hidden = false;
  tip.style.left = `${ev.clientX + 16}px`;
  tip.style.top = `${ev.clientY + 16}px`;
}

export function init() {
  const cv = $("explorer");
  cv.addEventListener("mousemove", (ev) => {
    const [x, y] = eventToWorld(ev, cv, view);
    hover = [x, y];
    showTooltip(ev, x, y);
    draw();
  });
  cv.addEventListener("mouseleave", () => {
    hover = null;
    $("tooltip").hidden = true;
    draw();
  });
  draw();
}

export const KEYS = new Set(["sep", "std", "wRight", "sigmaExplore", "showArrows"]);
