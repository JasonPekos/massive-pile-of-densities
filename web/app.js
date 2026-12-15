/* massive-pile-of-densities Gallery + 2x2 Model Inspector */

const SAMPLER_COLORS = {
  NUTS: "#2563eb",
  MALA: "#d97706",
  RWMH: "#dc2626",
  "PT-RWMH": "#059669",
};

function samplerColor(shortName, idx) {
  if (SAMPLER_COLORS[shortName]) return SAMPLER_COLORS[shortName];
  const fallback = ["#7c3aed", "#0891b2", "#db2777", "#4f46e5"];
  return fallback[idx % fallback.length];
}

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Viridis-like perceptually uniform ramp for heatmaps
function viridis(t) {
  const c = Math.max(0, Math.min(1, t));
  const stops = [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ];
  const x = c * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const r = Math.round(stops[i][0] + f * (stops[i + 1][0] - stops[i][0]));
  const g = Math.round(stops[i][1] + f * (stops[i + 1][1] - stops[i][1]));
  const b = Math.round(stops[i][2] + f * (stops[i + 1][2] - stops[i][2]));
  return `rgb(${r},${g},${b})`;
}

// Diverging blue-white-red ramp for Gabor textures
function diverging(t) {
  const c = Math.max(-1, Math.min(1, t));
  if (c < 0) {
    const a = -c;
    const r = Math.round(248 - a * (248 - 37));
    const g = Math.round(250 - a * (250 - 99));
    const b = Math.round(252 - a * (252 - 235));
    return `rgb(${r},${g},${b})`;
  } else {
    const a = c;
    const r = Math.round(248 - a * (248 - 220));
    const g = Math.round(250 - a * (250 - 38));
    const b = Math.round(252 - a * (252 - 38));
    return `rgb(${r},${g},${b})`;
  }
}

const state = {
  bundle: null,
  activeFilter: "all",
  searchQuery: "",
  currentModel: null,
  vizTab: "domain",
  showPrior: true,
  codeTab: "wren",
  dagTab: "bishop",
  dagZoom: 1.0,
  logScale: true,
};

// --- Tooltip helpers ---
const tooltipEl = document.getElementById("tooltip");
function showTooltip(evt, html) {
  tooltipEl.innerHTML = html;
  tooltipEl.classList.remove("hidden");
  const x = Math.min(window.innerWidth - 290, evt.clientX + 12);
  const y = Math.min(window.innerHeight - 100, evt.clientY + 12);
  tooltipEl.style.left = `${x}px`;
  tooltipEl.style.top = `${y}px`;
}
function hideTooltip() {
  tooltipEl.classList.add("hidden");
}

// --- SVG Plot Renderers ---

function renderRVPlot(viz, { showPrior = true, compact = false } = {}) {
  const W = compact ? 320 : 620;
  const H = compact ? 140 : 310;
  const pad = compact
    ? { l: 28, r: 10, t: 10, b: 18 }
    : { l: 50, r: 18, t: 18, b: 36 };

  const xs = viz.t_grid;
  const allY = [...viz.rv, ...viz.truth_curve];
  if (!compact && viz.posterior_curves) {
    viz.posterior_curves.forEach((c) => allY.push(...c));
  }
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...allY) - 6;
  let yMax = Math.max(...allY) + 6;
  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((y - yMin) / (yMax - yMin || 1)) * (H - pad.t - pad.b);

  const poly = (ys) =>
    ys.map((y, i) => `${sx(xs[i]).toFixed(1)},${sy(Math.max(yMin, Math.min(yMax, y))).toFixed(1)}`).join(" ");

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}" fill="#fafbfd" stroke="#e2e8f0"/>`;

  // Prior curves (optional)
  if (showPrior && viz.prior_curves) {
    for (const c of viz.prior_curves) {
      svg += `<polyline fill="none" stroke="#94a3b8" stroke-opacity="0.38" stroke-width="1.1" stroke-dasharray="3 2" points="${poly(c)}"/>`;
    }
  }
  // Posterior NUTS draw curves
  if (viz.posterior_curves) {
    for (const c of viz.posterior_curves) {
      svg += `<polyline fill="none" stroke="#2563eb" stroke-opacity="0.32" stroke-width="1.5" points="${poly(c)}"/>`;
    }
  }
  // Ground truth curve
  svg += `<polyline fill="none" stroke="#0f172a" stroke-width="${compact ? 1.5 : 2}" points="${poly(viz.truth_curve)}"/>`;

  // Data points + error bars
  for (let i = 0; i < viz.t.length; i++) {
    const cx = sx(viz.t[i]).toFixed(1);
    const cy = sy(viz.rv[i]).toFixed(1);
    const yTop = sy(viz.rv[i] + viz.rv_err[i]).toFixed(1);
    const yBot = sy(viz.rv[i] - viz.rv_err[i]).toFixed(1);
    svg += `<line x1="${cx}" y1="${yTop}" x2="${cx}" y2="${yBot}" stroke="#dc2626" stroke-width="1.2" stroke-opacity="0.7"/>`;
    svg += `<circle cx="${cx}" cy="${cy}" r="${compact ? 2.1 : 3.2}" fill="#dc2626" stroke="#fff" stroke-width="0.8"/>`;
  }

  if (!compact) {
    // Axes & legend
    svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)">Time (days)</text>`;
    svg += `<text x="14" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)" transform="rotate(-90 14 ${(pad.t + H - pad.b) / 2})">RV (m/s)</text>`;
    // Mini inline legend
    svg += `<g transform="translate(${pad.l + 10}, ${pad.t + 14})" font-family="var(--mono)" font-size="10" fill="#334155">
      <line x1="0" y1="0" x2="14" y2="0" stroke="#0f172a" stroke-width="2"/><text x="18" y="3">truth</text>
      <line x1="62" y1="0" x2="76" y2="0" stroke="#2563eb" stroke-width="2"/><text x="80" y="3">NUTS draws</text>
      <circle cx="158" cy="0" r="3" fill="#dc2626"/><text x="166" y="3">obs ± σ</text>
      ${showPrior ? `<line x1="224" y1="0" x2="238" y2="0" stroke="#94a3b8" stroke-dasharray="3 2" stroke-width="1.3"/><text x="242" y="3">prior</text>` : ""}
    </g>`;
  }
  svg += `</svg>`;
  return svg;
}

function renderBridgePlot(viz, { showPrior = true, compact = false } = {}) {
  const W = compact ? 320 : 620;
  const H = compact ? 140 : 310;
  const pad = compact
    ? { l: 16, r: 16, t: 8, b: 10 }
    : { l: 46, r: 20, t: 16, b: 34 };

  const xg = viz.x_grid, yg = viz.y_grid, V = viz.V_grid;
  const xMin = xg[0], xMax = xg[xg.length - 1];
  const yMin = yg[0], yMax = yg[yg.length - 1];
  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

  const cw = (W - pad.l - pad.r) / xg.length + 0.6;
  const ch = (H - pad.t - pad.b) / yg.length + 0.6;
  let vMin = Infinity, vMax = -Infinity;
  for (const row of V) for (const v of row) { if (v < vMin) vMin = v; if (v > vMax) vMax = v; }

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  // Potential heatmap
  for (let r = 0; r < yg.length; r++) {
    const py = sy(yg[r]) - ch / 2;
    for (let c = 0; c < xg.length; c++) {
      const px = sx(xg[c]) - cw / 2;
      const t = (V[r][c] - vMin) / (vMax - vMin || 1);
      svg += `<rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" fill="${viridis(t)}" fill-opacity="0.82"/>`;
    }
  }

  const pathPts = (p) =>
    p.x.map((xv, i) => `${sx(xv).toFixed(1)},${sy(p.y[i]).toFixed(1)}`).join(" ");

  if (showPrior && viz.prior_paths) {
    for (const p of viz.prior_paths) {
      svg += `<polyline fill="none" stroke="#ffffff" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 2" points="${pathPts(p)}"/>`;
    }
  }
  if (viz.posterior_paths) {
    for (const p of viz.posterior_paths) {
      svg += `<polyline fill="none" stroke="#ffdf6b" stroke-opacity="0.88" stroke-width="${compact ? 1.4 : 2.1}" points="${pathPts(p)}"/>`;
    }
  }

  // Start & finish pins
  svg += `<circle cx="${sx(viz.start[0]).toFixed(1)}" cy="${sy(viz.start[1]).toFixed(1)}" r="${compact ? 4 : 5.5}" fill="#22c55e" stroke="#0f172a" stroke-width="1.5"/>`;
  svg += `<circle cx="${sx(viz.finish[0]).toFixed(1)}" cy="${sy(viz.finish[1]).toFixed(1)}" r="${compact ? 4 : 5.5}" fill="#ef4444" stroke="#0f172a" stroke-width="1.5"/>`;

  if (!compact) {
    svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)">x (start green (-1,0) → end red (+1,0); bright center = obstacle V)</text>`;
    svg += `<text x="14" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)" transform="rotate(-90 14 ${(pad.t + H - pad.b) / 2})">y</text>`;
  }
  svg += `</svg>`;
  return svg;
}

function renderGaborTileSVG(img, H_grid, W_grid, sizePx = 128) {
  const maxAbs = Math.max(0.5, ...img.map((v) => Math.abs(v)));
  const cell = sizePx / W_grid;
  let svg = `<svg viewBox="0 0 ${sizePx} ${sizePx}" width="${sizePx}" height="${sizePx}" style="border-radius:6px;border:1px solid #cbd5e1" xmlns="http://www.w3.org/2000/svg">`;
  for (let r = 0; r < H_grid; r++) {
    for (let c = 0; c < W_grid; c++) {
      // Julia filled (y, x) with x fastest -> idx = r*W + c
      const val = img[(H_grid - 1 - r) * W_grid + c] ?? 0;
      svg += `<rect x="${(c * cell).toFixed(1)}" y="${(r * cell).toFixed(1)}" width="${(cell + 0.4).toFixed(1)}" height="${(cell + 0.4).toFixed(1)}" fill="${diverging(val / maxAbs)}"/>`;
    }
  }
  svg += `</svg>`;
  return svg;
}

function renderGaborPanel(viz, { showPrior = true, compact = false } = {}) {
  if (compact) {
    // Side-by-side observed + truth mini thumbnails
    const s = 110;
    return `<svg viewBox="0 0 250 120" xmlns="http://www.w3.org/2000/svg">
      <g transform="translate(8,5)">${renderGaborTileSVG(viz.observed_img, viz.H, viz.W, s).replace(/^<svg[^>]*>|<\/svg>$/g, "")}</g>
      <g transform="translate(132,5)">${renderGaborTileSVG(viz.truth_img, viz.H, viz.W, s).replace(/^<svg[^>]*>|<\/svg>$/g, "")}</g>
    </svg>`;
  }
  const tiles = [
    { label: "Observed (noisy)", img: viz.observed_img },
    { label: "Ground truth", img: viz.truth_img },
  ];
  if (viz.posterior_imgs && viz.posterior_imgs.length > 0) {
    tiles.push({ label: "NUTS draw #1", img: viz.posterior_imgs[0] });
    if (viz.posterior_imgs.length > 1) {
      tiles.push({ label: "NUTS draw #2", img: viz.posterior_imgs[viz.posterior_imgs.length - 1] });
    }
  }
  if (showPrior && viz.prior_imgs && viz.prior_imgs.length > 0) {
    tiles.push({ label: "Prior draw", img: viz.prior_imgs[0] });
  }
  return `<div class="gabor-grid-wrap">${tiles
    .map(
      (t) => `<div class="gabor-tile">
        ${renderGaborTileSVG(t.img, viz.H, viz.W, 136)}
        <span class="gabor-tile-label">${esc(t.label)}</span>
      </div>`
    )
    .join("")}</div>`;
}

function renderFunnelPlot(viz, { showPrior = true, compact = false } = {}) {
  const W = compact ? 320 : 620;
  const H = compact ? 140 : 310;
  const pad = compact
    ? { l: 16, r: 16, t: 8, b: 10 }
    : { l: 48, r: 18, t: 18, b: 36 };

  const xg = viz.x_grid, vg = viz.v_grid, G = viz.lp_grid;
  const xMin = xg[0], xMax = xg[xg.length - 1];
  const vMin = vg[0], vMax = vg[vg.length - 1];
  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const sy = (v) => H - pad.b - ((v - vMin) / (vMax - vMin)) * (H - pad.t - pad.b);

  const cw = (W - pad.l - pad.r) / xg.length + 0.6;
  const ch = (H - pad.t - pad.b) / vg.length + 0.6;
  let lo = Infinity, hi = -Infinity;
  for (const row of G) for (const val of row) { if (val < lo) lo = val; if (val > hi) hi = val; }

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  for (let r = 0; r < vg.length; r++) {
    const py = sy(vg[r]) - ch / 2;
    for (let c = 0; c < xg.length; c++) {
      const px = sx(xg[c]) - cw / 2;
      const t = (G[r][c] - lo) / (hi - lo || 1);
      svg += `<rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" fill="${viridis(t)}" fill-opacity="0.82"/>`;
    }
  }

  // Exact target draws (white hollow circles when showPrior is on)
  if (showPrior && viz.exact_pts) {
    for (const [xx, vv] of viz.exact_pts) {
      svg += `<circle cx="${sx(xx).toFixed(1)}" cy="${sy(vv).toFixed(1)}" r="${compact ? 1.5 : 2.3}" fill="none" stroke="#ffffff" stroke-opacity="0.65" stroke-width="1"/>`;
    }
  }
  // Centered NUTS draws (bright gold/orange dots)
  if (viz.nuts_pts) {
    for (const [xx, vv] of viz.nuts_pts) {
      svg += `<circle cx="${sx(xx).toFixed(1)}" cy="${sy(vv).toFixed(1)}" r="${compact ? 1.8 : 2.8}" fill="#ffdf6b" fill-opacity="0.88" stroke="#0f172a" stroke-width="0.5"/>`;
    }
  }

  if (!compact) {
    svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)">x₁ (gold = centered NUTS draws, white rings = exact target)</text>`;
    svg += `<text x="14" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)" transform="rotate(-90 14 ${(pad.t + H - pad.b) / 2})">v (log-scale)</text>`;
  }
  svg += `</svg>`;
  return svg;
}

function renderCaterpillarPlot(viz, { compact = false } = {}) {
  const W = compact ? 320 : 620;
  const H = compact ? 140 : 310;
  const pad = compact
    ? { l: 24, r: 12, t: 10, b: 14 }
    : { l: 48, r: 22, t: 24, b: 34 };

  const J = viz.schools.length;
  const xMin = -28, xMax = 52;
  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const rowH = (H - pad.t - pad.b) / J;

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}" fill="#fafbfd" stroke="#e2e8f0"/>`;

  // Zero reference line & posterior mean mu line
  svg += `<line x1="${sx(0).toFixed(1)}" y1="${pad.t}" x2="${sx(0).toFixed(1)}" y2="${H - pad.b}" stroke="#cbd5e1" stroke-dasharray="3 3"/>`;
  svg += `<line x1="${sx(viz.mu_mean).toFixed(1)}" y1="${pad.t}" x2="${sx(viz.mu_mean).toFixed(1)}" y2="${H - pad.b}" stroke="#2563eb" stroke-dasharray="4 3" stroke-width="1.3"/>`;

  for (let j = 0; j < J; j++) {
    const yc = pad.t + (j + 0.5) * rowH;
    const yObs = yc - (compact ? 2.5 : 4.5);
    const yPost = yc + (compact ? 2.5 : 4.5);

    // Observed y_j ± sigma_j
    svg += `<line x1="${sx(viz.y[j] - viz.sigma[j]).toFixed(1)}" y1="${yObs.toFixed(1)}" x2="${sx(viz.y[j] + viz.sigma[j]).toFixed(1)}" y2="${yObs.toFixed(1)}" stroke="#94a3b8" stroke-width="1.4"/>`;
    svg += `<circle cx="${sx(viz.y[j]).toFixed(1)}" cy="${yObs.toFixed(1)}" r="${compact ? 2.2 : 3.2}" fill="#fff" stroke="#64748b" stroke-width="1.3"/>`;

    // Posterior theta_j (10-90% CI + mean)
    svg += `<line x1="${sx(viz.post_q10[j]).toFixed(1)}" y1="${yPost.toFixed(1)}" x2="${sx(viz.post_q90[j]).toFixed(1)}" y2="${yPost.toFixed(1)}" stroke="#2563eb" stroke-width="${compact ? 1.8 : 2.6}"/>`;
    svg += `<circle cx="${sx(viz.post_mean[j]).toFixed(1)}" cy="${yPost.toFixed(1)}" r="${compact ? 2.5 : 3.8}" fill="#2563eb"/>`;

    if (!compact) {
      svg += `<text x="${pad.l - 8}" y="${(yc + 4).toFixed(1)}" text-anchor="end" font-size="11" font-weight="600" fill="#334155" font-family="var(--mono)">${esc(viz.schools[j])}</text>`;
    }
  }

  if (!compact) {
    svg += `<g transform="translate(${pad.l + 8}, 14)" font-family="var(--mono)" font-size="10" fill="#334155">
      <circle cx="0" cy="-3" r="3" fill="#fff" stroke="#64748b" stroke-width="1.3"/><text x="8" y="0">observed yⱼ ± σⱼ</text>
      <circle cx="130" cy="-3" r="3.4" fill="#2563eb"/><text x="138" y="0">NUTS θⱼ (80% CI)</text>
      <line x1="266" y1="-3" x2="280" y2="-3" stroke="#2563eb" stroke-dasharray="4 3" stroke-width="1.3"/><text x="285" y="0">E[μ] = ${viz.mu_mean}</text>
    </g>`;
    svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)">Coaching treatment effect (SAT points)</text>`;
  }
  svg += `</svg>`;
  return svg;
}

function renderGPDecompPlot(viz, { showPrior = true, compact = false } = {}) {
  const W = compact ? 320 : 620;
  const H = compact ? 140 : 310;
  const pad = compact
    ? { l: 24, r: 10, t: 10, b: 16 }
    : { l: 48, r: 18, t: 22, b: 36 };

  const xs = viz.t_grid;
  const allY = [...viz.y, ...viz.f_total, ...viz.f_trend, ...viz.f_qp];
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMin = Math.min(...allY) - 0.25, yMax = Math.max(...allY) + 0.25;
  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((y - yMin) / (yMax - yMin || 1)) * (H - pad.t - pad.b);

  const poly = (ys) => ys.map((y, i) => `${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}" fill="#fafbfd" stroke="#e2e8f0"/>`;

  // Observed points
  for (let i = 0; i < viz.t.length; i++) {
    svg += `<circle cx="${sx(viz.t[i]).toFixed(1)}" cy="${sy(viz.y[i]).toFixed(1)}" r="${compact ? 1.6 : 2.5}" fill="#64748b" fill-opacity="0.55"/>`;
  }

  // Component curves: quasi-periodic seasonal (optional toggle) + smooth trend + total GP posterior mean
  if (showPrior) {
    svg += `<polyline fill="none" stroke="#059669" stroke-width="1.4" stroke-opacity="0.7" stroke-dasharray="4 2" points="${poly(viz.f_qp)}"/>`;
  }
  svg += `<polyline fill="none" stroke="#d97706" stroke-width="${compact ? 1.6 : 2.1}" points="${poly(viz.f_trend)}"/>`;
  svg += `<polyline fill="none" stroke="#2563eb" stroke-width="${compact ? 1.8 : 2.3}" points="${poly(viz.f_total)}"/>`;

  if (!compact) {
    svg += `<g transform="translate(${pad.l + 8}, 14)" font-family="var(--mono)" font-size="10" fill="#334155">
      <line x1="0" y1="-3" x2="14" y2="-3" stroke="#2563eb" stroke-width="2.2"/><text x="18" y="0">GP mean (f₁+f₂)</text>
      <line x1="130" y1="-3" x2="144" y2="-3" stroke="#d97706" stroke-width="2.1"/><text x="148" y="0">trend f₁</text>
      ${showPrior ? `<line x1="215" y1="-3" x2="229" y2="-3" stroke="#059669" stroke-dasharray="4 2" stroke-width="1.6"/><text x="233" y="0">quasi-periodic f₂</text>` : ""}
    </g>`;
    svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)">Time (years)</text>`;
    svg += `<text x="14" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)" transform="rotate(-90 14 ${(pad.t + H - pad.b) / 2})">Standardized births</text>`;
  }
  svg += `</svg>`;
  return svg;
}

function renderSlicePlot(slice) {
  if (!slice) return `<p class="bench-note">No log-density slice computed for this model.</p>`;
  const W = 620, H = 295;
  const pad = { l: 56, r: 20, t: 18, b: 38 };
  const xs = slice.x, ys = slice.logp;
  const finiteYs = ys.filter((v) => Number.isFinite(v));
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMax = Math.max(...finiteYs);
  // Clip extreme low tail so modes near the peak remain clearly readable
  const yMinRaw = Math.min(...finiteYs);
  const yMin = Math.max(yMinRaw, yMax - Math.min(Math.max((yMax - yMinRaw), 20), 600));

  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((Math.max(yMin, y) - yMin) / (yMax - yMin || 1)) * (H - pad.t - pad.b);

  const pts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(" ");
  const area = `${sx(xs[0]).toFixed(1)},${(H - pad.b).toFixed(1)} ${pts} ${sx(xs[xs.length - 1]).toFixed(1)},${(H - pad.b).toFixed(1)}`;

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}" fill="#fafbfd" stroke="#e2e8f0"/>`;
  svg += `<polygon points="${area}" fill="#2563eb" fill-opacity="0.11"/>`;
  svg += `<polyline fill="none" stroke="#2563eb" stroke-width="2" points="${pts}"/>`;

  if (slice.truth_x !== null && slice.truth_x !== undefined) {
    const tx = sx(slice.truth_x).toFixed(1);
    svg += `<line x1="${tx}" y1="${pad.t}" x2="${tx}" y2="${H - pad.b}" stroke="#dc2626" stroke-dasharray="4 3" stroke-width="1.5"/>`;
    svg += `<text x="${Number(tx) + 4}" y="${pad.t + 14}" font-size="10" fill="#dc2626" font-family="var(--mono)">truth = ${slice.truth_x}</text>`;
  }

  // Y ticks
  svg += `<text x="${pad.l - 6}" y="${pad.t + 10}" text-anchor="end" font-size="10" fill="#64748b" font-family="var(--mono)">${yMax.toFixed(0)}</text>`;
  svg += `<text x="${pad.l - 6}" y="${H - pad.b}" text-anchor="end" font-size="10" fill="#64748b" font-family="var(--mono)">${yMin.toFixed(0)}</text>`;
  svg += `<text x="${pad.l}" y="${H - pad.b + 14}" font-size="10" fill="#64748b" font-family="var(--mono)">${xMin.toFixed(2)}</text>`;
  svg += `<text x="${W - pad.r}" y="${H - pad.b + 14}" text-anchor="end" font-size="10" fill="#64748b" font-family="var(--mono)">${xMax.toFixed(2)}</text>`;
  svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)">${esc(slice.param)}</text>`;
  svg += `<text x="14" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)" transform="rotate(-90 14 ${(pad.t + H - pad.b) / 2})">constrained log p(θ)</text>`;
  svg += `</svg>`;
  return svg;
}

function renderTracesPlot(benchmarks) {
  const traces = benchmarks?.lp_traces || {};
  const names = Object.keys(traces);
  if (!names.length) return `<p class="bench-note">No log-density traces recorded.</p>`;

  const W = 620, H = 295;
  const pad = { l: 56, r: 20, t: 26, b: 36 };
  let allY = [];
  let maxN = 1;
  for (const k of names) {
    const arr = traces[k].filter((v) => Number.isFinite(v));
    allY.push(...arr);
    maxN = Math.max(maxN, arr.length);
  }
  const yMax = Math.max(...allY);
  const yMin = Math.max(Math.min(...allY), yMax - 300);
  const sx = (i) => pad.l + (i / Math.max(maxN - 1, 1)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((Math.max(yMin, y) - yMin) / (yMax - yMin || 1)) * (H - pad.t - pad.b);

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}" fill="#fafbfd" stroke="#e2e8f0"/>`;

  names.forEach((name, idx) => {
    const color = samplerColor(name, idx);
    const pts = traces[name]
      .map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`)
      .join(" ");
    svg += `<polyline fill="none" stroke="${color}" stroke-width="1.5" stroke-opacity="0.85" points="${pts}"/>`;
    const lx = pad.l + idx * 105;
    svg += `<line x1="${lx}" y1="12" x2="${lx + 14}" y2="12" stroke="${color}" stroke-width="2.2"/>`;
    svg += `<text x="${lx + 18}" y="16" font-size="10" fill="#334155" font-family="var(--mono)">${esc(name)}</text>`;
  });

  svg += `<text x="${pad.l - 6}" y="${pad.t + 10}" text-anchor="end" font-size="10" fill="#64748b" font-family="var(--mono)">${yMax.toFixed(0)}</text>`;
  svg += `<text x="${pad.l - 6}" y="${H - pad.b}" text-anchor="end" font-size="10" fill="#64748b" font-family="var(--mono)">${yMin.toFixed(0)}</text>`;
  svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#475569" font-family="var(--mono)">Post-warmup iteration (first ${maxN} draws)</text>`;
  svg += `</svg>`;
  return svg;
}

// --- Bottom-Left Cleveland Dot-Strip Sampler Comparison (faithful to wireframe!) ---
function renderSamplerDotPlot(benchmarks, logScale) {
  const samplers = (benchmarks?.samplers || []).filter((s) => s.status === "ok");
  if (!samplers.length) {
    return `<p class="bench-note">No completed sampler benchmarks yet.</p>`;
  }

  const metrics = [
    { key: "median_ess", label: "median ESS" },
    { key: "samples_per_sec", label: "samples / sec" },
    { key: "ess_per_sec", label: "ESS / sec" },
  ];

  const W = 580;
  const rowH = 44;
  const topPad = 14;
  const H = topPad + metrics.length * rowH + 14;
  const trackLeft = 22;
  const trackRight = 435;

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;

  metrics.forEach((m, rIdx) => {
    const y = topPad + rIdx * rowH + 18;
    const vals = samplers.map((s) => Number(s[m.key])).filter((v) => Number.isFinite(v) && v > 0);
    const rawMin = Math.min(...vals);
    const rawMax = Math.max(...vals);

    const mapX = (v) => {
      if (rawMax === rawMin) return (trackLeft + trackRight) / 2;
      if (logScale) {
        const lMin = Math.log10(Math.max(rawMin, 1e-4));
        const lMax = Math.log10(Math.max(rawMax, 1e-4));
        const padSpan = Math.max((lMax - lMin) * 0.12, 0.15);
        const lo = lMin - padSpan;
        const hi = lMax + padSpan;
        return trackLeft + ((Math.log10(Math.max(v, 1e-4)) - lo) / (hi - lo)) * (trackRight - trackLeft);
      } else {
        const lo = 0;
        const hi = rawMax * 1.12;
        return trackLeft + ((v - lo) / (hi - lo || 1)) * (trackRight - trackLeft);
      }
    };

    // Dotted horizontal track (just like the wireframe!)
    svg += `<line x1="${trackLeft}" y1="${y}" x2="${trackRight}" y2="${y}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="2.5 3.5"/>`;

    // Min / Max ticks under track
    svg += `<text x="${trackLeft}" y="${y + 16}" font-size="9.5" fill="#94a3b8" font-family="var(--mono)">${rawMin.toFixed(1)}</text>`;
    svg += `<text x="${trackRight}" y="${y + 16}" text-anchor="end" font-size="9.5" fill="#94a3b8" font-family="var(--mono)">${rawMax.toFixed(1)}</text>`;

    // Right-hand metric label (matching wireframe placement)
    svg += `<text x="${trackRight + 14}" y="${y + 4}" font-size="11.5" font-weight="600" fill="#334155" font-family="var(--mono)">${m.label}</text>`;

    // Dots for each sampler
    samplers.forEach((s, sIdx) => {
      const val = Number(s[m.key]);
      if (!Number.isFinite(val)) return;
      const cx = mapX(val);
      const color = samplerColor(s.short_name, sIdx);
      const tip = `<strong>${esc(s.name)}</strong><br/>${m.label}: <b>${val}</b><br/>min ESS: ${s.min_ess} · elapsed: ${s.elapsed_sec}s${s.accept_rate !== undefined ? ` · acc: ${(s.accept_rate * 100).toFixed(0)}%` : ""}`;
      svg += `<circle class="dot-point" cx="${cx.toFixed(1)}" cy="${y}" r="6.5" fill="${color}" fill-opacity="0.88" stroke="#1b2430" stroke-width="1.5" data-tip="${esc(tip)}" style="cursor:pointer"/>`;
    });
  });

  svg += `</svg>`;
  return svg;
}

// --- Gallery Rendering ---
function renderGallery() {
  const models = state.bundle.models;
  const domains = [...new Set(models.map((m) => m.meta.domain))];
  const chipsEl = document.getElementById("filter-chips");
  chipsEl.innerHTML = ["all", ...domains]
    .map(
      (d) =>
        `<button class="chip ${state.activeFilter === d ? "active" : ""}" data-domain="${esc(d)}">${esc(d)}</button>`
    )
    .join("");
  chipsEl.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeFilter = btn.dataset.domain;
      renderGallery();
    });
  });

  const q = state.searchQuery.trim().toLowerCase();
  const filtered = models.filter((m) => {
    if (state.activeFilter !== "all" && m.meta.domain !== state.activeFilter) return false;
    if (!q) return true;
    const hay = [
      m.id,
      m.meta.name,
      m.meta.domain,
      m.meta.description,
      ...(m.meta.pathologies || []),
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });

  const grid = document.getElementById("gallery-grid");
  grid.innerHTML = filtered
    .map((m) => {
      let thumb = "";
      if (m.viz?.kind === "rv_timeseries") thumb = renderRVPlot(m.viz, { showPrior: false, compact: true });
      else if (m.viz?.kind === "bridge_2d") thumb = renderBridgePlot(m.viz, { showPrior: false, compact: true });
      else if (m.viz?.kind === "gabor_2d") thumb = renderGaborPanel(m.viz, { showPrior: false, compact: true });
      else if (m.viz?.kind === "funnel_2d") thumb = renderFunnelPlot(m.viz, { showPrior: false, compact: true });
      else if (m.viz?.kind === "caterpillar") thumb = renderCaterpillarPlot(m.viz, { compact: true });
      else if (m.viz?.kind === "gp_decomp") thumb = renderGPDecompPlot(m.viz, { showPrior: true, compact: true });

      const paths = (m.meta.pathologies || [])
        .slice(0, 3)
        .map((p) => `<span class="pill pill-path">${esc(p)}</span>`)
        .join("");

      return `<div class="model-card" data-id="${esc(m.id)}">
        <div class="card-thumb">${thumb}</div>
        <div class="card-content">
          <div class="badge-row">
            <span class="pill pill-domain">${esc(m.meta.domain)}</span>
            <span class="pill pill-tier">tier ${esc(m.meta.tier)}</span>
            <span class="pill pill-dim">D=${esc(m.dimension)}</span>
          </div>
          <h2 class="card-title">${esc(m.meta.name)}</h2>
          <div class="card-id">${esc(m.id)}</div>
          <p class="card-desc">${esc(m.meta.description || "")}</p>
          <div class="badge-row">${paths}</div>
        </div>
      </div>`;
    })
    .join("");

  grid.querySelectorAll(".model-card").forEach((card) => {
    card.addEventListener("click", () => {
      window.location.hash = `#model/${card.dataset.id}`;
    });
  });
}

// --- 2x2 Detail Inspector Rendering ---
function renderVizQuadrant(m) {
  const stage = document.getElementById("viz-stage");
  const cap = document.getElementById("viz-caption");
  const ctrls = document.getElementById("viz-controls");

  document.querySelectorAll("#viz-tabs .tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === state.vizTab);
  });

  if (state.vizTab === "domain") {
    ctrls.innerHTML = `<label class="toggle-label"><input type="checkbox" id="prior-toggle" ${state.showPrior ? "checked" : ""}/><span>show prior</span></label>`;
    document.getElementById("prior-toggle").addEventListener("change", (e) => {
      state.showPrior = e.target.checked;
      renderVizQuadrant(m);
    });
    if (m.viz?.kind === "rv_timeseries") {
      stage.innerHTML = renderRVPlot(m.viz, { showPrior: state.showPrior });
      cap.textContent = "Observed RV epochs (±σ), true Keplerian orbit, real Wren.nuts posterior draws, and prior predictive draws.";
    } else if (m.viz?.kind === "bridge_2d") {
      stage.innerHTML = renderBridgePlot(m.viz, { showPrior: state.showPrior });
      cap.textContent = "Potential V(x,y) with central repulsive obstacle, NUTS conditioned bridges (gold), and unconditioned Euler-Maruyama prior paths (white dashed).";
    } else if (m.viz?.kind === "gabor_2d") {
      stage.innerHTML = renderGaborPanel(m.viz, { showPrior: state.showPrior });
      cap.textContent = "10×10 observed noisy Gabor texture vs. ground truth, Wren.nuts draws, and a prior predictive draw.";
    } else if (m.viz?.kind === "funnel_2d") {
      stage.innerHTML = renderFunnelPlot(m.viz, { showPrior: state.showPrior });
      cap.textContent = "Exact 2D marginal density of Neal's funnel with centered Wren.nuts draws (gold) vs. exact i.i.d. target draws (white rings) — watch the neck below v = -3.";
    } else if (m.viz?.kind === "caterpillar") {
      ctrls.innerHTML = "";
      stage.innerHTML = renderCaterpillarPlot(m.viz);
      cap.textContent = "Observed school effects (yⱼ ± σⱼ) vs. centered Wren.nuts posterior 80% credible intervals for θⱼ, illustrating partial pooling toward μ.";
    } else if (m.viz?.kind === "gp_decomp") {
      stage.innerHTML = renderGPDecompPlot(m.viz, { showPrior: state.showPrior });
      cap.textContent = "Exact analytical GP posterior decomposition at NUTS median hyperparameters: total mean f₁+f₂ (blue), smooth trend f₁ (amber), and quasi-periodic yearly cycle f₂ (green).";
    } else {
      stage.innerHTML = `<p class="bench-note">No bespoke visualization defined for this model.</p>`;
      cap.textContent = "";
    }
  } else if (state.vizTab === "slice") {
    ctrls.innerHTML = "";
    stage.innerHTML = renderSlicePlot(m.viz?.slice);
    cap.textContent = m.viz?.slice?.caption || "";
  } else if (state.vizTab === "traces") {
    ctrls.innerHTML = "";
    stage.innerHTML = renderTracesPlot(m.benchmarks);
    cap.textContent = "Post-warmup unconstrained log-density trajectories from the smoke benchmark chains.";
  }
}

function renderCodeQuadrant(m) {
  document.querySelectorAll("#code-tabs .tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === state.codeTab);
  });
  const codeEl = document.getElementById("code-block");
  const foot = document.getElementById("code-foot");
  const ghLink = document.getElementById("gh-code-link");

  let src = m.code_wren;
  let lang = "language-julia";
  let fileRel = `models/${m.id}/model.jl`;

  if (state.codeTab === "full") {
    src = m.code_full;
    foot.textContent = `${fileRel} — includes independent Distributions.jl constrained reference_logjoint`;
  } else if (state.codeTab === "meta") {
    src = m.meta_raw;
    lang = "language-json";
    fileRel = `models/${m.id}/meta.json`;
    foot.textContent = `${fileRel} — taxonomy, scaling knobs, verification contract, and citations`;
  } else {
    foot.textContent = `@wren probabilistic program extracted from ${fileRel}`;
  }

  ghLink.href = `${state.bundle.repo_url}/blob/main/${fileRel}`;
  codeEl.className = lang;
  codeEl.textContent = src;
  if (window.hljs) {
    delete codeEl.dataset.highlighted;
    window.hljs.highlightElement(codeEl);
  }
}

function renderBenchQuadrant(m) {
  const legendEl = document.getElementById("sampler-legend");
  const samplers = m.benchmarks?.samplers || [];
  legendEl.innerHTML = samplers
    .map((s, idx) => {
      const col = samplerColor(s.short_name, idx);
      return `<span class="legend-item"><span class="legend-dot" style="background:${col}"></span>${esc(s.short_name)} <span style="color:var(--ink-muted)">(${esc(s.family)})</span></span>`;
    })
    .join("");

  const stage = document.getElementById("dotplot-stage");
  stage.innerHTML = renderSamplerDotPlot(m.benchmarks, state.logScale);
  stage.querySelectorAll(".dot-point").forEach((el) => {
    el.addEventListener("mouseenter", (e) => showTooltip(e, el.dataset.tip));
    el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTooltip);
  });

  document.getElementById("bench-note").textContent = m.benchmarks?.note || "";

  // Similar problems
  const simEl = document.getElementById("similar-list");
  simEl.innerHTML = (m.similar || [])
    .map(
      (s) => `<a class="similar-item" href="#model/${esc(s.id)}">
        <span><strong>${esc(s.name)}</strong> <span class="card-id">(${esc(s.domain)})</span></span>
        <span class="badge-row">${(s.shared_pathologies || []).slice(0, 2).map((p) => `<span class="pill pill-path">${esc(p)}</span>`).join("")}</span>
      </a>`
    )
    .join("");

  // Scaling knobs + Sources
  const srcEl = document.getElementById("sources-list");
  const knobs = m.meta.scaling_knobs || {};
  const knobLines = Object.entries(knobs)
    .map(([k, v]) => `<div><code>${esc(k)}</code>: ${esc(v)}</div>`)
    .join("");
  const citations = (m.meta.sources || [])
    .map((s) => `<div>• ${esc(s.citation)} ${s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">DOI ↗</a>` : ""}</div>`)
    .join("");
  srcEl.innerHTML = knobLines + citations;
}

// --- Bishop / Daft-style Verified SVG DAG Renderer ---
function renderBishopDAG(layout, dagIR) {
  const W = layout.width || 560;
  const H = layout.height || 320;
  const R_CIRCLE = 19;
  const R_CONST = 4.2;

  const irNodeMap = {};
  for (const n of dagIR?.nodes || []) irNodeMap[n.id] = n;
  const nodeMap = {};
  for (const n of layout.nodes || []) nodeMap[n.id] = n;

  const radiusOf = (n) => (n.kind === "constant" ? R_CONST : R_CIRCLE);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg" style="max-width:100%;height:auto;font-family:Georgia,'Times New Roman',serif;">`;
  svg += `<defs>
    <marker id="bishop-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1e293b"/>
    </marker>
    <marker id="bishop-arrow-muted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#64748b"/>
    </marker>
  </defs>`;

  // 1. Plates (rounded rectangles with bottom-right Bishop cardinality label)
  for (const p of layout.plates || []) {
    svg += `<rect x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" rx="10" ry="10" fill="#f8fafc" fill-opacity="0.7" stroke="#475569" stroke-width="1.3"/>`;
    svg += `<text x="${p.x + p.w - 10}" y="${p.y + p.h - 9}" text-anchor="end" font-size="12" font-style="italic" fill="#334155">${esc(p.label)}</text>`;
  }

  // 2. Subtle annotations
  for (const a of layout.annotations || []) {
    svg += `<text x="${a.x}" y="${a.y}" text-anchor="middle" font-size="11" font-family="var(--sans)" fill="#64748b">${esc(a.text)}</text>`;
  }

  // 3. Edges (clipped accurately to circle/dot radii)
  for (const e of layout.edges || []) {
    const u = nodeMap[e.from];
    const v = nodeMap[e.to];
    if (!u || !v) continue;
    const dx = v.x - u.x;
    const dy = v.y - u.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist;
    const uy = dy / dist;
    const r1 = radiusOf(u) + (u.kind === "constant" ? 2.5 : 1.5);
    const r2 = radiusOf(v) + 4.5;
    const x1 = u.x + ux * r1;
    const y1 = u.y + uy * r1;
    const x2 = v.x - ux * r2;
    const y2 = v.y - uy * r2;
    const isDashed = Boolean(e.dashed);
    const stroke = isDashed ? "#64748b" : "#1e293b";
    const marker = isDashed ? "url(#bishop-arrow-muted)" : "url(#bishop-arrow)";
    const dashAttr = isDashed ? `stroke-dasharray="4.5 3.5"` : "";
    svg += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="1.35" ${dashAttr} marker-end="${marker}"/>`;
  }

  // 4. Ellipses for unrolled Markov chains (drawn with white halo over dashed edges)
  for (const el of layout.ellipses || []) {
    svg += `<circle cx="${el.x}" cy="${el.y}" r="13" fill="#fcfcfd"/>`;
    svg += `<text x="${el.x}" y="${el.y + 5}" text-anchor="middle" font-size="18" fill="#475569">${esc(el.label || "⋯")}</text>`;
  }

  // 5. Nodes (Bishop conventions + hover tooltip wired to Wren IR)
  for (const n of layout.nodes || []) {
    const ir = irNodeMap[n.ir_id];
    const sp = dagIR?.stochastic_parents?.[n.ir_id];
    const tip = [
      `<strong>${esc(n.id)}</strong> <span style="opacity:.75">(${esc(n.kind)})</span>`,
      `IR symbol: <code>${esc(n.ir_id)}</code>`,
      ir?.expr ? `IR expr: <code>${esc(ir.expr)}</code>` : "",
      sp ? `Latent parents: ${sp.length ? esc(sp.join(", ")) : "(root)"}` : "",
    ]
      .filter(Boolean)
      .join("<br/>");

    const labelMarkup = n.sub
      ? `${esc(n.label)}<tspan dy="4" font-size="10">${esc(n.sub)}</tspan>`
      : esc(n.label);
    const baseFontSize = (n.label || "").length > 3 ? 11 : 14.5;

    svg += `<g class="bishop-node" data-tip="${esc(tip)}" style="cursor:pointer">`;
    if (n.kind === "constant") {
      svg += `<circle cx="${n.x}" cy="${n.y}" r="${R_CONST}" fill="#1e293b"/>`;
      svg += `<text x="${n.x}" y="${n.y - 10}" text-anchor="middle" font-size="13" font-style="italic" fill="#1e293b">${labelMarkup}</text>`;
    } else if (n.kind === "observed") {
      svg += `<circle cx="${n.x}" cy="${n.y}" r="${R_CIRCLE}" fill="#cbd5e1" stroke="#1e293b" stroke-width="1.65"/>`;
      svg += `<text x="${n.x}" y="${n.y + 5}" text-anchor="middle" font-size="${baseFontSize}" font-style="italic" fill="#0f172a">${labelMarkup}</text>`;
    } else if (n.kind === "deterministic") {
      svg += `<circle cx="${n.x}" cy="${n.y}" r="${R_CIRCLE}" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>`;
      svg += `<circle cx="${n.x}" cy="${n.y}" r="${R_CIRCLE - 3.6}" fill="none" stroke="#1e293b" stroke-width="1.1"/>`;
      svg += `<text x="${n.x}" y="${n.y + 5}" text-anchor="middle" font-size="${baseFontSize}" font-style="italic" fill="#0f172a">${labelMarkup}</text>`;
    } else {
      // latent (hollow white circle)
      svg += `<circle cx="${n.x}" cy="${n.y}" r="${R_CIRCLE}" fill="#ffffff" stroke="#1e293b" stroke-width="1.65"/>`;
      svg += `<text x="${n.x}" y="${n.y + 5}" text-anchor="middle" font-size="${baseFontSize}" font-style="italic" fill="#0f172a">${labelMarkup}</text>`;
    }
    svg += `</g>`;
  }

  // Mini Bishop key in bottom-left
  svg += `<g transform="translate(14, ${H - 12})" font-family="var(--mono)" font-size="9" fill="#64748b">
    <circle cx="5" cy="-3" r="4.5" fill="#fff" stroke="#1e293b" stroke-width="1.2"/><text x="13" y="0">latent</text>
    <circle cx="58" cy="-3" r="4.5" fill="#cbd5e1" stroke="#1e293b" stroke-width="1.2"/><text x="66" y="0">observed</text>
    <circle cx="122" cy="-3" r="4.5" fill="#fff" stroke="#1e293b" stroke-width="1.1"/><circle cx="122" cy="-3" r="2.6" fill="none" stroke="#1e293b" stroke-width="0.9"/><text x="130" y="0">det.</text>
    <circle cx="163" cy="-3" r="2.6" fill="#1e293b"/><text x="170" y="0">fixed</text>
  </g>`;

  svg += `</svg>`;
  return svg;
}

let mermaidRenderCounter = 0;
async function renderDagQuadrant(m) {
  // Default to Raw IR if a model doesn't have a dag_layout.json yet
  if (state.dagTab === "bishop" && !m.dag_layout) {
    state.dagTab = "mermaid";
  }
  document.querySelectorAll("#dag-tabs .tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === state.dagTab);
  });
  const stage = document.getElementById("dag-stage");
  const foot = document.getElementById("dag-foot");
  const zoomCtrls = document.getElementById("dag-zoom-controls");

  if (state.dagTab === "bishop" && m.dag_layout) {
    zoomCtrls.classList.remove("hidden");
    stage.innerHTML = `<div class="dag-canvas" id="dag-canvas" style="transform:scale(${state.dagZoom})">${renderBishopDAG(m.dag_layout, m.dag)}</div>`;
    stage.querySelectorAll(".bishop-node").forEach((el) => {
      el.addEventListener("mouseenter", (e) => showTooltip(e, el.dataset.tip));
      el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTooltip);
    });
    foot.innerHTML = `<span class="pill pill-tier" style="margin-right:6px">✓ IR-verified</span> Bishop layout proven equivalent to Wren IR (Pa_layout = Pa_IR). Hover any node for IR details.`;
  } else if (state.dagTab === "mermaid") {
    zoomCtrls.classList.remove("hidden");
    const nNodes = m.dag?.nodes?.length ?? 0;
    const nEdges = m.dag?.edges?.length ?? 0;
    const nPlates = m.dag?.plates?.length ?? 0;
    foot.textContent = `Raw Wren IR (model.stmts): ${nNodes} nodes, ${nEdges} edges, ${nPlates} plate(s).`;

    if (window.mermaid) {
      mermaidRenderCounter += 1;
      try {
        const { svg } = await window.mermaid.render(`dag_svg_${mermaidRenderCounter}`, m.dag_mmd);
        stage.innerHTML = `<div class="dag-canvas" id="dag-canvas" style="transform:scale(${state.dagZoom})">${svg}</div>`;
      } catch (err) {
        stage.innerHTML = `<pre style="font-size:0.75rem">${esc(m.dag_mmd)}</pre>`;
      }
    } else {
      stage.innerHTML = `<pre style="font-size:0.75rem">${esc(m.dag_mmd)}</pre>`;
    }
  } else {
    zoomCtrls.classList.add("hidden");
    const sp = m.dag?.stochastic_parents || {};
    const rows = Object.entries(sp)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(
        ([node, parents]) =>
          `<tr><td><strong>${esc(node)}</strong></td><td>${parents.length ? parents.map((p) => `<span class="pill pill-muted">${esc(p)}</span>`).join(" ") : "<span style='color:var(--ink-muted)'>(root)</span>"}</td></tr>`
      )
      .join("");
    stage.innerHTML = `<table class="parents-table"><thead><tr><th>Stochastic / Observed Node</th><th>Collapsed Latent Parents</th></tr></thead><tbody>${rows}</tbody></table>`;
    foot.textContent = "Deterministic intermediates collapsed — directly usable for Gibbs / PDMP / factor-graph samplers.";
  }
}

function renderDetail(modelId) {
  const m = state.bundle.models.find((x) => x.id === modelId) || state.bundle.models[0];
  state.currentModel = m;
  state.dagZoom = 1.0;
  document.getElementById("dag-zoom-reset").textContent = "100%";

  document.getElementById("gallery-view").classList.add("hidden");
  document.getElementById("detail-view").classList.remove("hidden");
  const jump = document.getElementById("model-jump");
  jump.classList.remove("hidden");
  jump.value = m.id;

  document.getElementById("detail-title").textContent = m.meta.name;
  document.getElementById("detail-desc").textContent = m.meta.description || "";
  document.getElementById("detail-badges").innerHTML = [
    `<span class="pill pill-domain">${esc(m.meta.domain)}</span>`,
    `<span class="pill pill-tier">tier ${esc(m.meta.tier)}</span>`,
    `<span class="pill pill-dim">D=${esc(m.dimension)}</span>`,
    ...(m.meta.pathologies || []).map((p) => `<span class="pill pill-path">${esc(p)}</span>`),
  ].join("");

  renderVizQuadrant(m);
  renderCodeQuadrant(m);
  renderBenchQuadrant(m);
  renderDagQuadrant(m);
}

function route() {
  const hash = window.location.hash || "#/";
  const match = hash.match(/^#model\/([^/]+)/);
  if (match) {
    renderDetail(decodeURIComponent(match[1]));
  } else {
    state.currentModel = null;
    document.getElementById("detail-view").classList.add("hidden");
    document.getElementById("gallery-view").classList.remove("hidden");
    document.getElementById("model-jump").classList.add("hidden");
    renderGallery();
  }
}

function wireEvents() {
  document.getElementById("search-input").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderGallery();
  });

  document.getElementById("model-jump").addEventListener("change", (e) => {
    window.location.hash = `#model/${e.target.value}`;
  });

  document.querySelectorAll("#viz-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.vizTab = btn.dataset.tab;
      if (state.currentModel) renderVizQuadrant(state.currentModel);
    });
  });

  document.querySelectorAll("#code-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.codeTab = btn.dataset.tab;
      if (state.currentModel) renderCodeQuadrant(state.currentModel);
    });
  });

  document.getElementById("copy-code-btn").addEventListener("click", async () => {
    const text = document.getElementById("code-block").textContent;
    try {
      await navigator.clipboard.writeText(text);
      const btn = document.getElementById("copy-code-btn");
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = "Copy"), 1200);
    } catch {}
  });

  document.getElementById("log-scale-toggle").addEventListener("change", (e) => {
    state.logScale = e.target.checked;
    if (state.currentModel) renderBenchQuadrant(state.currentModel);
  });

  document.querySelectorAll("#dag-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dagTab = btn.dataset.tab;
      if (state.currentModel) renderDagQuadrant(state.currentModel);
    });
  });

  const applyZoom = () => {
    document.getElementById("dag-zoom-reset").textContent = `${Math.round(state.dagZoom * 100)}%`;
    const c = document.getElementById("dag-canvas");
    if (c) c.style.transform = `scale(${state.dagZoom})`;
  };
  document.getElementById("dag-zoom-in").addEventListener("click", () => {
    state.dagZoom = Math.min(2.2, +(state.dagZoom + 0.15).toFixed(2));
    applyZoom();
  });
  document.getElementById("dag-zoom-out").addEventListener("click", () => {
    state.dagZoom = Math.max(0.45, +(state.dagZoom - 0.15).toFixed(2));
    applyZoom();
  });
  document.getElementById("dag-zoom-reset").addEventListener("click", () => {
    state.dagZoom = 1.0;
    applyZoom();
  });

  window.addEventListener("hashchange", route);
}

async function init() {
  if (window.mermaid) {
    window.mermaid.initialize({ startOnLoad: false, theme: "neutral", securityLevel: "loose" });
  }

  let bundle = window.__DENSITY_PILE_DATA__;
  if (!bundle) {
    const resp = await fetch("data.json");
    bundle = await resp.json();
  }
  state.bundle = bundle;

  document.getElementById("wren-badge").textContent = `Wren v${bundle.wren_version}`;
  if (bundle.repo_url) {
    document.getElementById("repo-link").href = bundle.repo_url;
  }

  const jump = document.getElementById("model-jump");
  jump.innerHTML = bundle.models
    .map((m) => `<option value="${esc(m.id)}">${esc(m.id)} (D=${m.dimension})</option>`)
    .join("");

  wireEvents();
  route();
}

init();
