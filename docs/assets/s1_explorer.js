/* Session 1 · Part C: interactive explorers for ensemble learning (no Python needed).
   window.S1_RESULTS (numbers, curves and a data slice from the executed notebooks) is written into the page by scripts/s1_page.py. */
(function () {
  "use strict";
  const CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
  const BASE = { margin: { l: 60, r: 20, t: 45, b: 50 }, font: { family: "Segoe UI, system-ui, sans-serif", size: 12 },
    paper_bgcolor: "#fff", plot_bgcolor: "#fff", hovermode: "closest" };
  const C = { navy: "#0F1D26", lime: "#8DB32A", blue: "#1F5C8B", rust: "#C0632B", teal: "#1F7A6E", grey: "#8a979e", red: "#B03A2E", purple: "#6A4C93", gold: "#D4A017" };
  const TOPO_COL = { W: C.blue, HT: C.rust, E: C.teal, LO: C.purple };
  const TOPO_NAME = { W: "west slope (W)", HT: "hilltop (HT)", E: "east slope (E)", LO: "low area (LO)" };
  const $ = id => document.getElementById(id);
  const R = () => window.S1_RESULTS || {};
  const mean = a => a.reduce((s, x) => s + x, 0) / a.length;

  // ---------------------------------------------------------------- helpers
  function mulberry32(a) {
    return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }
  function gauss(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
  function qnorm(p) {            // inverse standard-normal CDF (Acklam's rational approximation, |error| < 1.2e-9)
    const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    const pl = 0.02425;
    if (p < pl) { const q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    if (p > 1 - pl) { const q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    const q = p - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  function majorityExact(n, p) {  // P(more than half of n independent voters are right), n odd
    let pmf = Math.pow(1 - p, n), s = 0;
    for (let k = 0; k <= n; k++) { if (k > n / 2) s += pmf; pmf = pmf * (n - k) / (k + 1) * p / (1 - p); }
    return s;
  }
  function quadfit(x, y) {         // least-squares y = a0 + a1 x + a2 x^2 (x scaled by 100 for conditioning)
    const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], T = [0, 0, 0];
    x.forEach((xi, i) => { const u = xi / 100, v = [1, u, u * u]; for (let r = 0; r < 3; r++) { T[r] += v[r] * y[i]; for (let c = 0; c < 3; c++) S[r][c] += v[r] * v[c]; } });
    for (let col = 0; col < 3; col++) {          // Gaussian elimination with partial pivoting
      let piv = col; for (let r = col + 1; r < 3; r++) if (Math.abs(S[r][col]) > Math.abs(S[piv][col])) piv = r;
      [S[col], S[piv]] = [S[piv], S[col]]; [T[col], T[piv]] = [T[piv], T[col]];
      for (let r = col + 1; r < 3; r++) { const f = S[r][col] / S[col][col]; for (let c = col; c < 3; c++) S[r][c] -= f * S[col][c]; T[r] -= f * T[col]; }
    }
    const b = [0, 0, 0];
    for (let r = 2; r >= 0; r--) { let s = T[r]; for (let c = r + 1; c < 3; c++) s -= S[r][c] * b[c]; b[r] = s / S[r][r]; }
    return [b[0], b[1] / 100, b[2] / 10000];
  }

  // ---------------------------------------------------------------- C1 wisdom of crowds
  const NMAX = 51, TRIALS = 4000;
  let G = null, EPS = null;
  function c1prep() {
    const rng = mulberry32(20261208);
    G = new Float64Array(TRIALS); EPS = new Float64Array(TRIALS * NMAX);
    for (let t = 0; t < TRIALS; t++) { G[t] = gauss(rng); for (let i = 0; i < NMAX; i++) EPS[t * NMAX + i] = gauss(rng); }
  }
  function c1sim(p, rho, nSel) {   // Monte-Carlo: member i right if sqrt(rho)*g + sqrt(1-rho)*e_i < qnorm(p)
    const thr = qnorm(p), a = Math.sqrt(rho), b = Math.sqrt(1 - rho);
    const maj = new Float64Array(NMAX), hist = new Array(nSel + 1).fill(0);
    for (let t = 0; t < TRIALS; t++) {
      let c = 0; const ag = a * G[t];
      for (let i = 0; i < NMAX; i++) {
        if (ag + b * EPS[t * NMAX + i] < thr) c++;
        if (i % 2 === 0 && c > (i + 1) / 2) maj[i]++;
        if (i + 1 === nSel) hist[c]++;
      }
    }
    const ns = [], acc = [];
    for (let i = 0; i < NMAX; i += 2) { ns.push(i + 1); acc.push(maj[i] / TRIALS); }
    return { ns, acc, hist: hist.map(h => h / TRIALS) };
  }
  function c1() {
    const n = +$("c1-n").value, p = +$("c1-p").value, rho = +$("c1-rho").value;
    $("c1-n-val").textContent = n; $("c1-p-val").textContent = (100 * p).toFixed(0) + " %"; $("c1-rho-val").textContent = rho.toFixed(2);
    const sim = c1sim(p, rho, n), exact = sim.ns.map(k => majorityExact(k, p));
    const here = sim.acc[sim.ns.indexOf(n)];
    Plotly.react("c1", [
      { x: sim.ns, y: exact.map(v => 100 * v), mode: "lines", name: "independent models (ρ = 0, exact)", line: { color: C.grey, dash: "dot", width: 2 } },
      { x: sim.ns, y: sim.acc.map(v => 100 * v), mode: "lines+markers", name: `your models (ρ = ${rho.toFixed(2)}, simulated)`, line: { color: C.rust, width: 3 }, marker: { size: 5 } },
      { x: [1, NMAX], y: [100 * p, 100 * p], mode: "lines", name: "one model alone", line: { color: C.navy, width: 1.5 } },
      { x: [n], y: [100 * here], mode: "markers", name: `${n} models`, marker: { size: 14, color: C.lime, line: { color: C.navy, width: 1 } } },
    ], { ...BASE, title: { text: "Majority vote accuracy vs number of models" }, xaxis: { title: { text: "number of models (odd)" } }, yaxis: { title: { text: "majority right (%)" }, range: [Math.min(45, 100 * p - 5), 100.5] },
      legend: { orientation: "h", y: -0.22 } }, CFG);
    const half = Math.floor(n / 2);
    Plotly.react("c1b", [{ x: sim.hist.map((_, k) => k), y: sim.hist.map(v => 100 * v), type: "bar",
      marker: { color: sim.hist.map((_, k) => k > half ? C.teal : C.red) }, hovertemplate: "%{x} of " + n + " right: %{y:.1f} % of cases<extra></extra>" }],
      { ...BASE, title: { text: `How many of the ${n} models are right on a case` }, xaxis: { title: { text: "models right (green: majority right)" } }, yaxis: { title: { text: "% of cases" } }, bargap: 0.08, showlegend: false }, CFG);
    const k1 = R().k1 || {};
    $("c1-stats").innerHTML = `<b>${n} models</b>, each right ${(100 * p).toFixed(0)} % of the time, similarity ρ = ${rho.toFixed(2)}: the majority is right on <b>${(100 * here).toFixed(1)} %</b> of cases ` +
      `(if the models were independent: ${(100 * majorityExact(n, p)).toFixed(1)} %). Raise ρ and the gain shrinks; set p below 50 % and the vote makes things worse. ` +
      `<br>Real example (Notebook 1): 30 bootstrap trees score ${k1.boot_min}-${k1.boot_max} % alone; their majority vote scores <b>${k1.vote30_acc} %</b>.`;
    return { here, exact: majorityExact(n, p) };
  }

  // ---------------------------------------------------------------- C2 bagging variance
  function c2() {
    const rho = +$("c2-rho").value, B = +$("c2-b").value;
    $("c2-rho-val").textContent = rho.toFixed(2); $("c2-b-val").textContent = B;
    const Bs = Array.from({ length: 200 }, (_, i) => i + 1), v = b => rho + (1 - rho) / b;
    Plotly.react("c2", [
      { x: Bs, y: Bs.map(b => 100 * v(b)), mode: "lines", name: `ρ = ${rho.toFixed(2)}`, line: { color: C.blue, width: 3 } },
      { x: Bs, y: Bs.map(b => 100 / b), mode: "lines", name: "ρ = 0 (independent)", line: { color: C.grey, dash: "dot" } },
      { x: [1, 200], y: [100 * rho, 100 * rho], mode: "lines", name: "floor ρσ²", line: { color: C.red, dash: "dash", width: 1.5 } },
      { x: [B], y: [100 * v(B)], mode: "markers", name: `B = ${B}`, marker: { size: 13, color: C.lime, line: { color: C.navy, width: 1 } } },
    ], { ...BASE, title: { text: "Variance of an average of B models" }, xaxis: { title: { text: "number of models averaged, B" }, type: "log" },
      yaxis: { title: { text: "variance, % of one model's σ²" }, range: [0, 102] }, legend: { orientation: "h", y: -0.25 } }, CFG);
    const T = R().trees || {}, k1 = R().k1 || {};
    const cols = { "Random forest": C.blue, "Extra-Trees": C.teal, "HistGB (rounds)": C.rust };
    const traces = Object.keys(T).map(name => {
      const xs = Object.keys(T[name]).map(Number).sort((a, b) => a - b);
      return { x: xs, y: xs.map(x => T[name][x]), mode: "lines+markers", name, line: { color: cols[name] || C.navy, width: 2.5 }, marker: { size: 5 } };
    });
    traces.push({ x: [1, 200], y: [k1.deep_test_acc, k1.deep_test_acc], mode: "lines", name: "one deep tree", line: { color: C.grey, dash: "dash" } });
    Plotly.react("c2b", traces, { ...BASE, title: { text: "Real data (Notebook 1): test accuracy vs number of trees" }, xaxis: { title: { text: "number of trees (boosting: rounds)" }, type: "log" },
      yaxis: { title: { text: "test accuracy (%)" } }, legend: { orientation: "h", y: -0.25 } }, CFG);
    $("c2-stats").innerHTML = `With trees correlated at ρ = ${rho.toFixed(2)}, averaging ${B} of them leaves <b>${(100 * v(B)).toFixed(1)} %</b> of one tree's variance: ` +
      `${(100 * rho).toFixed(1)} % from the shared part ρσ² (which no number of trees removes) + ${(100 * (1 - rho) / B).toFixed(1)} % from (1 − ρ)σ²/B. ` +
      `That is why a random forest decorrelates its trees (lower ρ) and why accuracy flattens after a few dozen trees (right panel).`;
    return v(B);
  }

  // ---------------------------------------------------------------- C3 boosting builder with stumps
  let c3d = null, c3cache = null;
  const C3MAX = 100;
  function c3data() {
    const pts = (R().slice || []).slice().sort((a, b) => a[0] - b[0]);
    c3d = { x: pts.map(p => p[0]), y: pts.map(p => p[1]) };
  }
  function fitStump(x, r) {        // best single split of sorted x for residuals r (squared error); x sorted ascending
    const n = x.length; let sl = 0, best = null; const st = r.reduce((s, v) => s + v, 0), qt = r.reduce((s, v) => s + v * v, 0); let ql = 0;
    for (let k = 0; k < n - 1; k++) {
      sl += r[k]; ql += r[k] * r[k];
      if (x[k] === x[k + 1]) continue;
      const nl = k + 1, nr = n - nl, sse = (ql - sl * sl / nl) + ((qt - ql) - (st - sl) * (st - sl) / nr);
      if (!best || sse < best.sse - 1e-9) best = { sse, t: (x[k] + x[k + 1]) / 2, vl: sl / nl, vr: (st - sl) / nr };
    }
    return best;
  }
  function c3prep() {
    const eta = +$("c3-eta").value, { x, y } = c3d, n = x.length;
    const F = new Array(n).fill(mean(y)), fits = [F.slice()], stumps = [], rmse = [Math.sqrt(mean(y.map((v, i) => (v - F[i]) ** 2)))];
    for (let m = 1; m <= C3MAX + 1; m++) {
      const r = y.map((v, i) => v - F[i]), s = fitStump(x, r); stumps.push(s);
      if (m > C3MAX) break;
      for (let i = 0; i < n; i++) F[i] += eta * (x[i] <= s.t ? s.vl : s.vr);
      fits.push(F.slice()); rmse.push(Math.sqrt(mean(y.map((v, i) => (v - F[i]) ** 2))));
    }
    c3cache = { eta, fits, stumps, rmse };
  }
  function c3() {
    const m = +$("c3-m").value, { x, y } = c3d, { eta, fits, stumps, rmse } = c3cache, F = fits[m], s = stumps[m];
    $("c3-m-val").textContent = m;
    const r = y.map((v, i) => v - F[i]), xmin = x[0], xmax = x[x.length - 1];
    Plotly.react("c3", [
      { x, y, mode: "markers", type: "scatter", name: "points (2001)", marker: { size: 4, color: C.grey, opacity: 0.6 } },
      { x, y: F, mode: "lines", name: `model after ${m} stumps`, line: { color: C.rust, width: 3, shape: "hv" } },
    ], { ...BASE, title: { text: `Yield vs soil brightness: model after ${m} stumps (η = ${eta})` }, xaxis: { title: { text: "soil brightness value bv" } }, yaxis: { title: { text: "yield (q/ha)" } },
      legend: { orientation: "h", y: -0.22 } }, CFG);
    Plotly.react("c3b", [
      { x, y: r, mode: "markers", type: "scatter", name: "residuals y − F", marker: { size: 4, color: C.blue, opacity: 0.5 } },
      { x: [xmin, s.t, s.t, xmax], y: [s.vl, s.vl, s.vr, s.vr], mode: "lines", name: `next stump: bv ≤ ${s.t.toFixed(1)}?`, line: { color: C.navy, width: 3 } },
    ], { ...BASE, title: { text: "What is still wrong, and the next stump fitted to it" }, xaxis: { title: { text: "soil brightness value bv" } }, yaxis: { title: { text: "residual (q/ha)" } },
      legend: { orientation: "h", y: -0.22 } }, CFG);
    Plotly.react("c3c", [{ x: rmse.map((_, i) => i), y: rmse, mode: "lines", line: { color: C.navy }, name: "training RMSE" },
      { x: [m], y: [rmse[m]], mode: "markers", marker: { size: 11, color: C.lime }, name: "now" }],
      { ...BASE, title: { text: "Training error after each stump" }, xaxis: { title: { text: "number of stumps" } }, yaxis: { title: { text: "RMSE (q/ha)" } }, showlegend: false, margin: { l: 60, r: 20, t: 40, b: 45 } }, CFG);
    $("c3-stats").innerHTML = `${m} stumps · training RMSE <b>${rmse[m].toFixed(2)} q/ha</b> (start ${rmse[0].toFixed(2)} q/ha = spread around the mean). ` +
      `The next stump splits at bv ≤ ${s.t.toFixed(1)} and would move the model by η × (${s.vl.toFixed(2)} | ${s.vr.toFixed(2)}) q/ha. ` +
      `With η = 1 the first stump does most of the work at once; with η = 0.1 the model creeps up on the pattern and needs many more stumps.`;
    return rmse;
  }
  let c3timer = null;
  function c3play() {
    const b = $("c3-play"), sl = $("c3-m");
    if (c3timer) { clearInterval(c3timer); c3timer = null; b.textContent = "⏵ Play"; return; }
    if (+sl.value >= C3MAX) sl.value = 0;
    b.textContent = "⏸ Pause";
    c3timer = setInterval(() => { const v = +sl.value + 1; if (v > C3MAX) { clearInterval(c3timer); c3timer = null; b.textContent = "⏵ Play"; return; } sl.value = v; c3(); }, 160);
  }

  // ---------------------------------------------------------------- C4 EONR explorer
  const N_FINE = Array.from({ length: 251 }, (_, i) => i * 0.5);
  function eonr(grid, curve, ratio, tol) {
    const [a0, a1, a2] = quadfit(grid, curve);
    const fit = N_FINE.map(n => a0 + a1 * n + a2 * n * n), net = fit.map((f, i) => 100 * (f - fit[0]) - ratio * N_FINE[i]);
    let i = 0; net.forEach((v, k) => { if (v > net[i]) i = k; });
    const near = N_FINE.filter((n, k) => net[k] >= net[i] - tol);
    return { EONR: N_FINE[i], fit, net, yieldEONR: fit[i], netMax: net[i], lo: Math.min(...near), hi: Math.max(...near), coef: [a0, a1, a2] };
  }
  function c4() {
    const E = R().eonr; if (!E) return null;
    const model = $("c4-model").value, ratio = +$("c4-r").value;
    $("c4-r-val").textContent = ratio.toFixed(1);
    const res = {}, tr1 = [], tr2 = [];
    E.topos.forEach(t => {
      const c = E.curves[model][t], e = eonr(E.grid, c, ratio, E.tol); res[t] = e;
      tr1.push({ x: E.grid, y: c, mode: "markers", name: `${t} model curve`, legendgroup: t, showlegend: false, marker: { size: 5, color: TOPO_COL[t], opacity: 0.6 } });
      tr1.push({ x: N_FINE, y: e.fit, mode: "lines", name: TOPO_NAME[t], legendgroup: t, line: { color: TOPO_COL[t], width: 2.5 } });
      tr1.push({ x: [e.EONR], y: [e.yieldEONR], mode: "markers", legendgroup: t, showlegend: false, marker: { size: 12, symbol: "diamond", color: TOPO_COL[t], line: { color: C.navy, width: 1 } },
        hovertemplate: `${t}: EONR %{x} kg N/ha<extra></extra>` });
      tr2.push({ x: N_FINE, y: e.net, mode: "lines", name: TOPO_NAME[t], line: { color: TOPO_COL[t], width: 2.5 } });
      tr2.push({ x: [e.lo, e.hi], y: [e.netMax - E.tol, e.netMax - E.tol], mode: "lines", showlegend: false, line: { color: TOPO_COL[t], width: 7 }, opacity: 0.35,
        hovertemplate: `${t}: near-optimal ${e.lo}-${e.hi} kg N/ha<extra></extra>` });
      tr2.push({ x: [e.EONR], y: [e.netMax], mode: "markers", showlegend: false, marker: { size: 12, symbol: "diamond", color: TOPO_COL[t], line: { color: C.navy, width: 1 } } });
    });
    Plotly.react("c4", tr1, { ...BASE, title: { text: `N response: ${model} (dots) + quadratic` }, xaxis: { title: { text: "N rate (kg N/ha)" } }, yaxis: { title: { text: "predicted yield (q/ha)" } },
      legend: { orientation: "h", y: -0.22 } }, CFG);
    Plotly.react("c4b", tr2.concat([{ x: [0, 125], y: [0, 0], mode: "lines", showlegend: false, line: { color: C.navy, width: 1 } }]),
      { ...BASE, title: { text: `Net return at price ratio r = ${ratio.toFixed(1)} (bars: near-optimal range)` }, xaxis: { title: { text: "N rate (kg N/ha)" } },
        yaxis: { title: { text: "net return (kg grain/ha)" } }, legend: { orientation: "h", y: -0.22 } }, CFG);
    // uniform rate vs variable rate
    const field = E.grid.map((_, i) => E.topos.reduce((s, t) => s + E.share[t] * E.curves[model][t][i], 0));
    const uni = eonr(E.grid, field, ratio, E.tol);
    const netAt = (t, n) => { const [, a1, a2] = res[t].coef; return 100 * (a1 * n + a2 * n * n) - ratio * n; };
    const varNet = E.topos.reduce((s, t) => s + E.share[t] * res[t].netMax, 0), uniNet = E.topos.reduce((s, t) => s + E.share[t] * netAt(t, uni.EONR), 0);
    $("c4-table").innerHTML = `<table class="plain"><thead><tr><th>Landscape</th><th>EONR (kg N/ha)</th><th>Near-optimal range</th><th>Yield at EONR (q/ha)</th><th>Net gain (kg grain/ha)</th></tr></thead><tbody>` +
      E.topos.map(t => `<tr><td>${TOPO_NAME[t]}</td><td><b>${res[t].EONR.toFixed(1)}</b></td><td>${res[t].lo.toFixed(0)}-${res[t].hi.toFixed(0)}</td><td>${res[t].yieldEONR.toFixed(1)}</td><td>${res[t].netMax.toFixed(0)}</td></tr>`).join("") +
      `<tr><td><i>one uniform rate</i></td><td><b>${uni.EONR.toFixed(1)}</b></td><td>${uni.lo.toFixed(0)}-${uni.hi.toFixed(0)}</td><td></td><td>${uniNet.toFixed(0)}</td></tr></tbody></table>`;
    $("c4-stats").innerHTML = `At r = ${ratio.toFixed(1)} kg grain per kg N, variable-rate N by landscape position returns <b>${(varNet - uniNet).toFixed(0)} kg grain/ha</b> more than the best uniform rate ` +
      `(field average). Near-optimal = within ${E.tol} kg grain/ha of the best. The price ratio is an assumption: enter your own prices (price of 1 kg N ÷ price of 1 kg grain). ` +
      `Subsidised fertiliser means a small r, which pushes every EONR towards the top of the tested range.`;
    return res;
  }
  function c4price() {
    const pn = +$("c4-pn").value, pg = +$("c4-pg").value;
    if (pn > 0 && pg > 0) { const r = Math.min(20, Math.max(0, Math.round(2 * pn / pg) / 2)); $("c4-r").value = r; $("c4-calc").textContent = `r = ${(pn / pg).toFixed(2)} → slider ${r}`; c4(); }
  }

  // ---------------------------------------------------------------- init + self-test
  function init() {
    if (!$("c1")) return;
    c1prep(); c3data();
    ["c1-n", "c1-p", "c1-rho"].forEach(id => $(id).addEventListener("input", c1));
    ["c2-rho", "c2-b"].forEach(id => $(id).addEventListener("input", c2));
    $("c3-eta").addEventListener("input", () => { c3prep(); c3(); });
    $("c3-m").addEventListener("input", c3); $("c3-play").addEventListener("click", c3play);
    $("c3-next").addEventListener("click", () => { const sl = $("c3-m"); sl.value = Math.min(C3MAX, +sl.value + 1); c3(); });
    ["c4-model", "c4-r"].forEach(id => $(id).addEventListener("input", c4));
    ["c4-pn", "c4-pg"].forEach(id => $(id).addEventListener("input", c4price));
    const E = R().eonr; if (E) $("c4-r").value = E.ratio;
    c1(); c2(); c3prep(); c3(); c4();
  }
  window.PAGE_SELFTEST = function () {
    const fails = [];
    try {    // Monte-Carlo with rho = 0 must match the exact binomial result
      $("c1-n").value = 51; $("c1-p").value = 0.7; $("c1-rho").value = 0; const a = c1();
      if (Math.abs(a.here - a.exact) > 0.02) fails.push(`C1 simulation ${a.here} vs exact ${a.exact}`);
      $("c1-rho").value = 0.9; const b = c1(); if (!(b.here < a.here - 0.1)) fails.push("C1 correlation does not reduce the gain");
      $("c1-n").value = 15; $("c1-p").value = 0.7; $("c1-rho").value = 0.3; c1();
    } catch (e) { fails.push("C1 " + e); }
    try { $("c2-rho").value = 0.3; $("c2-b").value = 50; if (Math.abs(c2() - (0.3 + 0.7 / 50)) > 1e-12) fails.push("C2 variance formula"); } catch (e) { fails.push("C2 " + e); }
    try {    // the JS stumps must reproduce scikit-learn's GradientBoostingRegressor(max_depth=1) on the same points
      const ref = R().stump_ref; $("c3-eta").value = String(ref.eta); c3prep();
      Object.entries(ref.rmse).forEach(([m, v]) => { if (Math.abs(c3cache.rmse[+m] - v) > 0.02) fails.push(`C3 RMSE after ${m} stumps ${c3cache.rmse[+m].toFixed(3)} vs scikit-learn ${v}`); });
      $("c3-m").value = 10; c3();
    } catch (e) { fails.push("C3 " + e); }
    try {    // JS EONR must reproduce the notebook's EONR at the notebook's price ratio, for every model and landscape position
      const E = R().eonr; $("c4-r").value = E.ratio;
      for (const m of Object.keys(E.eonr)) { $("c4-model").value = m; const res = c4(); for (const t of E.topos) if (Math.abs(res[t].EONR - E.eonr[m][t]) > 0.51) fails.push(`C4 ${m} ${t}: ${res[t].EONR} vs notebook ${E.eonr[m][t]}`); }
      $("c4-model").value = Object.keys(E.eonr)[0]; c4();
    } catch (e) { fails.push("C4 " + e); }
    return fails;
  };
  document.addEventListener("DOMContentLoaded", () => { try { init(); } catch (e) { console.error(e); } });
})();
