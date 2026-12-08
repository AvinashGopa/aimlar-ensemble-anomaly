/* Session 2 · Part C: interactive anomaly-detection explorers.
   C1 and C3 compute everything live from the data files; C2 animates isolation trees on real daily anomalies;
   C4 uses the ensemble scores saved by the executed Notebook 1 (window.S2_KEYS, written by scripts/s2_page.py). */
(function () {
  "use strict";
  const CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
  const BASE = { margin: { l: 55, r: 20, t: 44, b: 45 }, font: { family: "Segoe UI, system-ui, sans-serif", size: 12 },
    paper_bgcolor: "#fff", plot_bgcolor: "#fff", hovermode: "closest" };
  const C = { navy: "#0F1D26", lime: "#8DB32A", blue: "#1F5C8B", rust: "#C0632B", teal: "#1F7A6E", grey: "#8a979e", red: "#B03A2E", gold: "#D4A017" };
  const $ = id => document.getElementById(id);
  const median = a => { const s = Float64Array.from(a).sort(); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  const sdev = a => { const m = mean(a); return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1)); };
  const doyOf = d => { const y = +d.slice(0, 4), m = +d.slice(5, 7), dd = +d.slice(8, 10); return Math.round((Date.UTC(y, m - 1, dd) - Date.UTC(y, 0, 1)) / 864e5) + 1; };
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const K = window.S2_KEYS || {};
  const results = {};

  async function csv(path) {
    const txt = await (await fetch(path)).text();
    const lines = txt.trim().split(/\r?\n/), head = lines[0].split(",");
    const out = {}; head.forEach(h => out[h] = []);
    for (let i = 1; i < lines.length; i++) { const p = lines[i].split(","); head.forEach((h, j) => out[h].push(p[j])); }
    return out;
  }
  // robust day-of-year climatology: median and 1.4826 MAD of all values within +-half days (circular), as in Notebook 1
  function robustClim(values, doys, half) {
    const mid = new Array(367).fill(NaN), sd = new Array(367).fill(NaN);
    for (let d = 1; d <= 366; d++) {
      const w = [];
      for (let i = 0; i < values.length; i++) {
        let dist = Math.abs(doys[i] - d); dist = Math.min(dist, 365 - dist);
        if (dist <= half && !isNaN(values[i])) w.push(values[i]);
      }
      const m = median(w); mid[d] = m; sd[d] = 1.4826 * median(w.map(v => Math.abs(v - m)));
    }
    return { mid, sd };
  }
  function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

  // ------------------------------------------------------------------ C1 threshold explorer on the injected-fault feed
  let F1 = null;
  async function c1init() {
    const feed = await csv("data/s2_aws_feed.csv"), key = await csv("data/s2_fault_key.csv");
    const date = feed.Date, x = feed.Tmax_C.map(Number), doy = date.map(doyOf);
    const faultDays = new Set(), spikeDays = new Set(), anyDays = new Set(key.Date);
    key.Date.forEach((d, i) => {
      if (key.variable[i] === "Tmax_C" && key.fault_type[i] !== "stuck_tmax") faultDays.add(d);
      if (key.fault_type[i] === "tmax_spike") spikeDays.add(d);
    });
    const truth = date.map(d => faultDays.has(d)), spike = date.map(d => spikeDays.has(d));
    const m = mean(x), s = sdev(x), med = median(x), mad = median(x.map(v => Math.abs(v - med)));
    const clim = robustClim(x, doy, 15);
    F1 = { date, x, truth, spike, anyFault: date.map(d => anyDays.has(d)), mid: doy.map(d => clim.mid[d]), csd: doy.map(d => clim.sd[d]),
      scores: { global: x.map(v => Math.abs(v - m) / s), robust: x.map(v => Math.abs(0.6745 * (v - med) / mad)),
        clim: x.map((v, i) => Math.abs(v - clim.mid[doy[i]]) / clim.sd[doy[i]]) },
      defaults: { global: 3, robust: 3.5, clim: 3.5 } };
    $("s2c1-method").addEventListener("change", () => { $("s2c1-t").value = F1.defaults[$("s2c1-method").value]; c1(); });
    $("s2c1-t").addEventListener("input", c1);
    c1();
  }
  function c1eval(method, t) {
    const sc = F1.scores[method]; let tp = 0, fp = 0, fn = 0, sp = 0;
    sc.forEach((v, i) => { const f = v > t; if (f && F1.truth[i]) tp++; else if (f) fp++; else if (F1.truth[i]) fn++; if (f && F1.spike[i]) sp++; });
    return { tp, fp, fn, sp, prec: tp + fp ? tp / (tp + fp) : 0, rec: tp / (tp + fn) };
  }
  function c1() {
    const method = $("s2c1-method").value, t = +$("s2c1-t").value;
    $("s2c1-t-val").textContent = t.toFixed(1);
    const sc = F1.scores[method], r = c1eval(method, t);
    const groups = { tp: [[], []], fp: [[], []], fn: [[], []] };
    sc.forEach((v, i) => { const f = v > t, g = f && F1.truth[i] ? "tp" : f ? "fp" : F1.truth[i] ? "fn" : null; if (g) { groups[g][0].push(F1.date[i]); groups[g][1].push(Math.max(12.5, Math.min(43.5, F1.x[i]))); } });
    const traces = [{ x: F1.date, y: F1.x.map(v => v < 12 || v > 44 ? null : v), type: "scattergl", mode: "lines", name: "Tmax as received", line: { color: C.blue, width: 0.8 } }];
    if (method === "clim") {
      traces.unshift({ x: F1.date, y: F1.mid.map((m, i) => m + t * F1.csd[i]), mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" });
      traces.unshift({ x: F1.date, y: F1.mid.map((m, i) => m - t * F1.csd[i]), mode: "lines", line: { width: 0 }, fill: "none", showlegend: false, hoverinfo: "skip" });
      traces[1].fill = "tonexty"; traces[1].fillcolor = "rgba(141,179,42,0.22)"; traces[1].name = "seasonal band"; traces[1].showlegend = true;
    }
    traces.push({ x: groups.tp[0], y: groups.tp[1], type: "scattergl", mode: "markers", name: `fault found (${r.tp})`, marker: { color: C.teal, size: 8, symbol: "circle" } });
    traces.push({ x: groups.fp[0], y: groups.fp[1], type: "scattergl", mode: "markers", name: `false alarm (${r.fp})`, marker: { color: C.gold, size: 8, symbol: "diamond" } });
    traces.push({ x: groups.fn[0], y: groups.fn[1], type: "scattergl", mode: "markers", name: `fault missed (${r.fn})`, marker: { color: C.red, size: 9, symbol: "x" } });
    const shapes = [];
    if (method !== "clim") {
      const m = mean(F1.x), s = sdev(F1.x), med = median(F1.x), mad = median(F1.x.map(v => Math.abs(v - med)));
      const lims = method === "global" ? [m - t * s, m + t * s] : [med - t * mad / 0.6745, med + t * mad / 0.6745];
      lims.forEach(l => shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, y0: l, y1: l, line: { color: C.rust, dash: "dash", width: 1.5 } }));
    }
    Plotly.react("s2c1", traces, { ...BASE, title: { text: "Tmax feed 2016-2025 with injected faults (values outside 12-44 °C drawn at the edge)" },
      yaxis: { title: { text: "Tmax (°C)" }, range: [12, 44] }, xaxis: { type: "date" }, legend: { orientation: "h", y: -0.12 }, shapes }, CFG);
    $("s2c1-stats").innerHTML = `<b>${r.tp + r.fp}</b> days flagged · <b>precision ${(100 * r.prec).toFixed(0)} %</b> (share of alarms that are faults) · ` +
      `<b>recall ${(100 * r.rec).toFixed(0)} %</b> (share of the ${r.tp + r.fn} Tmax faults found) · single-day spikes found: <b>${r.sp} of ${F1.spike.filter(Boolean).length}</b>`;
    results.c1 = r;
  }

  // ------------------------------------------------------------------ C2 isolation-tree animation on real daily anomalies
  let T2 = null;
  function cOf(n) { return n > 2 ? 2 * (Math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n : n === 2 ? 1 : 0; }
  function c2init() {
    // 255 ordinary days (no fault, 2016-2025) + 1 injected Tmax spike, described by their seasonal anomalies of Tmax and Tmin
    const n = F1.date.length, clean = [];
    for (let i = 0; i < n; i++) if (!F1.anyFault[i] && F1.x[i] > 5 && F1.x[i] < 45 && !isNaN(F1.zmin[i])) clean.push(i);
    const rnd = mulberry32(7); const pick = [];
    while (pick.length < 255) { const j = clean[Math.floor(rnd() * clean.length)]; if (!pick.includes(j)) pick.push(j); }
    let spike = -1, best = 0;
    F1.spike.forEach((s, i) => { const z = F1.scores.clim[i]; if (s && z > best && z < 6 && !isNaN(F1.zmin[i])) { best = z; spike = i; } });
    const pts = pick.map(i => [(F1.x[i] - F1.mid[i]) / F1.csd[i], F1.zmin[i], F1.date[i]]);
    pts.push([(F1.x[spike] - F1.mid[spike]) / F1.csd[spike], F1.zmin[spike], F1.date[spike]]);
    let normal = 0, dmin = Infinity;
    pts.slice(0, 255).forEach((p, i) => { const d = p[0] ** 2 + p[1] ** 2; if (d < dmin) { dmin = d; normal = i; } });
    T2 = { pts, out: 255, normal, rnd: mulberry32(11), runs: null };
    $("s2c2-target").addEventListener("change", c2reset);
    $("s2c2-cut").addEventListener("click", () => { c2cut(); c2draw(); });
    $("s2c2-iso").addEventListener("click", () => { while (!c2done()) c2cut(); c2draw(); });
    $("s2c2-new").addEventListener("click", c2reset);
    $("s2c2-forest").addEventListener("click", c2forest);
    c2reset(); c2forest();
  }
  function c2target() { return $("s2c2-target").value === "out" ? T2.out : T2.normal; }
  function c2reset() {
    const xs = T2.pts.map(p => p[0]), ys = T2.pts.map(p => p[1]);
    T2.box = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    T2.inNode = T2.pts.map((_, i) => i); T2.cuts = []; c2draw();
  }
  function c2done() { return T2.inNode.length <= 1; }
  function splitOnce(inNode, box, tgt, rnd) {
    // iTree: random variable, random cut between the min and max of the records in the node; keep the target's side
    for (let tries = 0; tries < 20; tries++) {
      const dim = rnd() < 0.5 ? 0 : 1, vals = inNode.map(i => T2.pts[i][dim]);
      const lo = Math.min(...vals), hi = Math.max(...vals); if (hi <= lo) continue;
      const cut = lo + rnd() * (hi - lo), left = T2.pts[tgt][dim] < cut;
      const keep = inNode.filter(i => (T2.pts[i][dim] < cut) === left);
      const nb = box.slice(); if (dim === 0) { if (left) nb[1] = cut; else nb[0] = cut; } else { if (left) nb[3] = cut; else nb[2] = cut; }
      return { keep, box: nb, line: dim === 0 ? [[cut, cut], [box[2], box[3]]] : [[box[0], box[1]], [cut, cut]] };
    }
    return { keep: [tgt], box, line: null };
  }
  function c2cut() {
    if (c2done()) return;
    const r = splitOnce(T2.inNode, T2.box, c2target(), T2.rnd);
    T2.inNode = r.keep; T2.box = r.box; if (r.line) T2.cuts.push(r.line);
  }
  function c2draw() {
    const tgt = c2target(), inSet = new Set(T2.inNode);
    const traces = [
      { x: T2.pts.filter((_, i) => !inSet.has(i)).map(p => p[0]), y: T2.pts.filter((_, i) => !inSet.has(i)).map(p => p[1]), mode: "markers", name: "already separated", marker: { color: "#c9d1d5", size: 6 }, hoverinfo: "skip" },
      { x: T2.pts.filter((_, i) => inSet.has(i) && i !== tgt).map(p => p[0]), y: T2.pts.filter((_, i) => inSet.has(i) && i !== tgt).map(p => p[1]), mode: "markers", name: "still with the target", marker: { color: C.blue, size: 7 } },
      { x: [T2.pts[tgt][0]], y: [T2.pts[tgt][1]], mode: "markers", name: tgt === T2.out ? `injected Tmax spike (${T2.pts[tgt][2]})` : `ordinary day (${T2.pts[tgt][2]})`, marker: { color: C.red, size: 15, symbol: "star" } },
    ];
    T2.cuts.forEach((l, j) => traces.push({ x: l[0], y: l[1], mode: "lines", line: { color: C.lime, width: 2.5 }, showlegend: j === 0, name: "random cuts", hoverinfo: "skip" }));
    const b = T2.box;
    Plotly.react("s2c2", traces, { ...BASE, title: { text: `One isolation tree: ${T2.cuts.length} cut(s) so far${c2done() ? " · isolated!" : ""}` },
      xaxis: { title: { text: "Tmax anomaly (robust z for the season)" }, zeroline: false }, yaxis: { title: { text: "Tmin anomaly (robust z)" }, zeroline: false },
      legend: { orientation: "h", y: -0.18 },
      shapes: [{ type: "rect", x0: b[0], x1: b[1], y0: b[2], y1: b[3], line: { color: C.rust, width: 2, dash: "dot" }, fillcolor: "rgba(192,99,43,0.06)" }] }, CFG);
    $("s2c2-stats").innerHTML = `Path length of this tree h(x) = <b>${T2.cuts.length}</b> cut(s)${c2done() ? "" : " (not isolated yet)"}. ` +
      (T2.runs ? T2.runs.text : "");
  }
  function c2forest() {
    const rnd = mulberry32(2026), H = { out: [], normal: [] };
    for (const [name, tgt] of [["out", T2.out], ["normal", T2.normal]]) {
      for (let t = 0; t < 200; t++) {
        let inNode = T2.pts.map((_, i) => i), box = [-99, 99, -99, 99], h = 0;
        while (inNode.length > 1 && h < 60) { const r = splitOnce(inNode, box, tgt, rnd); inNode = r.keep; box = r.box; h++; }
        H[name].push(h);
      }
    }
    const c = cOf(256), eo = mean(H.out), en = mean(H.normal), so = Math.pow(2, -eo / c), sn = Math.pow(2, -en / c);
    T2.runs = { eo, en, so, sn, text: `<br>Over <b>200 trees</b>: outlier E[h] = <b>${eo.toFixed(1)}</b> → s = 2<sup>−${eo.toFixed(1)}/${c.toFixed(2)}</sup> = <b>${so.toFixed(2)}</b>; ` +
      `ordinary day E[h] = <b>${en.toFixed(1)}</b> → s = <b>${sn.toFixed(2)}</b>. (c(256) = 2H(255) − 2·255/256 = ${c.toFixed(2)}; s near 1 = anomaly, near 0.5 = ordinary.)` };
    Plotly.react("s2c2b", [
      { x: H.normal, type: "histogram", name: "ordinary day", marker: { color: C.blue }, opacity: 0.7, xbins: { size: 1 } },
      { x: H.out, type: "histogram", name: "injected spike", marker: { color: C.red }, opacity: 0.7, xbins: { size: 1 } }],
    { ...BASE, barmode: "overlay", title: { text: "Cuts needed to isolate each point in 200 random trees" }, xaxis: { title: { text: "path length h(x)" } }, yaxis: { title: { text: "trees" } }, legend: { orientation: "h", y: -0.2 } }, CFG);
    results.c2 = T2.runs; c2draw();
  }

  // ------------------------------------------------------------------ C3 contextual anomaly: same temperature, different season
  let D3 = null;
  async function c3init() {
    const era = await csv("data/gkvk_weather_1991_2025.csv");
    const keep = era.Date.map(d => +d.slice(0, 4) <= 2020);
    const doy = era.Date.filter((_, i) => keep[i]).map(doyOf);
    D3 = {};
    for (const v of ["Tmax_C", "Tmin_C"]) D3[v] = robustClim(era[v].filter((_, i) => keep[i]).map(Number), doy, 15);
    ["s2c3-var", "s2c3-a", "s2c3-b"].forEach(id => $(id).addEventListener("change", c3));
    $("s2c3-t").addEventListener("input", c3);
    c3();
  }
  function c3() {
    const v = $("s2c3-var").value, t = +$("s2c3-t").value, cl = D3[v];
    $("s2c3-t-val").textContent = t.toFixed(1) + " °C";
    const days = Array.from({ length: 365 }, (_, i) => i + 1), ref = d => new Date(Date.UTC(2021, 0, d)).toISOString().slice(0, 10);
    const da = doyOf("2021-" + $("s2c3-a").value), db = doyOf("2021-" + $("s2c3-b").value);
    const za = (t - cl.mid[da]) / cl.sd[da], zb = (t - cl.mid[db]) / cl.sd[db];
    Plotly.react("s2c3", [
      { x: days.map(ref), y: days.map(d => cl.mid[d] - 3.5 * cl.sd[d]), mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
      { x: days.map(ref), y: days.map(d => cl.mid[d] + 3.5 * cl.sd[d]), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(141,179,42,0.25)", name: "normal band: median ± 3.5 robust SD" },
      { x: days.map(ref), y: days.map(d => cl.mid[d]), mode: "lines", line: { color: C.teal, width: 2 }, name: "seasonal median (1991-2020)" },
      { x: [ref(1), ref(365)], y: [t, t], mode: "lines", line: { color: C.rust, dash: "dash" }, name: `${t.toFixed(1)} °C` },
      { x: [ref(da), ref(db)], y: [t, t], mode: "markers+text", text: [`z = ${za.toFixed(1)}`, `z = ${zb.toFixed(1)}`], textposition: "top center",
        marker: { size: 14, color: [Math.abs(za) > 3.5 ? C.red : C.blue, Math.abs(zb) > 3.5 ? C.red : C.blue] }, name: "the two dates", textfont: { size: 13 } },
    ], { ...BASE, title: { text: `GKVK ${v === "Tmax_C" ? "Tmax" : "Tmin"}: the normal range for each day of the year (ERA5, 1991-2020)` },
      xaxis: { type: "date", tickformat: "%b" }, yaxis: { title: { text: "°C" } }, legend: { orientation: "h", y: -0.15 } }, CFG);
    const fmt = d => { const dt = new Date(Date.UTC(2021, 0, d)); return dt.getUTCDate() + " " + MONTHS[dt.getUTCMonth()]; };
    const verdict = z => Math.abs(z) > 3.5 ? "<b style='color:#B03A2E'>flag for review</b>" : "normal for the season";
    $("s2c3-stats").innerHTML = `<b>${t.toFixed(1)} °C</b> on <b>${fmt(da)}</b>: normal is ${cl.mid[da].toFixed(1)} ± ${cl.sd[da].toFixed(1)} °C → z = <b>${za.toFixed(1)}</b>, ${verdict(za)} · ` +
      `on <b>${fmt(db)}</b>: normal is ${cl.mid[db].toFixed(1)} ± ${cl.sd[db].toFixed(1)} °C → z = <b>${zb.toFixed(1)}</b>, ${verdict(zb)}.`;
    results.c3 = { za, zb };
  }

  // ------------------------------------------------------------------ C4 precision and recall of the detector ensemble vs threshold
  let E4 = null;
  function c4init() {
    const e = K.ens; if (!e) return;
    const idx = e.s.map((_, i) => i).sort((a, b) => e.s[b] - e.s[a]);
    const s = idx.map(i => e.s[i]), y = idx.map(i => e.y[i]), P = y.reduce((a, b) => a + b, 0);
    const prec = [], rec = [], f1 = []; let tp = 0;
    for (let k = 1; k <= s.length; k++) { tp += y[k - 1]; prec.push(tp / k); rec.push(tp / P); f1.push(2 * tp / (k + P)); }
    E4 = { s, y, P, prec, rec, f1, nyears: s.length / 365.25 };
    const sl = $("s2c4-k"); sl.max = 400; sl.value = P;
    sl.addEventListener("input", c4); c4();
  }
  function c4() {
    const k = +$("s2c4-k").value, n = Math.min(400, E4.s.length), xs = Array.from({ length: n }, (_, i) => i + 1);
    $("s2c4-k-val").textContent = k;
    Plotly.react("s2c4", [
      { x: xs, y: E4.prec.slice(0, n), mode: "lines", name: "precision", line: { color: C.teal, width: 2.5 } },
      { x: xs, y: E4.rec.slice(0, n), mode: "lines", name: "recall", line: { color: C.rust, width: 2.5 } },
      { x: xs, y: E4.f1.slice(0, n), mode: "lines", name: "F1", line: { color: C.grey, width: 1.5, dash: "dot" } },
    ], { ...BASE, title: { text: "Ensemble (average robust z of 4 detectors): flag the top-k days" }, xaxis: { title: { text: "number of days flagged (k)" } },
      yaxis: { title: { text: "share" }, range: [0, 1.02] }, legend: { orientation: "h", y: -0.18 },
      shapes: [{ type: "line", x0: k, x1: k, yref: "paper", y0: 0, y1: 1, line: { color: C.navy, width: 2, dash: "dash" } }] }, CFG);
    const tp = Math.round(E4.prec[k - 1] * k);
    $("s2c4-stats").innerHTML = `Flag the top <b>${k}</b> days (score ≥ ${E4.s[k - 1].toFixed(1)}): <b>${tp}</b> of the ${E4.P} single-day faults found (recall <b>${(100 * E4.rec[k - 1]).toFixed(0)} %</b>), ` +
      `precision <b>${(100 * E4.prec[k - 1]).toFixed(0)} %</b>, ${k - tp} false alarms · about <b>${(k / E4.nyears).toFixed(1)}</b> alerts per year for a reviewer.`;
  }

  // ------------------------------------------------------------------ start-up and self-test
  document.addEventListener("DOMContentLoaded", async () => {
    if (!$("s2c1")) return;
    try {
      await c1init();
      // Tmin seasonal anomalies for C2 (same robust climatology as Notebook 1)
      const feed = await csv("data/s2_aws_feed.csv"), tmin = feed.Tmin_C.map(Number), doy = feed.Date.map(doyOf);
      const ok = tmin.map((v, i) => v >= 0 && v <= 35 && v <= F1.x[i]), cl = robustClim(tmin.map((v, i) => ok[i] ? v : NaN), doy, 15);
      F1.zmin = tmin.map((v, i) => ok[i] ? (v - cl.mid[doy[i]]) / cl.sd[doy[i]] : NaN);
      c2init();
      await c3init();
      c4init();
    } catch (err) { console.error("Part C explorers:", err); }
  });
  window.PAGE_SELFTEST = function () {
    const f = [];
    if (!F1 || !K.clim_rec) return ["C1 data not loaded"];
    const r = c1eval("clim", 3.5), g = c1eval("global", 3);
    if (Math.abs(r.rec - K.clim_rec) > 0.006) f.push(`C1 climatology recall ${r.rec.toFixed(3)} ≠ notebook ${K.clim_rec}`);
    if (Math.abs(r.prec - K.clim_prec) > 0.006) f.push(`C1 climatology precision ${r.prec.toFixed(3)} ≠ notebook ${K.clim_prec}`);
    if (r.sp !== K.clim_spikes) f.push(`C1 spikes ${r.sp} ≠ notebook ${K.clim_spikes}`);
    if (g.sp !== K.glob_spikes) f.push(`C1 global spikes ${g.sp} ≠ notebook ${K.glob_spikes}`);
    if (!results.c2 || !(results.c2.eo < results.c2.en)) f.push("C2: outlier not isolated faster than the ordinary day");
    if (!results.c3) f.push("C3 not drawn");
    if (!E4) f.push("C4 not drawn");
    return f;
  };
})();
