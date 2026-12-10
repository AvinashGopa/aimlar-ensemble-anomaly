"""Course roadmap: when to use which ensemble / which anomaly detector, validation, metrics, decisions and pitfalls
(HTML/CSS + JS-drawn connectors -> 16:9 PNG)."""
from ga_common import *

a, b, q, n = K1, K2, Q1, Q2
W = 2400


def card(cid, title, what, when, course, cls="ac"):
    return (f'<div class="{cls}" id="{cid}"><div class="at">{title}</div>'
            f'<div class="row"><span class="lab">How</span>{what}</div>'
            f'<div class="row"><span class="lab use">Use when</span><span class="usex">{when}</span></div>'
            f'<div class="course">{course}</div></div>')


def diamond(cid, text, w, h):
    return (f'<div class="dia" id="{cid}" style="width:{w}px;height:{h}px">'
            f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><polygon points="{w/2},2 {w-2},{h/2} {w/2},{h-2} 2,{h/2}" '
            f'fill="#FFFFFF" stroke="{GOLD}" stroke-width="3"/></svg><div class="dt">{text}</div></div>')


ENS = [
    ("e1", "Bagging", "deep trees on bootstrap samples; majority vote or average",
     "one model is good but unstable (a deep tree)",
     f"30 trees: {a['boot_mean']} % alone → {a['vote30_acc']} % voting"),
    ("e2", "Random forest, Extra-Trees", "bagging + a random feature subset at each split (Extra-Trees: random thresholds)",
     "a robust default with little tuning; out-of-bag error for free",
     f"forest {a['rf_test']} %, OOB {a['rf_oob']} %"),
    ("e3", "AdaBoost", "weak learners in sequence; re-weight the misclassified rows",
     "clean labels and simple learners",
     f"{a['ada_test']} %"),
    ("e4", "Gradient boosting: XGBoost, LightGBM, CatBoost", "small trees fitted to the residuals; shrinkage; stop early",
     "maximum accuracy on tabular data, tuned by CV",
     f"XGBoost {a['xgb_test']} %; HistGB peaks at {a['hgb_peak_round']} rounds"),
    ("e5", "Voting, stacking", "different models; a fixed vote, or a meta-model on out-of-fold predictions",
     "several good, different models; the last tenths matter",
     f"soft vote {a['soft_acc']} %, stacking {a['stack_acc']} %"),
]
ens_cards = "".join(card(*e) for e in ENS)

FLOW1 = [
    ("v1", "Validate the way it will be used",
     "hold-out scored once; stratified K-fold; OOB; <b>blocked / spatial / temporal CV</b> for grouped field data; tune inside the folds",
     "always; report balanced accuracy, macro-F1, κ (classes) or RMSE, R² (yield)",
     f"Las Rosas: R² {b['geo_rand_r2']} random vs {b['geo_block_r2']} blocked CV"),
    ("v2", "Interpret", "impurity vs permutation importance; partial dependence and ICE; SHAP",
     "checking that the model uses agronomic sense, not leakage",
     f"importance ranks disagree: {a['imp_top']} vs {a['perm_top']}"),
    ("v3", "Decide", "vote share → <b>reject option</b>; response curve + price ratio → <b>EONR</b>; a model card",
     "a prediction must become an action with stated costs",
     f"τ = {a['chosen_tau']}: {a['auto_pct']} % graded automatically at {a['auto_acc']} %"),
]
flow1_cards = "".join(card(*c) for c in FLOW1)

KINDS = [
    ("k1", "Point", "rules for impossible values; z (masking!), robust z (median, MAD), IQR fences, Grubbs; robust Mahalanobis (MCD)",
     "a single value is out of range or extreme",
     f"rules: {q['rule_flagged']} flags at {q['rule_precision']} % precision, {q['rule_missed']} of {q['n_fault_values']} faults pass"),
    ("k2", "Contextual", "standardise against the day-of-year (or place) climatology: seasonal z-score",
     "normal depends on season, site or group",
     f"Tmax faults: PR-AUC {q['auc_glob']} → {q['auc_clim']}"),
    ("k3", "Collective", "run-length test (stuck sensor); CUSUM; Pettitt change-point",
     "a run of values or a shift in level is odd",
     f"all {q['stuck_runs_true']} stuck runs found; +{q['cp_shift']} °C after {q['cp_year']}"),
    ("k4", "Multivariate, local", "k-NN distance, LOF, isolation forest, one-class SVM, autoencoder",
     "the combination is odd, or only normal data are labelled (novelty)",
     f"LOF PR-AUC {q['best_single_ap']}; novelty: {n['bean_best_c1']} % caught at 1 % false alarms"),
]
kind_cards = "".join(card(*k, cls="ac s2") for k in KINDS)

FLOW2 = [
    ("w1", "Combine detectors", "put each score on one scale (rank or robust z), then average (or take the maximum)",
     "you cannot know in advance which detector suits the data",
     f"mean robust z: PR-AUC {q['ens_z_ap']}, rank {q['ens_z_rank']} of 7"),
    ("w2", "Evaluate", "precision, recall, <b>PR-AUC</b>, precision@k, never plain accuracy; inject realistic faults; review top flags + a random sample",
     "anomalies are rare (here {pct} % of days)".format(pct=q["fault_day_pct"]),
     f"flagging nothing is {q['trivial_acc']} % 'accurate'"),
    ("w3", "QC chain: flag → review → action", "auto-reject impossible values (log the original); send strong flags to a named reviewer; accept mild ones with a flag",
     "flags must turn into a documented decision",
     f"{q['qc_reject']} rejected · {q['qc_review']} reviewed ({q['qc_review_pct']} % real) · {q['qc_caught_pct']:g} % caught"),
]
flow2_cards = "".join(card(*c, cls="ac s2") for c in FLOW2)

css = f"""
#page {{ padding: 30px 40px 20px; }}
#content > * {{ zoom: 1.08; }}
h1 {{ font-size: 40px; }}
.sub {{ font-size: 19px; }}
.logo {{ height: 100px; }}
.foot {{ font-size: 14.5px; }}
.top {{ display: grid; grid-template-columns: 640px 560px 420px 1fr; gap: 0 40px; align-items: center; }}
.h0 {{ border: 2px solid {GREEN}; padding: 10px 14px; font-size: 15.5px; line-height: 1.4; }}
.h0 b.k {{ color: {GREEN}; font-size: 16.5px; }}
.keys {{ border: 1.2px solid {LGREY}; padding: 10px 14px; font-size: 15px; line-height: 1.62; }}
.sw {{ display: inline-block; width: 14px; height: 14px; vertical-align: -2px; margin-right: 5px; border: 1.5px solid; }}
.step {{ border: 2px solid {GREEN}; background: #EFF3F1; padding: 10px 14px; }}
.sh {{ font-size: 19px; font-weight: 700; color: {GREEN}; margin-bottom: 4px; line-height: 1.25; }}
.sn {{ color: {GOLD}; margin-right: 9px; }}
.step p {{ font-size: 15px; line-height: 1.4; }}
.dia {{ position: relative; margin: 0 auto; }}
.dia svg {{ position: absolute; left: 0; top: 0; }}
.dt {{ position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; font-size: 17px; font-weight: 700; color: {INK}; line-height: 1.22; padding: 0 19%; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 46px; align-items: start; margin-top: 58px; }}
.bar {{ border: 2px solid {GREEN}; background: #EFF3F1; padding: 8px 14px; display: flex; justify-content: space-between; align-items: baseline; gap: 16px; }}
.bar.s2 {{ border-color: {BLUE}; background: #EEF3F8; }}
.bar .sh {{ margin: 0; }}
.bar .r {{ font-size: 14.5px; color: {GREY}; }}
.sec {{ margin: 22px 0 8px; display: flex; align-items: baseline; gap: 12px; }}
.sec .sh {{ margin: 0; font-size: 17.5px; }}
.sec .colsub {{ font-size: 14.5px; color: {GREY}; }}
.g5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }}
.g4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
.g3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
.ac {{ border: 1.4px solid {GREEN}; padding: 7px 10px 7px; background: #fff; }}
.ac.s2 {{ border-color: {BLUE}; }}
.at {{ font-size: 15.5px; font-weight: 700; color: {INK}; margin-bottom: 3px; line-height: 1.22; }}
.row {{ font-size: 13.8px; line-height: 1.32; margin-bottom: 2px; }}
.lab {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: {BLUE}; margin-right: 5px; }}
.lab.use {{ color: {GOLDTXT}; }}
.usex {{ color: {GOLDTXT}; }}
.course {{ font-size: 13px; color: {GREY}; border-top: 1px solid #E6EAE8; padding-top: 3px; margin-top: 3px; line-height: 1.28; }}
.bench {{ margin-top: 8px; font-size: 14px; color: {INK}; padding: 6px 10px; background: #FBF6E6; border-left: 4px solid {GOLD}; line-height: 1.36; }}
.set3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 10px; }}
.set {{ border: 1.2px dashed {BLUE}; padding: 6px 10px; font-size: 13.8px; line-height: 1.32; background: #fff; }}
.set b {{ color: {BLUE}; }}
.dec {{ display: grid; grid-template-columns: 330px 1fr; gap: 64px; align-items: center; margin-top: 26px; }}
.loop {{ border: 2px solid {GOLD}; padding: 8px 12px; font-size: 14.5px; line-height: 1.38; background: #fff; }}
.loop b {{ color: {GOLDTXT}; }}
.out2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
.yes {{ border: 2px solid {RED}; padding: 7px 11px; font-size: 14.2px; line-height: 1.36; }}
.yes b {{ color: {RED}; }}
.no {{ border: 2px solid {OKGREEN}; padding: 7px 11px; font-size: 14.2px; line-height: 1.36; }}
.no b {{ color: {OKGREEN}; }}
.pit {{ border: 2px solid {GREEN}; background: #F4F6F5; padding: 9px 16px; margin-top: 34px; }}
.pit .sh {{ color: {GREEN}; }}
.four {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 26px; }}
.four h4 {{ font-size: 15px; color: {INK}; margin-bottom: 2px; }}
.four p {{ font-size: 14px; line-height: 1.38; }}
#wires {{ position: absolute; left: 0; top: 0; pointer-events: none; overflow: visible; }}
.wl {{ font-size: 15px; font-weight: 700; }}
"""

body = f"""
<div class="top">
 <div class="h0"><b class="k">Two questions, one goal.</b> Ensembles answer <b>"what will happen?"</b> more reliably by combining many models; anomaly
  detection answers <b>"is this record normal?"</b>, so that wrong data and unusual events are caught before they reach a decision. Both end in a decision
  a scientist or extension officer can act on, with its uncertainty and limits stated.</div>
 <div class="step" id="s0">
  <div class="sh"><span class="sn">0</span>Start from the decision and the data</div>
  <p>Grains, plots, farms or days, each a row. Remove duplicates; note how rows are grouped (field, season, station); keep a test set aside.
  <span class="small">Dry Bean: {a['n_dup']} duplicate rows removed.</span></p>
 </div>
 {diamond("d1", "What is the question?", 420, 130)}
 <div class="keys">
  <span class="sw" style="border-color:{GREEN};background:#EFF3F1"></span>Session 1 step &nbsp; <span class="sw" style="border-color:{BLUE};background:#EEF3F8"></span>Session 2 step<br>
  <span class="lab" style="color:{BLUE}">How</span>method &nbsp;·&nbsp; <span class="usex"><b>Use when</b></span>: the situation<br>
  <svg width="24" height="16" style="vertical-align:-3px"><polygon points="12,1 23,8 12,15 1,8" fill="#fff" stroke="{GOLD}" stroke-width="2"/></svg> Decision &nbsp;·&nbsp; Grey: course result
 </div>
</div>

<div class="cols">
 <div id="left">
  <div class="bar" id="lh"><span class="sh"><span class="sn">1</span>Predict an outcome from labelled data → ensemble learning</span><span class="r">Session 1 · Dry Bean, Las Rosas maize</span></div>
  <div class="sec" id="ah"><span class="sh">Choose the ensemble</span><span class="colsub">parallel ones cut variance, sequential ones cut bias</span></div>
  <div class="g5" id="eg">{ens_cards}</div>
  <div class="bench">Always fit a <b>simple benchmark</b>: logistic regression reaches {a['logit_acc']} % on Dry Bean, as good as the best ensemble ({a['best_acc']} %); one deep tree only {a['deep_test_acc']} %.</div>
  <div class="sec" id="bh"><span class="sh">Validate → interpret → decide</span></div>
  <div class="g3" id="fg">{flow1_cards}</div>
  <div class="dec">
   {diamond("d2", "Better than the benchmark, honestly validated?", 330, 120)}
   <div class="loop" id="lp"><b>If not:</b> check for leakage and grouped rows, tune inside the folds (early stopping for boosting), simplify, or collect better features.
   Differences of a few tenths are noise (SE ≈ {a['acc_se']} points with {a['n_test']} test grains).</div>
  </div>
 </div>
 <div id="right">
  <div class="bar s2" id="rh"><span class="sh"><span class="sn">2</span>Find records that do not fit → anomaly detection</span><span class="r">Session 2 · GKVK station feed, seed lot</span></div>
  <div class="set3" id="st">
   <div class="set" id="nov"><b>Only normal data</b> labelled: <b>novelty</b> detection, trained on known varieties</div>
   <div class="set"><b>Many labels</b> of known fault kinds: a supervised classifier (Session 1 methods)</div>
   <div class="set"><b>No labels</b>: unsupervised detectors, validated with injected faults</div>
  </div>
  <div class="sec" id="kh"><span class="sh">What kind of anomaly?</span><span class="colsub">the detector follows the kind</span></div>
  <div class="g4" id="kg">{kind_cards}</div>
  <div class="sec" id="wh"><span class="sh">Combine → evaluate → act</span></div>
  <div class="g3" id="wg">{flow2_cards}</div>
  <div class="dec">
   {diamond("d3", "Confirmed error?", 330, 120)}
   <div class="out2"><div class="yes" id="ys"><b>Yes:</b> correct or remove it, and keep the original value in an audit log.</div>
   <div class="no" id="ns"><b>No, a real event:</b> keep it and act on it. Clean ERA5 still has {q['era_flagged']} flagged days ({q['era_per_year']} a year). A flag is a question, not a verdict.</div></div>
  </div>
 </div>
</div>

<div class="pit" id="pit">
 <div class="sh"><span class="sn">3</span>Pitfalls to check before anyone acts</div>
 <div class="four">
  <div><h4>Leakage and grouped data</h4><p>duplicates, scaling or feature selection before splitting, future information; random K-fold on yield-monitor points is optimistic by {b['opt_min']}–{b['opt_max']} % in RMSE.</p></div>
  <div><h4>Rare and unbalanced classes</h4><p>accuracy hides failing minorities and rare faults: use per-class recall, macro-F1, κ, PR-AUC; {a['worst_class']} recall is {a['worst_recall']} %.</p></div>
  <div><h4>Confidence and unknown classes</h4><p>vote share is not a calibrated probability; a 7-variety classifier names every grain as one of the 7, so off-types need novelty detection.</p></div>
  <div><h4>Drift, assumptions and alert fatigue</h4><p>new seasons, sensors or varieties; tree ensembles cannot extrapolate; EONR depends on the assumed price ratio (r = {b['ratio']}); keep review lists short.</p></div>
 </div>
</div>
"""

script = f"""
<script>
window.addEventListener('load', () => document.fonts.ready.then(draw));
function draw() {{
function R(id) {{ const p = document.getElementById('page').getBoundingClientRect(); const r = document.getElementById(id).getBoundingClientRect();
  return {{l: r.left - p.left, r: r.right - p.left, t: r.top - p.top, b: r.bottom - p.top, cx: (r.left + r.right) / 2 - p.left, cy: (r.top + r.bottom) / 2 - p.top}}; }}
const NS = 'http://www.w3.org/2000/svg';
const page = document.getElementById('page');
const svg = document.createElementNS(NS, 'svg'); svg.id = 'wires';
svg.setAttribute('width', page.offsetWidth); svg.setAttribute('height', page.offsetHeight);
svg.innerHTML = `<defs><marker id="arrG" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{GOLD}"/></marker>
<marker id="arrR" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{RED}"/></marker>
<marker id="arrK" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{OKGREEN}"/></marker></defs>`;
page.appendChild(svg);
function path(d, col) {{ const e = document.createElementNS(NS, 'path'); e.setAttribute('d', d); e.setAttribute('fill', 'none');
  const c = col === 'r' ? '{RED}' : col === 'k' ? '{OKGREEN}' : '{GOLD}';
  e.setAttribute('stroke', c); e.setAttribute('stroke-width', '3.2'); e.setAttribute('marker-end', col === 'r' ? 'url(#arrR)' : col === 'k' ? 'url(#arrK)' : 'url(#arrG)'); svg.appendChild(e); }}
function label(x, y, t, col, anchor) {{ const e = document.createElementNS(NS, 'text'); e.setAttribute('x', x); e.setAttribute('y', y); e.setAttribute('class', 'wl');
  e.setAttribute('fill', col); e.setAttribute('text-anchor', anchor || 'start'); e.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial'); e.textContent = t; svg.appendChild(e); }}
const s0 = R('s0'), d1 = R('d1'), lh = R('lh'), rh = R('rh'), eg = R('eg'), bh = R('bh'), fg = R('fg'), d2 = R('d2'), lp = R('lp'),
      st = R('st'), kh = R('kh'), kg = R('kg'), wh = R('wh'), wg = R('wg'), d3 = R('d3'), ys = R('ys'), ns = R('ns'), pit = R('pit'), left = R('left'), right = R('right');
path(`M${{s0.r}},${{d1.cy}} H${{d1.l - 3}}`);
const bus = (d1.b + lh.t) / 2;
path(`M${{d1.cx}},${{d1.b}} V${{bus}} H${{lh.l + 380}} V${{lh.t - 4}}`);
label(lh.l + 400, bus - 8, 'predict yield, grade, class', '{GREEN}', 'start');
path(`M${{d1.cx}},${{bus}} H${{rh.l + 380}} V${{rh.t - 4}}`);
label(Math.max(rh.l + 400, d1.cx + 16), bus - 8, 'find errors, unusual events, off-types', '{BLUE}', 'start');
// session 1 vertical flow
path(`M${{eg.cx}},${{eg.b + 50}} V${{fg.t - 3}}`);
path(`M${{fg.l + 150}},${{fg.b}} V${{d2.t - 2}}`);
path(`M${{d2.r}},${{d2.cy}} H${{lp.l - 3}}`, 'r');
label(d2.r + 10, d2.cy - 10, 'No', '{RED}');
path(`M${{lp.cx}},${{lp.t}} V${{fg.b + 14}} H${{lp.cx + 200}} V${{fg.b + 3}}`);
path(`M${{d2.cx}},${{d2.b}} V${{pit.t - 3}}`, 'k');
label(d2.cx + 12, (d2.b + pit.t) / 2 + 6, 'Yes: act, with a model card', '{OKGREEN}');
// session 2 vertical flow
path(`M${{kg.cx}},${{st.b}} V${{kh.t - 2}}`);
path(`M${{kg.cx}},${{kg.b}} V${{wh.t - 2}}`);
path(`M${{wg.l + 150}},${{wg.b}} V${{d3.t - 2}}`);
path(`M${{d3.r}},${{d3.cy}} H${{ys.l - 3}}`, 'r');
label(d3.r + 10, d3.cy - 10, 'Yes', '{RED}');
path(`M${{d3.cx}},${{d3.b}} V${{d3.b + 22}} H${{ns.cx}} V${{ns.b + 3}}`, 'k');
label(d3.cx + 12, d3.b + 17, 'No', '{OKGREEN}');
// the sessions meet: off-type grains -> novelty
const nov = R('nov');
path(`M${{left.r - 6}},${{nov.cy}} H${{nov.l - 3}}`);
label(left.r - 14, nov.cy + 5, 'an unknown variety? → novelty', '{GOLDTXT}', 'end');
}}
</script>"""

html = page("ICAR AIMLAR Winter School · Course roadmap",
            "Ensembles and anomaly detection: which method, how to validate, how to decide",
            "The whole 4-hour course in one decision flow: Session 1 ensemble learning and Session 2 anomaly detection, with the results from the practicals",
            body + script, W, css)
render(html, "Ensemble_Anomaly_Roadmap")
