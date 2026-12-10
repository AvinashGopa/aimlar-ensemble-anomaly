"""Graphical abstract, Session 2: anomaly detection (GKVK station QC with injected faults + seed-lot novelty)."""
import numpy as np
import pandas as pd
from ga_common import *

a, b = Q1, Q2
board = J(a, "board_json")
bean = J(b, "bean_board_json")
assert abs(board["PR-AUC"]["LOF (k=35)"] - float(a["best_single_ap"])) < 0.01
assert abs(bean["caught at 1 % FA"]["LOF (k=35, novelty)"] * 100 - float(b["bean_best_c1"])) < 0.6

feed = pd.read_csv(DATA / "s2_aws_feed.csv", parse_dates=["Date"]).set_index("Date")
key = pd.read_csv(DATA / "s2_fault_key.csv", parse_dates=["Date"])
assert len(feed) == int(str(a["n_feed_days"]).replace(",", ""))
assert len(key) == int(a["n_fault_values"]) and key["Date"].nunique() == int(a["n_fault_days"])

mpl_style()

# (1) two years of the Tmax feed with the injected faults
win = feed.loc["2016-01-01":"2017-12-31", "Tmax_C"]
kt = key[(key.variable == "Tmax_C") & (key.Date >= "2016-01-01") & (key.Date <= "2017-12-31")]
LO, HI = 17, 41
fig, ax = plt.subplots(figsize=(8.4, 2.05))
ax.plot(win.index, win.clip(LO, HI), color="#8C989D", lw=0.9, zorder=2)
styles = {"tmax_spike": ("o", RED, "spike"), "stuck_tmax": ("s", GOLD, "stuck sensor (run of equal values)"),
          "fahrenheit": ("^", BLUE, "°F reading / −99 dropout (off scale)"), "dropout_-99": ("v", BLUE, None),
          "swap_tmin_tmax": ("D", GREEN, "Tmin and Tmax swapped")}
for ft, (mk, col, lab) in styles.items():
    d = kt[kt.fault_type == ft]
    if d.empty:
        continue
    yv = d["recorded_value"].clip(LO + 0.4, HI - 0.4)
    ax.scatter(d["Date"], yv, marker=mk, s=30, color=col, edgecolor=INK, lw=0.5, zorder=4, label=lab)
ax.set_ylim(LO, HI)
ax.set_ylabel("Tmax (°C)")
ax.legend(loc="lower center", ncol=4, fontsize=9.6, handlelength=1, borderaxespad=0.1, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2)
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout(pad=0.3)
feed_svg = svg(fig)

# (2) PR-AUC of single detectors and the two ensembles
pr = board["PR-AUC"]
order = sorted(pr, key=pr.get)
lab = {"LOF (k=35)": "LOF (k = 35)", "Ensemble: average robust z": "Ensemble: mean robust z", "Elliptic envelope (MCD)": "Robust Mahalanobis (MCD)",
       "Ensemble: average rank": "Ensemble: mean rank", "Largest |z| of the day (no ML)": "Largest |z| of the day", "One-class SVM (nu=0.02)": "One-class SVM",
       "Isolation forest": "Isolation forest"}
fig, ax = plt.subplots(figsize=(4.0, 2.7))
y = np.arange(len(order))
ax.barh(y, [pr[n] for n in order], height=0.64, color=[GOLD if n.startswith("Ensemble") else TEAL for n in order])
for yi, n in zip(y, order):
    ax.text(pr[n] + 0.01, yi, f"{pr[n]:.2f}", va="center", fontsize=9.8)
ax.axvline(float(a["eval_prev"]), color=GREY, lw=1, ls=(0, (3, 2)))
ax.set_yticks(y)
ax.set_yticklabels([lab[n] for n in order], fontsize=10)
ax.set_xlim(0, 1.0)
ax.set_xlabel("PR-AUC (single-day faults)")
fig.tight_layout(pad=0.3)
board_svg = svg(fig)

# (3) novelty: share of the unseen variety caught at 1 % and 5 % false alarms
c1, c5 = bean["caught at 1 % FA"], bean["caught at 5 % FA"]
dets = sorted(c5, key=c5.get, reverse=True)
blab = {"LOF (k=35, novelty)": "LOF\n(novelty)", "Elliptic envelope (MCD)": "Robust\nMahalanobis", "One-class SVM (nu=0.05)": "One-class\nSVM",
        "Isolation forest": "Isolation\nforest"}
fig, ax = plt.subplots(figsize=(4.4, 2.75))
x = np.arange(len(dets))
ax.bar(x - 0.2, [100 * c1[d] for d in dets], width=0.38, color="#B7C2C6", label="at 1 % false alarms")
ax.bar(x + 0.2, [100 * c5[d] for d in dets], width=0.38, color=TEAL, label="at 5 % false alarms")
for xi, d in zip(x, dets):
    ax.text(xi - 0.2, 100 * c1[d] + 1.5, f"{100 * c1[d]:.0f}", ha="center", fontsize=9.6)
    ax.text(xi + 0.2, 100 * c5[d] + 1.5, f"{100 * c5[d]:.0f}", ha="center", fontsize=9.6)
ax.set_xticks(x)
ax.set_xticklabels([blab[d] for d in dets], fontsize=9.8)
ax.set_ylabel("grains caught (%)")
ax.set_ylim(0, 100)
ax.legend(loc="upper right", fontsize=9.6, handlelength=1, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
bean_svg = svg(fig)

# (4) one threshold for the whole year vs a seasonal one (Tmax faults)
uni = [("global z > 3", a["auc_glob"]), ("robust z > 3.5", a["auc_rob"]), ("IQR fences", a["auc_iqr"]), ("climatology z > 3.5", a["auc_clim"])]
fig, ax = plt.subplots(figsize=(4.4, 1.5))
yy = np.arange(len(uni))[::-1]
ax.barh(yy, [v for _, v in uni], height=0.6, color=["#B7C2C6"] * 3 + [TEAL])
for yi, (_, v) in zip(yy, uni):
    ax.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=9.8)
ax.set_yticks(yy); ax.set_yticklabels([n for n, _ in uni], fontsize=10)
ax.set_xlim(0, 1); ax.set_xlabel("PR-AUC, Tmax faults")
fig.tight_layout(pad=0.3)
uni_svg = svg(fig)

css = f"""
.main {{ display: grid; grid-template-columns: 440px 840px 1fr; gap: 16px; align-items: stretch; height: 100%; }}
.mid {{ display: grid; grid-template-rows: auto 1fr; gap: 14px; }}
.two {{ display: grid; grid-template-columns: 400px 1fr; gap: 18px; align-items: start; margin-top: 4px; }}
.q {{ font-size: 15.5px; line-height: 1.38; margin-bottom: 6px; }}
.mt td {{ font-size: 14.2px; padding: 4.5px 4px; border-bottom: 1px solid #E8ECEA; vertical-align: top; line-height: 1.3; }}
.mt td:first-child {{ font-weight: 700; color: {GREEN}; width: 104px; }}
.mt .tests {{ color: {BLUE}; }}
.cap {{ font-size: 13.8px; line-height: 1.36; margin-top: 3px; }}
h4 {{ font-size: 14.5px; color: {INK}; margin: 8px 0 2px; }}
.chain td {{ font-size: 14.2px; padding: 5px 6px; border-bottom: 1px solid #E8ECEA; vertical-align: top; line-height: 1.3; }}
.chain td.n {{ font-weight: 700; font-size: 17px; color: {GREEN}; text-align: right; width: 54px; white-space: nowrap; }}
.chain tr.rej td.n {{ color: {RED}; }}
.chain tr.rev td.n {{ color: {GOLDTXT}; }}
.note {{ margin-top: 8px; padding: 7px 11px; background: #FBF6E6; border-left: 4px solid {GOLD}; font-size: 13.8px; line-height: 1.38; }}
.warn {{ margin-top: 8px; padding: 7px 11px; background: #F4F6F5; border-left: 4px solid {GREY}; font-size: 13.8px; line-height: 1.38; }}
.take {{ border-color: {GREEN}; border-width: 1.6px; }}
.take p {{ font-size: 16px; line-height: 1.45; }}
.lt td {{ font-size: 14px; padding: 4px 5px; border-bottom: 1px solid #E8ECEA; text-align: right; }}
.lt th {{ font-size: 12.8px; color: {GREY}; font-weight: 600; text-align: right; border-bottom: 1.5px solid {GREEN}; padding: 2px 5px 4px; line-height: 1.2; }}
.lt td:first-child, .lt th:first-child {{ text-align: left; }}
"""

body = f"""
<div class="main">
 <div class="panel">
  <div class="ph"><span class="num">1</span><span class="pt">Is this record normal?</span></div>
  <p class="q">An anomaly is a record that does not fit the normal pattern: a <b>sensor or entry error</b> to correct, or a <b>real event</b>
  (a cloudburst, an off-type grain) to act on. The detector depends on the kind of anomaly.</p>
  <table class="mt">
   <tr><td>Point</td><td>one odd value: <span class="tests">range and consistency rules; z, robust z (median, MAD), IQR fences, Grubbs; robust Mahalanobis (MCD)</span></td></tr>
   <tr><td>Contextual</td><td>odd for its season or place: <span class="tests">day-of-year climatology z-score</span></td></tr>
   <tr><td>Collective</td><td>odd as a run or shift: <span class="tests">run-length test (stuck sensor), CUSUM, Pettitt change-point</span></td></tr>
   <tr><td>Multivariate</td><td>odd combination: <span class="tests">k-NN distance, local outlier factor (LOF), isolation forest, one-class SVM, autoencoder</span></td></tr>
   <tr><td>Labels?</td><td>many labels: a classifier; only normal data: <b>novelty</b> detection; none: unsupervised</td></tr>
   <tr><td>Combine</td><td>put each detector's score on one scale (rank or robust z), then average: an <b>ensemble of detectors</b></td></tr>
  </table>
  <h4>Context matters: a +6 °C spike in August is a normal April day</h4>
  {uni_svg}
  <h4>Why accuracy misleads</h4>
  <p class="cap">In the station feed only {a['fault_day_pct']} % of days are faulty, so a detector that flags nothing is {a['trivial_acc']} % "accurate", and every
  detector has ROC-AUC ≥ {a['min_roc']}. Report <b>precision, recall, PR-AUC and precision@k</b>; PR-AUC's no-skill baseline is the anomaly share.</p>
  <h4>Validate without labels</h4>
  <p class="cap">Inject realistic synthetic faults into good data and count how many come back; ask an expert to review the top flags and a random sample.</p>
 </div>
 <div class="mid">
  <div class="panel">
   <div class="ph"><span class="num">2</span><span class="pt">Practical 1: quality control of a weather-station feed (GKVK)</span></div>
   <p class="q">Ten years of daily GKVK weather ({a['n_feed_days']} days, ERA5) with {a['n_fault_values']} documented synthetic faults on {a['n_fault_days']} days ({a['fault_day_pct']} %):
   can the detectors find them without throwing away real weather?</p>
   {feed_svg}
   <div class="two">
    <div><h4>Ranking single-day faults: PR-AUC</h4>{board_svg}<p class="cap small">Dashed line: no skill ({a['eval_prev']}, the fault share among {a['n_eval_days']:,} days). Gold: ensembles.</p></div>
    <div>
     <p class="cap" style="margin-top:6px"><b>Physical rules</b> flag {a['rule_flagged']} values at {a['rule_precision']} % precision, but {a['rule_missed']} of the {a['n_fault_values']} faulty values pass every rule.
     <b>Context matters:</b> for Tmax faults PR-AUC rises from {a['auc_glob']} (whole-year z) to {a['auc_clim']} (seasonal climatology z), which finds {a['clim_spikes']} of the {a['n_spikes']} spikes.
     The run test finds all {a['stuck_runs_true']} stuck-sensor runs. Best single detector: {a['best_single']}, PR-AUC {a['best_single_ap']}; the four-detector ensemble reaches {a['ens_z_ap']}
     without knowing in advance which detector suits the station.</p>
     <h4>The QC chain: flag → review → action</h4>
     <table class="chain">
      <tr class="rej"><td class="n">{a['qc_reject']}</td><td>faulty days <b>auto-rejected</b> (impossible values, original logged)</td></tr>
      <tr class="rev"><td class="n">{a['qc_review']}</td><td>days sent to a <b>reviewer</b>, {a['qc_review_true']} of them real faults ({a['qc_review_pct']} %): about {a['qc_review_per_year']} a year</td></tr>
      <tr><td class="n">{a['qc_note']}</td><td>days <b>accepted with a flag</b> that travels with the value</td></tr>
      <tr><td class="n">{a['qc_caught_pct']:g} %</td><td>of faulty days caught; {a['qc_missed']} small spikes slip through</td></tr>
     </table>
    </div>
   </div>
  </div>
  <div class="panel take"><div class="ph"><span class="num">4</span><span class="pt">Take-home</span></div>
   <p>Match the detector to the kind of anomaly: rules for impossible values, a <b>seasonal</b> z-score for contextual errors, run and change-point tests
   for collective ones, LOF or robust Mahalanobis for odd combinations. Rank with PR-AUC, not accuracy; combine detectors when you cannot know which is best;
   and remember that <b>a flag is a question, not a verdict</b>: delete only confirmed errors and keep the original in an audit log.</p></div>
 </div>
 <div class="panel">
  <div class="ph"><span class="num">3</span><span class="pt">Practical 2: seed-lot purity as novelty</span></div>
  <p class="q">Train only on known varieties, then flag grains that fit none of them. Dry Bean: {b['n_bean_train']:,} training grains of 6 varieties;
  {b['held_out']} is held out as the "foreign" variety ({b['n_lot_foreign']} of {b['n_lot']:,} grains in the test lot).</p>
  {bean_svg}
  <p class="cap">{b['bean_best']}: ROC-AUC {b['bean_best_roc']}, PR-AUC {b['bean_best_pr']}; it catches {b['bean_best_c1']} % of {b['held_out']} grains at 1 % false alarms and
  {b['bean_best_c5']} % at 5 %. The global {b['bean_worst'].lower()} catches only {b['bean_worst_c5']} % at 5 %.</p>
  <h4>In a 400-grain working sample with 8 foreign grains</h4>
  <table class="lt"><thead><tr><th>Alarm setting</th><th>foreign flagged</th><th>good flagged</th></tr></thead>
   <tbody><tr><td>1 % false alarms</td><td>{b['lab_c1']}</td><td>{b['lab_fa1']}</td></tr><tr><td>5 % false alarms</td><td>{b['lab_c5']}</td><td>{b['lab_fa5']}</td></tr></tbody></table>
  <div class="note">Use it to <b>prioritise</b> grains for an analyst's visual or DNA check, not to reject a lot on its own; recalibrate on the lab's own reference grains.</div>
  <h4>A real extreme is not an error</h4>
  <div class="warn">On the clean 1991–2025 ERA5 record the seasonal z-score still flags {a['era_flagged']} days (about {a['era_per_year']} a year), such as the wettest day,
  {a['wet1_date']} ({a['wet1_mm']} mm). Annual mean Tmax is +{a['cp_shift']} °C higher after {a['cp_year']} ({a['cp_before']} → {a['cp_after']} °C; Pettitt p = {a['pettitt_p']}): a change to report, not to delete.</div>
 </div>
</div>
"""

html = page("ICAR AIMLAR Winter School · Session 2 · Graphical abstract",
            "Anomaly detection: catch the errors, keep the real extremes",
            "Point, contextual and collective anomalies; statistical, density and isolation detectors and their ensemble, on weather-station QC and seed-lot purity",
            body, 1920, css)
render(html, "GA_Session2_Anomaly_Detection")
