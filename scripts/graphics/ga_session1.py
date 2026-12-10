"""Graphical abstract, Session 1: ensemble learning (Dry Bean seed grading + Las Rosas maize N trial)."""
import numpy as np
from ga_common import *

a, b = K1, K2
board = J(a, "board_json")
boot = J(a, "boot_json")
rej = J(a, "reject_json")
cv = J(b, "cv_json")
eo = J(b, "eonr_json")

# guard: the plotted tables agree with the quoted keys
assert abs(boot["vote"] - float(a["vote30_acc"])) < 0.05
assert abs(board["Stacking (3 models + logistic)"]["accuracy_%"] - float(a["best_acc"])) < 0.05
assert abs(board["Single deep tree"]["accuracy_%"] - float(a["deep_test_acc"])) < 0.05

mpl_style()
FAM = {"single tree": "#A7B1B5", "bagging family": TEAL, "boosting": BLUE, "combination": GOLD, "linear benchmark": GREEN}

# (1) 30 bootstrap trees vs their majority vote
fig, ax = plt.subplots(figsize=(4.4, 2.0))
tr = np.sort(np.array(boot["trees"]))
ax.scatter(tr, np.random.default_rng(1).uniform(-0.22, 0.22, len(tr)), s=26, color="#7F8C92", zorder=3)
ax.text(float(np.mean(tr)), 0.36, f"30 bootstrap trees\n{float(a['boot_min']):.1f}–{float(a['boot_max']):.1f} %", ha="center", va="bottom", fontsize=10.5, color=GREY)
ax.axvline(boot["vote"], color=GOLD, lw=3)
ax.text(boot["vote"] - 0.1, 0.0, f"their\nmajority\nvote\n{float(a['vote30_acc']):.1f} %", ha="right", va="center", fontsize=10.5, color=GOLDTXT, fontweight="bold")
ax.set_ylim(-0.45, 0.95)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlim(86.6, 91.9)
ax.set_xlabel("test accuracy (%), Dry Bean")
fig.tight_layout(pad=0.3)
crowd_svg = svg(fig)

# (1b) more trees vs more boosting rounds
tj = J(a, "trees_json")
fig, ax = plt.subplots(figsize=(4.4, 2.1))
for nm, col, lab in (("Random forest", TEAL, "random forest: trees"), ("HistGB (rounds)", BLUE, "gradient boosting: rounds")):
    xs = np.array([int(k) for k in tj[nm]]); ys = np.array(list(tj[nm].values()))
    ax.plot(xs, ys, "o-", color=col, lw=2, ms=4, label=lab)
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 200]); ax.set_xticklabels(["1", "3", "10", "30", "100", "200"])
ax.set_xlabel("number of trees / rounds")
ax.set_ylabel("test accuracy (%)")
ax.set_ylim(82, 93)
ax.annotate(f"peak {a['hgb_peak']} % at {a['hgb_peak_round']} rounds", (int(a["hgb_peak_round"]), float(a["hgb_peak"])), xytext=(10, 6),
            textcoords="offset points", fontsize=10, color=BLUE)
ax.legend(loc="lower right", fontsize=9.8, handlelength=1.4, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
trees_svg = svg(fig)

# (2) leaderboard
names = list(board.keys())
order = sorted(names, key=lambda n: board[n]["accuracy_%"])
short = {"Stacking (3 models + logistic)": "Stacking (3 + logistic)", "Gradient boosting (HistGB)": "Gradient boosting",
         "HistGB + early stopping": "HistGB + early stop", "Random forest (200 trees)": "Random forest",
         "Bagging (100 trees)": "Bagging", "Extra-Trees (200 trees)": "Extra-Trees", "AdaBoost (100 trees)": "AdaBoost",
         "Soft voting (3 models)": "Soft voting", "Hard voting (3 models)": "Hard voting", "Shallow tree (depth 3)": "Shallow tree"}
fig, ax = plt.subplots(figsize=(4.1, 3.75))
y = np.arange(len(order))
acc = [board[n]["accuracy_%"] for n in order]
ax.barh(y, acc, height=0.68, color=[FAM[board[n]["family"]] for n in order])
for yi, v in zip(y, acc):
    ax.text(v + 0.15, yi, f"{v:.1f}", va="center", fontsize=9.8, color=INK)
ax.set_yticks(y)
ax.set_yticklabels([short.get(n, n) for n in order], fontsize=10.2)
ax.set_xlim(78, 94.2)
ax.set_xlabel("test accuracy (%)")
from matplotlib.patches import Patch
fig.tight_layout(pad=0.3)
board_svg = svg(fig)

# (3) reject option: coverage vs accuracy of automatic grades
fig, ax = plt.subplots(figsize=(4.1, 2.75))
ax.plot(rej["cover"], rej["acc"], color=TEAL, lw=2.4)
tau = float(a["chosen_tau"])
i = int(np.argmin(np.abs(np.array(rej["tau"]) - tau)))
ax.plot(rej["cover"][i], rej["acc"][i], "o", color=GOLD, ms=8, mec=INK, mew=0.8, zorder=4)
ax.annotate(f"τ = {a['chosen_tau']}: {a['auto_pct']} % graded\nautomatically at {a['auto_acc']} %", (rej["cover"][i], rej["acc"][i]),
            xytext=(14, -48), textcoords="offset points", ha="left", va="top", fontsize=10.3, color=GOLDTXT,
            arrowprops=dict(arrowstyle="-", color=GOLD, lw=1.2))
ax.set_xlabel("grains graded automatically (%)")
ax.set_ylabel("accuracy (%)")
ax.invert_xaxis()
fig.tight_layout(pad=0.3)
reject_svg = svg(fig)

# (4) random vs blocked CV
models = ["Linear model", "Random forest", "Gradient boosting"]
r_rm = [next(c["RMSE_q_ha"] for c in cv if c["model"] == m and c["CV"].startswith("random")) for m in models]
b_rm = [next(c["RMSE_q_ha"] for c in cv if c["model"] == m and c["CV"].startswith("blocked")) for m in models]
assert abs(min(b_rm) - float(b["best_cv_rmse"])) < 0.01
fig, ax = plt.subplots(figsize=(4.6, 1.9))
yy = np.arange(3)
ax.barh(yy + 0.19, r_rm, height=0.36, color="#B7C2C6", label="random 5-fold CV (optimistic)")
ax.barh(yy - 0.19, b_rm, height=0.36, color=TEAL, label="blocked CV (6 field strips)")
for yi, v in zip(yy - 0.19, b_rm):
    ax.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=9.8)
ax.set_yticks(yy)
ax.set_yticklabels(["Linear", "Random forest", "Gradient boosting"], fontsize=10.3)
ax.set_xlim(7.5, 10.5)
ax.set_xlabel("RMSE of yield (q/ha)")
ax.legend(loc="lower center", fontsize=9.6, handlelength=1, borderaxespad=0.1, bbox_to_anchor=(0.42, 1.0), ncol=2, columnspacing=1)
fig.tight_layout(pad=0.3)
cv_svg = svg(fig)

# (5) averaged response curves and EONR per landscape position
grid = np.array(eo["grid"])
avg = eo["curves"]["Average of 3 models"]
TN = {"W": "west slope", "HT": "hilltop", "E": "east slope", "LO": "low area"}
TC = {"W": TEAL, "HT": GOLD, "E": BLUE, "LO": GREEN}
fig, ax = plt.subplots(figsize=(4.6, 2.55))
for t in ["LO", "W", "E", "HT"]:
    c = np.array(avg[t])
    ax.plot(grid, c, color=TC[t], lw=2.1, label=f"{TN[t]}: EONR {eo['eonr']['Average of 3 models'][t]:g}")
    e = eo["eonr"]["Average of 3 models"][t]
    ax.plot(e, np.interp(e, grid, c), "o", color=TC[t], ms=6.5, mec=INK, mew=0.7)
ax.set_xlabel("N rate (kg/ha)")
ax.set_ylabel("yield (q/ha)")
ax.legend(loc="lower right", fontsize=9.2, handlelength=1.2, borderaxespad=0.05, ncol=2, columnspacing=0.8)
ymin = min(min(v) for v in avg.values())
ymax = max(max(v) for v in avg.values())
ax.set_ylim(ymin - 0.35 * (ymax - ymin), ymax + 3)
fig.tight_layout(pad=0.3)
eonr_svg = svg(fig)

css = f"""
.main {{ display: grid; grid-template-columns: 450px 820px 1fr; gap: 16px; align-items: stretch; height: 100%; }}
.mid {{ display: grid; grid-template-rows: auto 1fr; gap: 14px; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }}
.q {{ font-size: 15.5px; line-height: 1.38; margin-bottom: 6px; }}
.mt td {{ font-size: 14.3px; padding: 4.5px 4px; border-bottom: 1px solid #E8ECEA; vertical-align: top; line-height: 1.3; }}
.mt td:first-child {{ font-weight: 700; color: {GREEN}; width: 128px; }}
.mt .fam {{ display: inline-block; width: 11px; height: 11px; margin-right: 6px; vertical-align: 0; }}
.cap {{ font-size: 13.8px; line-height: 1.36; margin-top: 3px; }}
.kv td {{ font-size: 14.3px; padding: 4px 0; border-bottom: 1px solid #E8ECEA; vertical-align: top; line-height: 1.3; }}
.kv td:first-child {{ color: {GREY}; width: 44%; padding-right: 8px; }}
.kv td:last-child {{ font-weight: 700; }}
h4 {{ font-size: 14.5px; color: {INK}; margin: 8px 0 1px; }}
.note {{ margin-top: 7px; padding: 6px 10px; background: #FBF6E6; border-left: 4px solid {GOLD}; font-size: 13.6px; line-height: 1.36; }}
.take {{ border-color: {GREEN}; border-width: 1.6px; }}
.take p {{ font-size: 16px; line-height: 1.45; }}
.leg {{ font-size: 12.8px; color: {GREY}; margin-top: 2px; }}
.sw {{ display: inline-block; width: 11px; height: 11px; margin-right: 4px; vertical-align: -1px; }}
.also {{ margin-top: 9px; padding: 7px 11px; background: #F4F6F5; font-size: 14px; line-height: 1.42; }}
.take p {{ font-size: 16px; line-height: 1.45; }}
"""

body = f"""
<div class="main">
 <div class="panel">
  <div class="ph"><span class="num">1</span><span class="pt">Why a crowd of models beats one</span></div>
  <p class="q">One deep tree learns its training grains perfectly ({a['deep_train_acc']} %) but grades new grains at only {a['deep_test_acc']} %:
  low bias, <b>high variance</b>. Averaging many different trees cancels much of that variance.</p>
  {crowd_svg}
  <p class="cap">The same 30 bootstrap trees, voting together, beat every one of them.</p>
  <h4>More trees never hurt; more boosting rounds can</h4>
  {trees_svg}
  <p class="cap">A forest levels off; boosting peaks and then overfits, so stop early.</p>
  <h4>The ensembles taught</h4>
  <table class="mt">
   <tr><td><span class="fam" style="background:{TEAL}"></span>Bagging, RF, Extra-Trees</td><td>deep trees on bootstrap samples, in parallel; reduce <b>variance</b>; out-of-bag error for free</td></tr>
   <tr><td><span class="fam" style="background:{BLUE}"></span>Boosting</td><td>AdaBoost, gradient boosting, XGBoost, LightGBM: small trees in sequence; reduce <b>bias</b></td></tr>
   <tr><td><span class="fam" style="background:{GOLD}"></span>Voting, stacking</td><td>combine <b>different</b> models: a fixed vote, or a meta-model on out-of-fold predictions</td></tr>
  </table>
 </div>
 <div class="mid">
  <div class="panel">
   <div class="ph"><span class="num">2</span><span class="pt">Practical 1: dry-bean seed grading with a reject option</span></div>
   <p class="q">Can an ensemble grade {a['n_beans']} grains of 7 varieties from 16 image shape features, and know when to ask a seed analyst?
   <span class="small">Koklu &amp; Ozkan 2020; {a['n_dup']} duplicate rows removed; {a['n_test']} test grains.</span></p>
   <div class="two">
    <div><h4>Test accuracy of 14 models</h4>{board_svg}
     <p class="leg">{"".join(f'<span class="sw" style="background:{c}"></span>{l} &nbsp;' for l, c in zip(["single tree", "bagging", "boosting", "combination", "logistic (benchmark)"], FAM.values()))}</p>
     <p class="cap">Bagging and boosting gain {a['gain_min']}–{a['gain_max']} points over one deep tree; best, stacking {a['best_acc']} % (κ {a['best_kappa']}).
     Plain logistic regression reaches {a['logit_acc']} %: differences of a few tenths are noise (SE ≈ {a['acc_se']} points).</p></div>
    <div><h4>Grade automatically only when the trees agree</h4>{reject_svg}
     <p class="cap">Vote share of the 200-tree forest as confidence: at τ = {a['chosen_tau']}, {a['auto_pct']} % of grains are graded automatically at
     {a['auto_acc']} % (target {a['target_acc']} %, set by the lab) and {a['manual_pct']} % go to an analyst. If the analyst grades those correctly,
     the system reaches {a['system_acc']} %, against {a['rf_vote_acc']} % for the forest alone.</p></div>
   </div>
  </div>
  <div class="panel take"><div class="ph"><span class="num">4</span><span class="pt">Take-home</span></div>
   <p>Ensembles turn many unstable models into one stable one: bagging and forests cut variance, boosting cuts bias, stacking combines different models.
   Here they lift seed grading from {a['deep_test_acc']} % to about {a['best_acc']} %, and the forest's <b>vote share</b> becomes a decision rule.
   Validate the way the model will be used (blocked CV for field data), compare with a simple benchmark, and state every economic assumption.</p>
   <div class="also"><b>Also in Practical 1.</b> The most frequent confusion is {a['pair_a']} vs {a['pair_b']} ({a['pair_n']} test grains, {a['pair_share']:g} % of the stacking errors);
   {a['worst_class']} is the hardest variety (recall {a['worst_recall']} %), {a['best_class']} the easiest ({a['best_recall']} %). Importance rankings disagree:
   impurity puts {a['imp_top']} first, permutation {a['perm_top']} (Spearman {str(a['imp_rank_r']).replace('-', '−')}), because size and shape features are correlated.</div></div>
 </div>
 <div class="panel">
  <div class="ph"><span class="num">3</span><span class="pt">Practical 2: maize yield and an N rate</span></div>
  <p class="q">Las Rosas on-farm N trial (3,443 yield-monitor points, 6 N rates, 4 landscape positions): predict yield honestly, then turn the ensemble's N response into an economic N rate.</p>
  <h4>Field data need blocked cross-validation</h4>
  {cv_svg}
  <p class="cap">Random CV is optimistic by {b['opt_min']}–{b['opt_max']} % in RMSE; with GPS coordinates as inputs, R² {b['geo_rand_r2']} (random) vs {b['geo_block_r2']} (blocked).
  Best honest model: {b['best_cv_model'].lower()}, RMSE {b['best_cv_rmse']} q/ha, R² {b['best_cv_r2']}.</p>
  <h4>Model-averaged N response → EONR (kg N/ha)</h4>
  {eonr_svg}
  <div class="note"><b>Teaching values, not advice.</b> The price ratio r = {b['ratio']} kg grain per kg N is an assumption, and EONR is very model-sensitive
  (hilltop {b['ht_min']:g}–{b['ht_max']:g} across single models), so the three models' curves are averaged. One uniform {b['uni_eonr']:g} kg N/ha is almost as good:
  variable rate adds only ~{b['vr_gain']} kg grain/ha.</div>
 </div>
</div>
"""

html = page("ICAR AIMLAR Winter School · Session 1 · Graphical abstract",
            "Ensemble learning: many models, one better decision",
            "Bagging, random forest, boosting, voting and stacking on real data: dry-bean seed grading with a reject option, and a maize N trial turned into an N rate",
            body, 1920, css)
render(html, "GA_Session1_Ensemble_Learning")
