"""Session 2 · Anomaly detection for agricultural research and decision support (2 notebooks)."""
from shared import C, FLOW, I, M, PAGES, SETUP, TEACH, X

META = {"ho": "s2", "label": "Session 2", "title": "Anomaly Detection", "page": "anomaly.html",
        "data_note": "Notebook 1: daily weather of the UAS GKVK campus, Bengaluru, 1991-2025 (ECMWF ERA5 reanalysis via "
                     "Open-Meteo; reanalysis, not the observatory register) and a 2016-2025 'station feed' made from it with "
                     "clearly documented **synthetic** faults (`s2_aws_feed.csv`, answer key `s2_fault_key.csv`). Notebook 2: "
                     "UCI Dry Bean dataset (Koklu & Ozkan 2020, CC BY 4.0), 13,611 grain images of 7 registered varieties."}

PAGE = PAGES + META["page"]
NOTEBOOKS, KEYS, CHECKS = {}, {}, {}

# ---------------------------------------------------------------------------------------------------- NB1
NOTEBOOKS["1"] = dict(
    file="S2_NB1_Weather_Station_QC", title="Quality control of an automatic weather-station feed", parts="rules, statistics, ML detectors, decisions",
    intro="""
An automatic weather station (AWS) at GKVK has sent ten years of daily data (2016-2025). Before anyone uses it for
an agromet advisory, a crop model or a research paper, someone must ask: **which values are wrong?** We build the
quality-control (QC) chain step by step, from simple physical rules to statistical and machine-learning detectors,
measure how many faults each step finds, and end with a QC table that says what to do with every flag.
""",
    cells=[
        SETUP(),
        M("## 1 · The station feed and its answer key"),
        M("""
The feed is the real ERA5 series for GKVK, 2016-2025, into which we have **injected faults on purpose** (spikes,
a stuck sensor, a °F spell, `-99` codes, swapped columns, impossible rain and humidity). Every injected fault is
listed in a separate **answer key**. Real data never come with such a key; injecting known faults into good data is
how detectors are *validated*: we can count how many faults a method finds (recall) and how many of its alarms are
real (precision). The script that made the feed (`s2_make_data.py`, fixed random seed) is in the downloads.
"""),
        FLOW("fault_injection", "Validating a detector with injected (synthetic) faults"),
        C('''
# The feed as a QC officer receives it, and the answer key (kept aside: detectors never see it)
feed = pd.read_csv(data_path("s2_aws_feed.csv"), parse_dates=["Date"]).set_index("Date")
fault_key = pd.read_csv(data_path("s2_fault_key.csv"), parse_dates=["Date"])
print(f"{len(feed):,} days from {feed.index.min().date()} to {feed.index.max().date()}")
feed.describe().round(1)
'''),
        I("""
The summary already shows trouble: the lowest Tmax is {{feed_tmax_min}} °C (a missing-value code), the highest Tmax is
{{feed_tmax_max}} °C and the highest Tmin {{feed_tmin_max}} °C (impossible in Bengaluru), RH reaches {{feed_rh_max}} %
and one day has {{feed_rain_max}} mm of rain. A table of means and standard deviations computed on such a feed is
already wrong before any analysis starts.
"""),
        C('''
# What was injected (we use the key only to SCORE the detectors)
fault_summary = (fault_key.groupby("fault_type")
                 .agg(values=("Date", "size"), days=("Date", "nunique"),
                      variables=("variable", lambda v: ", ".join(sorted(set(v)))))
                 .sort_values("values", ascending=False))
fault_summary
'''),
        I("""
{{n_fault_values}} values on {{n_fault_days}} days ({{fault_day_pct}} % of all days) are faulty. Anomalies are
**rare**: a detector that says "everything is fine" is {{trivial_acc}} % accurate and completely useless. That is why
we score detectors with precision and recall, never with accuracy.
"""),
        TEACH("""
Say clearly: *the faults are synthetic, the weather is real*. Ask the room which of the fault types they have seen
in their own station or survey data (most will know `-99`, typing errors and a stuck instrument). Point out that
"accuracy" is meaningless when {{trivial_acc}} % of the days are fine.
"""),
        C('''
# Look before you test: Tmax as received, and zoomed in to the normal range
tmax_spike_days = fault_key.loc[fault_key["fault_type"] == "tmax_spike", "Date"]
fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
axes[0].plot(feed.index, feed["Tmax_C"], lw=0.5, color="#1F5C8B")
axes[0].set_ylabel("Tmax (°C)")
axes[0].set_title("Tmax as received: the -99 codes and the °F spell dominate the scale")
axes[1].plot(feed.index, feed["Tmax_C"], lw=0.5, color="#1F5C8B")
axes[1].plot(tmax_spike_days, feed.loc[tmax_spike_days, "Tmax_C"], "x", color="#B03A2E", ms=7, label="injected spikes (from the key)")
axes[1].set_ylim(15, 42)
axes[1].set_ylabel("Tmax (°C)")
axes[1].set_title("Zoomed to 15-42 °C: the spikes hide inside the normal range")
axes[1].legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.show()
'''),
        M("## 2 · Rules first: physical range and internal consistency"),
        M("""
The cheapest and most reliable checks need no statistics: a value outside the physically possible range for the
site, or two values that contradict each other (Tmin above Tmax), is wrong. Every national weather service runs
these checks first. The limits below are set for GKVK; for another station, agree them with the agromet unit.
"""),
        C('''
RULES = {"Tmax_C": (5, 45), "Tmin_C": (0, 35), "RH_pct": (0, 100), "Rainfall_mm": (0, 300),
         "WindSpeed_kmph": (0, 150), "Sunshine_hr": (0, 13.5), "ET0_mm": (0, 15)}     # (lowest, highest) plausible at GKVK

reject = pd.DataFrame(False, index=feed.index, columns=feed.columns)
for var, (low, high) in RULES.items():
    reject[var] = (feed[var] < low) | (feed[var] > high)
swapped = (feed["Tmin_C"] > feed["Tmax_C"]) & ~reject["Tmax_C"] & ~reject["Tmin_C"]   # consistency: Tmin <= Tmax
reject.loc[swapped, ["Tmax_C", "Tmin_C"]] = True

# Score the rules against the answer key, value by value
fault_key["caught_by_rules"] = [bool(reject.loc[d, v]) for d, v in zip(fault_key["Date"], fault_key["variable"])]
key_pairs = set(zip(fault_key["Date"], fault_key["variable"]))
rule_flags = [(d, v) for v in reject.columns for d in reject.index[reject[v]]]
rule_hits = sum(p in key_pairs for p in rule_flags)
print(f"Rules flag {len(rule_flags)} values; {rule_hits} of them are injected faults "
      f"(precision {rule_hits / len(rule_flags):.0%}).")
fault_key.groupby("fault_type")["caught_by_rules"].mean().mul(100).round(0).rename("% caught by the rules").to_frame()
'''),
        I("""
The rules flag {{rule_flagged}} values and **every one of them is a real fault** (precision {{rule_precision}} %). They catch
all `-99` codes, the °F spell, the swapped columns, the impossible rain and RH > 100 %. But they catch **none** of the
spikes, RH dips and stuck sensors: {{rule_missed}} of the {{n_fault_values}} faulty values pass every rule. These need
statistics and context.
"""),
        M("## 3 · One threshold for the whole year: z-score, robust z-score and IQR"),
        M("""
Three classic univariate tests on Tmax, applied to the feed **as received**:

* **z-score**: z = (x − mean) / SD, flag |z| > 3.
* **robust (modified) z-score**: M = 0.6745 (x − median) / MAD, flag |M| > 3.5 (Iglewicz and Hoaglin). The median
  and the median absolute deviation (MAD) are not dragged by a few wild values.
* **Tukey's IQR fences**: flag x < Q1 − 1.5 IQR or x > Q3 + 1.5 IQR.
"""),
        C('''
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score

tmax = feed["Tmax_C"]
tmax_point_faults = fault_key[(fault_key["variable"] == "Tmax_C") & (fault_key["fault_type"] != "stuck_tmax")]
is_fault_tmax = feed.index.isin(tmax_point_faults["Date"])        # answer key for Tmax value errors
is_spike_tmax = feed.index.isin(tmax_spike_days)

z_global = (tmax - tmax.mean()) / tmax.std()
tmax_median = tmax.median()
tmax_mad = (tmax - tmax_median).abs().median()
z_robust = 0.6745 * (tmax - tmax_median) / tmax_mad
q1_t, q3_t = tmax.quantile([0.25, 0.75])
iqr_t = q3_t - q1_t
iqr_score = np.maximum(q1_t - tmax, tmax - q3_t) / iqr_t           # > 1.5 means outside the fences

def pr_row(flag, truth, spikes):
    """Flags, faults found, precision, recall, F1, and the share of the single-day spikes found."""
    flag = np.asarray(flag, dtype=bool)
    return {"flags": int(flag.sum()), "faults found": int((flag & truth).sum()),
            "precision": precision_score(truth, flag, zero_division=0), "recall": recall_score(truth, flag),
            "F1": f1_score(truth, flag), "spikes found": int((flag & spikes).sum())}

uni_table = pd.DataFrame({
    "global z > 3": pr_row(z_global.abs() > 3, is_fault_tmax, is_spike_tmax),
    "robust z > 3.5": pr_row(z_robust.abs() > 3.5, is_fault_tmax, is_spike_tmax),
    "IQR fences (1.5)": pr_row(iqr_score > 1.5, is_fault_tmax, is_spike_tmax)}).T
tmax_sd_after_rules = tmax.where(~reject["Tmax_C"]).std()
print(f"{is_fault_tmax.sum()} Tmax value faults, of which {is_spike_tmax.sum()} single-day spikes")
print(f"mean {tmax.mean():.1f} °C, SD {tmax.std():.1f} °C (SD after the rules: {tmax_sd_after_rules:.1f} °C) | "
      f"median {tmax_median:.1f} °C, 1.4826 x MAD {1.4826 * tmax_mad:.1f} °C")
uni_table.round(3)
'''),
        I("""
**Masking:** the `-99` codes and the °F readings inflate the SD of Tmax to {{tmax_sd_raw}} °C (it is {{tmax_sd_clean}} °C once
the rules have removed them), so the global z-score flags only the {{glob_flags}} grossest values and finds **{{glob_spikes}} of the
{{n_spikes}} spikes**. The robust z-score and the IQR fences are not fooled by the gross errors, but they flag genuinely hot
summer days: {{rob_fp}} and {{iqr_fp}} false alarms (precision {{rob_prec}} and {{iqr_prec}}), and they find {{rob_spikes}} and
{{iqr_spikes}} of the {{n_spikes}} spikes respectively. A spike of +6 °C in August is a normal April day: **one threshold for the whole year
cannot see it.**
"""),
        TEACH("""
Draw the bell curve on the board and add one −99: ask what happens to the mean and SD (both move, so the −99 "hides"
the other outliers: *masking*). Then ask what an April heat wave does to a whole-year threshold (*swamping*: genuine
days flagged). The 0.6745 in the robust z makes MAD comparable to an SD for normal data (0.6745 = 1/1.4826).
"""),
        M("## 4 · Context: compare each day with its own season"),
        M("""
A **contextual** anomaly is unusual *for its context*, here the time of year. For every day of the year we take all
values within ±15 days in all ten years (about 300 values), and compute their **median** and **robust SD** (1.4826 ×
MAD). The climatology z-score asks: how unusual is this value *for this time of year*? Because median and MAD are
robust, the faults in the feed barely affect the climatology they are judged against.
"""),
        FLOW("climatology_z", "A robust day-of-year climatology and the contextual z-score"),
        C('''
doy_feed = feed.index.dayofyear.to_numpy()

def robust_climatology(series, doy, half_window=15):
    """For every day of the year: median and robust SD (1.4826 x MAD) of all values within +-half_window days, all years."""
    values = series.to_numpy(dtype=float)
    centre, spread = np.full(367, np.nan), np.full(367, np.nan)
    for d in range(1, 367):
        dist = np.abs(doy - d)
        dist = np.minimum(dist, 365 - dist)                 # 31 December sits next to 1 January
        window = values[(dist <= half_window) & ~np.isnan(values)]
        centre[d] = np.median(window)
        spread[d] = 1.4826 * np.median(np.abs(window - centre[d]))
    return pd.Series(centre[doy], index=series.index), pd.Series(spread[doy], index=series.index)

clim_mid, clim_sd = robust_climatology(tmax, doy_feed)
z_clim = (tmax - clim_mid) / clim_sd
uni_table.loc["climatology z > 3.5"] = pr_row(z_clim.abs() > 3.5, is_fault_tmax, is_spike_tmax)
uni_table["PR-AUC"] = [average_precision_score(is_fault_tmax, s) for s in
                       (z_global.abs(), z_robust.abs(), iqr_score, z_clim.abs())]
uni_table.round(3)
'''),
        C('''
# One year of the feed against the global thresholds and the seasonal band
show_year = str(fault_key.loc[fault_key["fault_type"] == "tmax_spike", "Date"].dt.year.value_counts().idxmax())
yr = slice(show_year + "-01-01", show_year + "-12-31")
fig, ax = plt.subplots(figsize=(10, 4))
ax.fill_between(tmax.loc[yr].index, (clim_mid - 3.5 * clim_sd).loc[yr], (clim_mid + 3.5 * clim_sd).loc[yr],
                color="#8DB32A", alpha=0.25, label="seasonal band: median ± 3.5 robust SD")
ax.plot(tmax.loc[yr].index, tmax.loc[yr], lw=0.9, color="#1F5C8B", label="Tmax as received")
global_limits = (tmax.mean() - 3 * tmax.std(), tmax.mean() + 3 * tmax.std())
for lim in global_limits:
    ax.axhline(lim, color="#C0632B", ls="--", lw=1)
ax.plot([], [], color="#C0632B", ls="--", label="global z = ±3")
hit = (z_clim.abs() > 3.5).loc[yr]
ax.plot(tmax.loc[yr][hit].index, tmax.loc[yr][hit], "o", mfc="none", mec="#B03A2E", ms=9, label="climatology z flag")
ax.set_ylim(global_limits[0] - 2, global_limits[1] + 2)
ax.set_ylabel("Tmax (°C)")
ax.set_title(f"{show_year}: a spike of a few degrees leaves the seasonal band long before it reaches a global limit")
ax.legend(fontsize=8, loc="lower left", ncol=2)
plt.show()
'''),
        I("""
Judged against its own season, Tmax needs no global limit: the climatology z-score (> 3.5) finds **{{clim_spikes}} of the
{{n_spikes}} spikes**, recall {{clim_rec}} with precision {{clim_prec}}, and the PR-AUC (ranking quality, 1 = perfect) rises
from {{auc_glob}} (global z) and {{auc_rob}} (robust z) to **{{auc_clim}}**. The {{clim_fp}} remaining alarms are real days
that were unusual for their season (ERA5 contains no injected error on those days): they should go to a person for review,
not to the bin.
"""),
        X("Exercise 1", "Change the climatology window to **±7 days** and the cut-off to **3.0**. How do precision and recall of the climatology z-score change?",
          '''
mid_ex1, sd_ex1 = robust_climatology(tmax, doy_feed, half_window=____)
z_ex1 = (tmax - mid_ex1) / sd_ex1
pr_row(z_ex1.abs() > ____, is_fault_tmax, is_spike_tmax)
''', '''
for half, cut in [(15, 3.5), (7, 3.5), (15, 3.0), (7, 3.0)]:
    mid_ex1, sd_ex1 = robust_climatology(tmax, doy_feed, half_window=half)
    z_ex1 = (tmax - mid_ex1) / sd_ex1
    r = pr_row(z_ex1.abs() > cut, is_fault_tmax, is_spike_tmax)
    print(f"window ±{half:2d} d, cut {cut}: {r['flags']:3d} flags, precision {r['precision']:.2f}, recall {r['recall']:.2f}")
# A lower cut-off finds more faults but sends many more genuine days to review: the classic trade-off.
'''),
        M("## 5 · Collective anomalies: the stuck sensor"),
        M("""
A stuck sensor repeats the same, perfectly normal-looking value day after day. No single value is unusual, so
no point detector can see it: the anomaly is the **run**. We compare run lengths in the feed with the longest runs
in 25 earlier years of the same record (1991-2015, not part of the feed).
"""),
        C('''
def run_length(series):
    """Length of the run of identical consecutive values that each day belongs to."""
    run_id = (series != series.shift()).cumsum()
    return series.groupby(run_id).transform("size")

era = pd.read_csv(data_path("gkvk_weather_1991_2025.csv"), parse_dates=["Date"]).set_index("Date")
reference = era.loc["1991":"2015"]
longest_natural = {v: int(run_length(reference[v]).max()) for v in ["Tmax_C", "RH_pct"]}
print("longest run of identical values in 1991-2015:", longest_natural)

stuck_flag = pd.DataFrame({v: run_length(feed[v]) >= 5 for v in ["Tmax_C", "RH_pct"]})   # 5 or more identical days
stuck_key = fault_key[fault_key["fault_type"].str.startswith("stuck")]
flagged_runs = []
for v in stuck_flag:
    block = (stuck_flag[v] != stuck_flag[v].shift()).cumsum()
    for _, days in stuck_flag[v][stuck_flag[v]].groupby(block[stuck_flag[v]]):
        injected = stuck_key[(stuck_key["variable"] == v) & stuck_key["Date"].isin(days.index)]
        flagged_runs.append({"variable": v, "start": days.index[0].date(), "days": len(days),
                             "value": feed.loc[days.index[0], v], "injected run": injected["run_id"].iloc[0] if len(injected) else "none"})
stuck_table = pd.DataFrame(flagged_runs)
stuck_table
'''),
        I("""
In 25 years of reference data, Tmax never repeated the same value for more than {{run_tmax_ref}} days, and RH for more than
{{run_rh_ref}}. The rule "5 or more identical days" flags {{stuck_runs_flagged}} runs, and **{{stuck_runs_true}}** of them are the
{{n_stuck_runs}} injected stuck periods. By contrast, the climatology z-score flags only {{stuck_zclim_pct}} % of the stuck Tmax
days: a stuck value looks normal. Collective anomalies need their own test.
"""),
        M("## 6 · Several variables at once: multivariate detectors"),
        M("""
Some faults are visible only in combination: an RH dip on a wet day, a Tmin that does not fit the day's Tmax. We
describe every day by its **seasonal anomalies** (climatology z) of Tmax, Tmin, RH, wind and the day-night range
(DTR), after the rules have removed impossible values, and let four unsupervised detectors score each day:
**isolation forest**, **local outlier factor (LOF)**, the **elliptic envelope** (robust Mahalanobis distance, MCD) and the
**one-class SVM**. A simple baseline without ML is the largest absolute z of the day. Stuck-sensor days are left out
here (section 5 handles them); the target is the {{n_point_targets}} single-day faults (Tmax and Tmin spikes, RH dips).
"""),
        C('''
clean_feed = feed.mask(reject)                                       # rule-rejected values become missing
clean_feed["DTR"] = clean_feed["Tmax_C"] - clean_feed["Tmin_C"]
anomaly_vars = ["Tmax_C", "Tmin_C", "RH_pct", "WindSpeed_kmph", "DTR"]
anom = pd.DataFrame(index=feed.index)
for v in anomaly_vars:
    mid_v, sd_v = robust_climatology(clean_feed[v], doy_feed)
    anom[v] = (clean_feed[v] - mid_v) / sd_v

point_days = fault_key.loc[fault_key["fault_type"].isin(["tmax_spike", "tmin_spike", "rh_dip"]), "Date"]
eval_set = anom.dropna()
eval_set = eval_set[~eval_set.index.isin(stuck_key["Date"])]
y_eval = eval_set.index.isin(point_days).astype(int)
X_eval = eval_set.to_numpy()
print(f"{len(eval_set):,} days scored; {y_eval.sum()} of them carry a single-day fault ({y_eval.mean():.1%})")
'''),
        C('''
import time
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM

detectors = {
    "Isolation forest": IsolationForest(n_estimators=200, random_state=0),
    "LOF (k=35)": LocalOutlierFactor(n_neighbors=35),
    "Elliptic envelope (MCD)": EllipticEnvelope(support_fraction=0.9, random_state=0),
    "One-class SVM (nu=0.02)": OneClassSVM(nu=0.02, gamma="scale"),
}
detector_scores, fit_seconds = {}, {}
for name, det in detectors.items():
    t_start = time.time()
    if name.startswith("LOF"):
        det.fit(X_eval)
        detector_scores[name] = -det.negative_outlier_factor_        # higher = more anomalous
    else:
        detector_scores[name] = -det.fit(X_eval).score_samples(X_eval)
    fit_seconds[name] = time.time() - t_start
detector_scores["Largest |z| of the day (no ML)"] = np.abs(X_eval).max(axis=1)

def detector_board(scores, y):
    """PR-AUC, ROC-AUC and precision@k (k = number of true faults) for each score (higher = more anomalous)."""
    k = int(y.sum())
    rows = {}
    for name, s in scores.items():
        top = np.argsort(-s)[:k]
        rows[name] = {"PR-AUC": average_precision_score(y, s), "ROC-AUC": roc_auc_score(y, s), "precision@k": y[top].mean()}
    return pd.DataFrame(rows).T

board_single = detector_board(detector_scores, y_eval)
board_single["seconds"] = pd.Series(fit_seconds)
board_single.sort_values("PR-AUC", ascending=False).round(3)
'''),
        I("""
With only {{eval_prev_pct}} % of days faulty, a random ranking would have PR-AUC ≈ {{eval_prev}}. The best single detector is
**{{best_single}}** (PR-AUC {{best_single_ap}}; {{best_single_patk}} of its top {{n_point_targets}} days are real faults); the weakest
is {{worst_single}} (PR-AUC {{worst_single_ap}}). The simple "largest |z|" reaches {{maxz_ap}}. All ROC-AUC values are high
({{min_roc}} or more): ROC-AUC is flattered by the thousands of easy normal days, so for rare anomalies look at PR-AUC and
precision@k.
"""),
        TEACH("""
Ask before showing the table: *which detector will win?* Then stress that we only know the winner because we have
the answer key. On a new station without a key you would not know whether LOF or the isolation forest suits it,
which is the argument for the ensemble in the next section.
"""),
        X("Exercise 2", "LOF compares each day with its k nearest neighbours. Try k = 10, 35 and 100: which gives the highest PR-AUC?",
          '''
for k_lof in [10, 35, ____]:
    lof_ex2 = LocalOutlierFactor(n_neighbors=k_lof).fit(X_eval)
    print(k_lof, round(average_precision_score(y_eval, ____), 3))
''', '''
for k_lof in [10, 35, 100]:
    lof_ex2 = LocalOutlierFactor(n_neighbors=k_lof).fit(X_eval)
    print(f"k = {k_lof:3d}: PR-AUC {average_precision_score(y_eval, -lof_ex2.negative_outlier_factor_):.3f}")
# Small k reacts to tiny local clusters; large k approaches a global distance. Choose k with injected faults, as here.
'''),
        M("## 7 · An ensemble of detectors"),
        M("""
Detector scores live on different scales (path lengths, density ratios, distances), so they are first put on a
common scale, then combined. Two common choices: the **average rank** (each score becomes its rank between 0 and 1)
and the **average robust z** of each score (median and MAD of that detector's scores). We combine the four ML
detectors and compare with the single detectors.
"""),
        C('''
from scipy.stats import rankdata
ml_names = list(detectors)

def to_rank(s):
    return rankdata(s) / len(s)

def to_robust_z(s):
    m = np.median(s)
    return (s - m) / (1.4826 * np.median(np.abs(s - m)))

ensemble_scores = {
    "Ensemble: average rank": np.mean([to_rank(detector_scores[n]) for n in ml_names], axis=0),
    "Ensemble: average robust z": np.mean([to_robust_z(detector_scores[n]) for n in ml_names], axis=0),
}
board_all = pd.concat([board_single.drop(columns="seconds"), detector_board(ensemble_scores, y_eval)])
board_all = board_all.sort_values("PR-AUC", ascending=False)
board_all.round(3)
'''),
        C('''
from sklearn.metrics import precision_recall_curve
fig, ax = plt.subplots(figsize=(8, 4.6))
palette = ["#1F5C8B", "#1F7A6E", "#D4A017", "#6A4C93", "#8a979e", "#B03A2E", "#0F1D26"]
for (name, s), colour in zip({**detector_scores, **ensemble_scores}.items(), palette):
    prec, rec, _ = precision_recall_curve(y_eval, s)
    ax.plot(rec, prec, lw=2.4 if name.startswith("Ensemble") else 1.2, color=colour,
            ls="-" if name.startswith("Ensemble") else "--", label=f"{name} ({average_precision_score(y_eval, s):.2f})")
ax.axhline(y_eval.mean(), color="grey", lw=0.8, ls=":")
ax.set_xlabel("recall (share of faults found)")
ax.set_ylabel("precision (share of alarms that are faults)")
ax.set_title("Precision-recall curves (PR-AUC in brackets)")
ax.legend(fontsize=7.5, loc="upper right")
plt.show()
'''),
        I("""
{{ensemble_sentence}} The average-rank ensemble reaches {{ens_rank_ap}}: ranks squeeze the extreme tail, where the real faults
are, so averaging ranks loses the information "this day is *very* unusual". The ensemble is not magic: its value is
**safety**. Without an answer key you do not know which single detector suits your station; the robust-z ensemble is never
far from the best one and avoids the weak ones.
"""),
        M("## 8 · A real extreme is not an error: the original ERA5 record"),
        M("""
Now apply the contextual detector to the **original** ERA5 series, 1991-2025, which contains no injected faults.
Every day it flags is a genuinely unusual day. What does the QC officer do with them?
"""),
        C('''
era_doy = era.index.dayofyear.to_numpy()
era_z = pd.DataFrame(index=era.index)
for v in ["Tmax_C", "Tmin_C", "RH_pct"]:
    m_era, s_era = robust_climatology(era[v], era_doy)
    era_z[v] = (era[v] - m_era) / s_era
era_flagged_days = int((era_z.abs() > 3.5).any(axis=1).sum())
era_view = era[["Rainfall_mm", "Tmax_C", "Tmin_C", "RH_pct", "Sunshine_hr"]].copy()
era_view["most unusual"] = era_z.abs().idxmax(axis=1)
era_view["z"] = [era_z.loc[d, v] for d, v in zip(era_view.index, era_view["most unusual"])]
real_extremes = era_view.reindex(era_view["z"].abs().sort_values(ascending=False).index).head(8)
print(f"{era_flagged_days} of {len(era):,} days have |z| > 3.5 in Tmax, Tmin or RH (about {era_flagged_days / 35:.1f} per year)")
real_extremes.round(2)
'''),
        C('''
wettest = era["Rainfall_mm"].nlargest(5)
print("Five wettest days 1991-2025 (mm):", {d.date().isoformat(): v for d, v in wettest.items()})
era.loc[wettest.index[0] - pd.Timedelta(days=2): wettest.index[0] + pd.Timedelta(days=2),
        ["Rainfall_mm", "Tmax_C", "Tmin_C", "RH_pct", "Sunshine_hr"]]
'''),
        I("""
On a record with no injected errors the detector still flags {{era_flagged}} days, about {{era_per_year}} per year: that is the
**false-alarm floor** of any automatic check. The eight most unusual days fall into two groups: {{n_cold_wet}} cold, wet,
sunless days (Tmax far below normal under heavy cloud and rain) and {{n_clear_cold}} dry, sunny days with very cold nights (clear
skies let the ground lose heat), such as {{ext1_date}} with Tmin {{ext1_tmin}} °C (z = {{ext1_z}}). The wettest day, {{wet1_date}}
({{wet1_mm}} mm, almost twice the next-wettest {{wet2_mm}} mm), had Tmax {{wet1_tmax}} °C, RH {{wet1_rh}} % and
{{wet1_sun}} h of sunshine. Every variable tells the same story, so these are
**real extremes**, and they are exactly the days a pest model, a crop-insurance claim or a heat advisory must not lose.
**Flag ≠ delete**: a flag sends a value for review; only a confirmed error is removed, and the original is always kept.
"""),
        M("## 9 · A slow, collective change: CUSUM of annual mean Tmax"),
        M("""
Some anomalies are not single days but a **shift** in the level of the series: a new sensor, a moved station, or a
real change in climate. The **CUSUM** (cumulative sum of deviations from the long-term mean) turns a shift into a
"V": it falls while values are below the mean and rises once they are above it. The year at the bottom of the V is
the most likely change point; Pettitt's test gives an approximate p-value for it.
"""),
        C('''
annual_tmax = era["Tmax_C"].groupby(era.index.year).mean()
cusum = (annual_tmax - annual_tmax.mean()).cumsum()
change_year = int(cusum.abs().idxmax())                    # last year of the first segment
before, after = annual_tmax.loc[:change_year], annual_tmax.loc[change_year + 1:]

x_ann = annual_tmax.to_numpy()
n_ann = len(x_ann)
pettitt_u = np.array([np.sign(x_ann[t + 1:, None] - x_ann[None, :t + 1]).sum() for t in range(n_ann - 1)])
pettitt_k = np.abs(pettitt_u).max()
pettitt_p = min(1.0, 2 * np.exp(-6 * pettitt_k ** 2 / (n_ann ** 3 + n_ann ** 2)))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(annual_tmax.index, annual_tmax, "o-", color="#1F5C8B", ms=4)
axes[0].hlines([before.mean(), after.mean()], [before.index[0], after.index[0]], [before.index[-1], after.index[-1]],
               colors="#B03A2E", lw=2.5)
axes[0].set_title("Annual mean Tmax, GKVK (ERA5) and the two segment means")
axes[0].set_ylabel("°C")
axes[1].plot(cusum.index, cusum, "o-", color="#1F7A6E", ms=4)
axes[1].axvline(change_year, color="#B03A2E", ls="--")
axes[1].set_title(f"CUSUM: the turning point is {change_year}")
axes[1].set_ylabel("cumulative deviation (°C·years)")
plt.tight_layout()
plt.show()
print(f"1991-{change_year}: {before.mean():.2f} °C | {change_year + 1}-2025: {after.mean():.2f} °C | Pettitt p = {pettitt_p:.4f}")
'''),
        I("""
The CUSUM turns at **{{cp_year}}**: annual mean Tmax is {{cp_before}} °C in 1991-{{cp_year}} and {{cp_after}} °C afterwards, a shift
of +{{cp_shift}} °C (Pettitt p = {{pettitt_p}}). This collective anomaly is not an error to delete. In ERA5 it is consistent
with regional warming, although changes in the data assimilated by the reanalysis can also contribute; in a station
record the same picture would prompt a check of the station history (new sensor, relocation) and a homogeneity
adjustment, never deletion. For decisions it matters: thresholds and "normals" based on 1991-2010 are already too cool.
"""),
        M("## 10 · From flags to decisions: the QC table"),
        M("""
A detector produces flags; a QC system produces **decisions**. We combine everything into three actions:

* **AUTO-REJECT**: the value breaks a physical rule. Set it to missing, keep the original in an audit log.
* **REVIEW**: stuck run, seasonal |z| ≥ 4 in Tmax, Tmin or RH, or a detector-ensemble score in the top 2 % of days. A
  person checks it against neighbouring stations, the logbook or field notes.
* **ACCEPT, KEEP FLAG**: 3 ≤ |z| < 4. Used as is, but the flag travels with the value.
"""),
        FLOW("qc_actions", "Turning detector flags into QC actions"),
        C('''
ens_day = pd.Series(ensemble_scores["Ensemble: average robust z"], index=eval_set.index).reindex(feed.index)
review_cut = np.nanquantile(ens_day, 0.98)
season_z = anom[["Tmax_C", "Tmin_C", "RH_pct"]]
max_abs_z = season_z.abs().max(axis=1)

def reasons(day):
    out = [f"{v} breaks rule" for v in reject.columns if reject.loc[day, v]]
    out += [f"{v} stuck" for v in stuck_flag.columns if stuck_flag.loc[day, v]]
    if max_abs_z[day] >= 3:
        v = season_z.loc[day].abs().idxmax()
        out.append(f"{v} unusual for season (z = {season_z.loc[day, v]:+.1f})")
    if ens_day[day] >= review_cut:
        out.append("ensemble score top 2 %")
    return "; ".join(out)

qc = pd.DataFrame(index=feed.index)
qc["action"] = np.select(
    [reject.any(axis=1), stuck_flag.any(axis=1) | (max_abs_z >= 4) | (ens_day >= review_cut), max_abs_z >= 3],
    ["AUTO-REJECT", "REVIEW", "ACCEPT, KEEP FLAG"], default="ACCEPT")
flagged_days = qc.index[qc["action"] != "ACCEPT"]
qc["reason"] = ""
qc.loc[flagged_days, "reason"] = [reasons(d) for d in flagged_days]
qc["injected fault (key)"] = qc.index.isin(fault_key["Date"])          # only possible because faults are synthetic

qc_summary = qc.groupby("action").agg(days=("action", "size"), faulty_days=("injected fault (key)", "sum"))
qc_summary["share faulty %"] = 100 * qc_summary["faulty_days"] / qc_summary["days"]
qc_summary["per year"] = qc_summary["days"] / 10
qc_summary.round(1)
'''),
        C('''
# The flagged days, as the QC officer would see them (first rows), and a file for the station log
qc_log = qc.loc[flagged_days].join(feed)
qc_log.to_csv("s2_qc_flags.csv")
offer_download("s2_qc_flags.csv")
qc_log[["action", "reason", "Tmax_C", "Tmin_C", "RH_pct", "Rainfall_mm"]].head(12)
'''),
        I("""
Of the {{n_fault_days}} faulty days, the chain sends **{{qc_reject}}** to AUTO-REJECT (all of them real faults) and **{{qc_review}}**
days to REVIEW, of which {{qc_review_true}} ({{qc_review_pct}} %) are real faults: about {{qc_review_per_year}} review cases a year,
a workload one person can handle. {{qc_note}} days are accepted with a flag, and {{qc_missed}} faulty days ({{qc_missed_pct}} %)
slip through unflagged: small spikes that look like ordinary weather.

**Recommendation for the station:** run the physical and consistency rules automatically on every new record; run the
seasonal z-score, the stuck-run test and the detector ensemble daily and send their flags to a named reviewer; never
delete a flagged value without a reason in the log. **Limitations:** the faults here are synthetic and their mix is a
guess; thresholds (4, 2 %, 5 days) were chosen on this feed and must be re-checked on each station, ideally with
injected faults and a neighbouring station for comparison.
"""),
        TEACH("""
Close with the decision, not the algorithm: *who* reviews the REVIEW list, by *when*, and *what* is done with a
confirmed error? Ask an extension scientist how many false alarms a week they would tolerate before ignoring the
list altogether (alert fatigue). Show the downloaded CSV: this is what goes into the station log.
"""),
        X("Exercise 3", "The **spike test** compares a day with its neighbours instead of its season: r = x − median of the 3 days before and after. Compute a robust z of r for Tmax and its PR-AUC. Is it better than the climatology z?",
          '''
neighbours = pd.concat([tmax.shift(k) for k in [-3, -2, -1, 1, 2, 3]], axis=1).median(axis=1)
r_spike = tmax - ____
z_spike = (r_spike - r_spike.median()) / (1.4826 * (r_spike - r_spike.median()).abs().median())
print(average_precision_score(is_fault_tmax, z_spike.abs().fillna(0)), uni_table.loc["climatology z > 3.5", "PR-AUC"])
''', '''
neighbours = pd.concat([tmax.shift(k) for k in [-3, -2, -1, 1, 2, 3]], axis=1).median(axis=1)
r_spike = tmax - neighbours
z_spike = (r_spike - r_spike.median()) / (1.4826 * (r_spike - r_spike.median()).abs().median())
print(f"spike test PR-AUC {average_precision_score(is_fault_tmax, z_spike.abs().fillna(0)):.3f} | "
      f"climatology z PR-AUC {uni_table.loc['climatology z > 3.5', 'PR-AUC']:.3f}")
# Both use context (time of year vs neighbouring days); they catch partly different faults, so QC systems use both.
'''),
    ],
)

KEYS["1"] = {
    "feed_tmax_min": "feed['Tmax_C'].min()", "feed_tmax_max": "feed['Tmax_C'].max()", "feed_tmin_max": "feed['Tmin_C'].max()",
    "feed_rh_max": "int(feed['RH_pct'].max())", "feed_rain_max": "feed['Rainfall_mm'].max()",
    "n_feed_days": "f'{len(feed):,}'", "n_fault_values": "len(fault_key)", "n_fault_days": "fault_key['Date'].nunique()",
    "fault_day_pct": "round(100 * fault_key['Date'].nunique() / len(feed), 1)",
    "trivial_acc": "round(100 * (1 - fault_key['Date'].nunique() / len(feed)), 1)",
    "rule_flagged": "len(rule_flags)", "rule_precision": "round(100 * rule_hits / len(rule_flags))",
    "rule_missed": "int((~fault_key['caught_by_rules']).sum())",
    "n_spikes": "int(is_spike_tmax.sum())", "n_tmax_faults": "int(is_fault_tmax.sum())",
    "tmax_sd_raw": "round(tmax.std(), 1)", "tmax_sd_clean": "round(tmax_sd_after_rules, 1)",
    "glob_flags": "int(uni_table.loc['global z > 3', 'flags'])", "glob_spikes": "int(uni_table.loc['global z > 3', 'spikes found'])",
    "rob_fp": "int(uni_table.loc['robust z > 3.5', 'flags'] - uni_table.loc['robust z > 3.5', 'faults found'])",
    "iqr_fp": "int(uni_table.loc['IQR fences (1.5)', 'flags'] - uni_table.loc['IQR fences (1.5)', 'faults found'])",
    "rob_prec": "round(uni_table.loc['robust z > 3.5', 'precision'], 2)", "iqr_prec": "round(uni_table.loc['IQR fences (1.5)', 'precision'], 2)",
    "rob_spikes": "int(uni_table.loc['robust z > 3.5', 'spikes found'])", "iqr_spikes": "int(uni_table.loc['IQR fences (1.5)', 'spikes found'])",
    "glob_rec": "round(uni_table.loc['global z > 3', 'recall'], 2)",
    "clim_spikes": "int(uni_table.loc['climatology z > 3.5', 'spikes found'])",
    "clim_rec": "round(uni_table.loc['climatology z > 3.5', 'recall'], 2)", "clim_prec": "round(uni_table.loc['climatology z > 3.5', 'precision'], 2)",
    "clim_fp": "int(uni_table.loc['climatology z > 3.5', 'flags'] - uni_table.loc['climatology z > 3.5', 'faults found'])",
    "auc_glob": "round(uni_table.loc['global z > 3', 'PR-AUC'], 2)", "auc_rob": "round(uni_table.loc['robust z > 3.5', 'PR-AUC'], 2)",
    "auc_iqr": "round(uni_table.loc['IQR fences (1.5)', 'PR-AUC'], 2)", "auc_clim": "round(uni_table.loc['climatology z > 3.5', 'PR-AUC'], 2)",
    "run_tmax_ref": "longest_natural['Tmax_C']", "run_rh_ref": "longest_natural['RH_pct']",
    "stuck_runs_flagged": "len(stuck_table)", "stuck_runs_true": "int((stuck_table['injected run'] != 'none').sum())",
    "n_stuck_runs": "stuck_key['run_id'].nunique()",
    "stuck_zclim_pct": "round(100 * (z_clim.abs() > 3.5)[feed.index.isin(stuck_key.loc[stuck_key.variable == 'Tmax_C', 'Date'])].mean())",
    "n_point_targets": "int(y_eval.sum())", "n_eval_days": "len(eval_set)",
    "eval_prev_pct": "round(100 * y_eval.mean(), 1)", "eval_prev": "round(y_eval.mean(), 3)",
    "best_single": "board_single['PR-AUC'].idxmax()", "best_single_ap": "round(board_single['PR-AUC'].max(), 2)",
    "best_single_patk": "f\"{board_single.loc[board_single['PR-AUC'].idxmax(), 'precision@k']:.0%}\"",
    "worst_single": "board_single['PR-AUC'].idxmin()", "worst_single_ap": "round(board_single['PR-AUC'].min(), 2)",
    "maxz_ap": "round(board_single.loc['Largest |z| of the day (no ML)', 'PR-AUC'], 2)",
    "min_roc": "round(board_single['ROC-AUC'].min(), 2)",
    "ens_rank_ap": "round(board_all.loc['Ensemble: average rank', 'PR-AUC'], 2)",
    "ens_z_ap": "round(board_all.loc['Ensemble: average robust z', 'PR-AUC'], 2)",
    "ens_z_rank": "int(list(board_all.index).index('Ensemble: average robust z')) + 1",
    "ensemble_sentence": "(lambda b, s: f\"The average-robust-z ensemble reaches PR-AUC {b.loc['Ensemble: average robust z', 'PR-AUC']:.2f}, \" + "
                         "(\"the best of all scores.\" if b.index[0] == 'Ensemble: average robust z' else "
                         "f\"second only to {b.index[0]} (PR-AUC {b['PR-AUC'].iloc[0]:.2f}), and better than {sum(s['PR-AUC'] < b.loc['Ensemble: average robust z', 'PR-AUC'])} of the {len(s)} single scores.\" "
                         "if list(b.index).index('Ensemble: average robust z') == 1 else "
                         "f\"better than {sum(s['PR-AUC'] < b.loc['Ensemble: average robust z', 'PR-AUC'])} of the {len(s)} single scores.\"))(board_all, board_single)",
    "era_flagged": "era_flagged_days", "era_per_year": "round(era_flagged_days / 35, 1)",
    "n_cold_wet": "int(((real_extremes['most unusual'] == 'Tmax_C') & (real_extremes['z'] < 0) & (real_extremes['Rainfall_mm'] > 5) & (real_extremes['Sunshine_hr'] < 1)).sum())",
    "n_clear_cold": "int(((real_extremes['most unusual'] == 'Tmin_C') & (real_extremes['z'] < 0) & (real_extremes['Rainfall_mm'] == 0) & (real_extremes['Sunshine_hr'] > 10)).sum())",
    "ext1_date": "real_extremes[real_extremes['most unusual'] == 'Tmin_C'].index[0].date().isoformat()",
    "ext1_tmin": "real_extremes[real_extremes['most unusual'] == 'Tmin_C']['Tmin_C'].iloc[0]",
    "ext1_z": "f\"{real_extremes[real_extremes['most unusual'] == 'Tmin_C']['z'].iloc[0]:+.1f}\"",
    "wet1_date": "wettest.index[0].date().isoformat()", "wet1_mm": "wettest.iloc[0]", "wet2_mm": "wettest.iloc[1]",
    "wet1_tmax": "era.loc[wettest.index[0], 'Tmax_C']", "wet1_sun": "era.loc[wettest.index[0], 'Sunshine_hr']",
    "wet1_rh": "int(era.loc[wettest.index[0], 'RH_pct'])",
    "cp_year": "change_year", "cp_before": "round(before.mean(), 2)", "cp_after": "round(after.mean(), 2)",
    "cp_shift": "round(after.mean() - before.mean(), 2)", "pettitt_p": "f'{pettitt_p:.3f}'",
    "qc_reject": "int(qc_summary.loc['AUTO-REJECT', 'days'])", "qc_review": "int(qc_summary.loc['REVIEW', 'days'])",
    "qc_review_true": "int(qc_summary.loc['REVIEW', 'faulty_days'])", "qc_review_pct": "round(qc_summary.loc['REVIEW', 'share faulty %'])",
    "qc_review_per_year": "round(qc_summary.loc['REVIEW', 'per year'], 1)",
    "qc_note": "int(qc_summary.loc['ACCEPT, KEEP FLAG', 'days'])",
    "qc_missed": "int(qc_summary.loc['ACCEPT', 'faulty_days'])",
    "qc_missed_pct": "round(100 * qc_summary.loc['ACCEPT', 'faulty_days'] / fault_key['Date'].nunique(), 1)",
    "qc_caught_pct": "round(100 * (1 - qc_summary.loc['ACCEPT', 'faulty_days'] / fault_key['Date'].nunique()), 1)",
    # data for the Part C explorers
    "ens_json": "json.dumps({'s': [round(float(v), 3) for v in ensemble_scores['Ensemble: average robust z']], 'y': [int(v) for v in y_eval]})",
    "board_json": "board_all.round(4).to_json()",
}
CHECKS["1"] = [
    "rule_hits == len(rule_flags)",
    "uni_table.loc['global z > 3', 'spikes found'] <= 2",
    "uni_table.loc['robust z > 3.5', 'precision'] < 0.6 and uni_table.loc['IQR fences (1.5)', 'precision'] < 0.6",
    "uni_table.loc['robust z > 3.5', 'spikes found'] <= 3 and uni_table.loc['IQR fences (1.5)', 'spikes found'] <= 5",
    "uni_table['PR-AUC'].idxmax() == 'climatology z > 3.5'",
    "uni_table.loc['climatology z > 3.5', 'spikes found'] >= 15",
    "uni_table.loc['climatology z > 3.5', 'flags'] > uni_table.loc['climatology z > 3.5', 'faults found']",
    "tmax.std() > 1.5 * tmax_sd_after_rules",
    "(stuck_table['injected run'] != 'none').sum() == stuck_key['run_id'].nunique()",
    "(z_clim.abs() > 3.5)[feed.index.isin(stuck_key.loc[stuck_key.variable == 'Tmax_C', 'Date'])].mean() < 0.2",
    "board_single['ROC-AUC'].min() > 0.85",
    "board_single.loc['Largest |z| of the day (no ML)', 'PR-AUC'] < board_single['PR-AUC'].max()",
    "board_all.loc['Ensemble: average rank', 'PR-AUC'] < board_all.loc['Ensemble: average robust z', 'PR-AUC']",
    "board_all.loc['Ensemble: average robust z', 'PR-AUC'] > board_single['PR-AUC'].median()",
    "(((real_extremes['most unusual'] == 'Tmax_C') & (real_extremes['z'] < 0) & (real_extremes['Rainfall_mm'] > 5) & (real_extremes['Sunshine_hr'] < 1)) | ((real_extremes['most unusual'] == 'Tmin_C') & (real_extremes['z'] < 0) & (real_extremes['Rainfall_mm'] == 0) & (real_extremes['Sunshine_hr'] > 10))).all()",
    "era.loc[wettest.index[0], 'Sunshine_hr'] < 1 and era.loc[wettest.index[0], 'RH_pct'] > 85 and wettest.iloc[0] > 1.8 * wettest.iloc[1]",
    "after.mean() > before.mean() and pettitt_p < 0.05",
    "qc_summary.loc['AUTO-REJECT', 'faulty_days'] == qc_summary.loc['AUTO-REJECT', 'days']",
    "qc_summary.loc['REVIEW', 'share faulty %'] > 50",
    "qc_summary.loc['ACCEPT', 'faulty_days'] / fault_key['Date'].nunique() < 0.1",
]

# ---------------------------------------------------------------------------------------------------- NB2
NOTEBOOKS["2"] = dict(
    file="S2_NB2_Seed_Lot_Novelty", title="Novelty detection for seed-lot purity (Dry Bean)", parts="real labels, no injected faults",
    intro="""
A seed-testing laboratory photographs grains and measures their shape. Its reference library contains the varieties
it handles every day. Can a detector trained **only on those regular varieties** raise an alarm when grains of a
variety it has **never seen** turn up in a lot? This is **novelty detection** (semi-supervised: we train on normal
grains only), and here the labels are real: no synthetic faults.
""",
    cells=[
        SETUP(),
        M("## 1 · The grains and the question"),
        M("""
The UCI Dry Bean data hold 13,611 grain images of seven registered Turkish varieties, each described by 16 shape
features. We drop the 68 exact duplicate rows and use eight features that are not simple copies of each other
(size, elongation, shape regularity), on a log scale so that big and small grains are treated alike.
"""),
        C('''
beans = pd.read_csv(data_path("dry_bean.csv"))
n_raw = len(beans)
beans = beans.drop_duplicates().reset_index(drop=True)
bean_features = ["Area", "AspectRation", "Eccentricity", "Extent", "Solidity", "roundness", "Compactness", "ShapeFactor1"]
print(f"{n_raw:,} rows, {n_raw - len(beans)} exact duplicates removed -> {len(beans):,} grains")
beans.groupby("Class")[bean_features].median().round(3)
'''),
        FLOW("novelty_lab", "Novelty detection: train on known varieties, flag the unknown"),
        M("## 2 · Which variety should play the intruder?"),
        M("""
If the unseen variety is very different (for example the huge BOMBAY bean), any detector finds it and we learn
nothing. A quick screen: hold out each variety in turn, train a local outlier factor (LOF) on the other six, and
see how well it separates the held-out grains (ROC-AUC, 1 = perfect, 0.5 = guessing).
"""),
        C('''
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score, average_precision_score

def log_scaled(train_part, *others):
    scaler = StandardScaler().fit(np.log(train_part[bean_features]))
    return [scaler.transform(np.log(d[bean_features])) for d in (train_part, *others)]

screen = {}
for variety in sorted(beans["Class"].unique()):
    known = beans[beans["Class"] != variety].sample(3000, random_state=1)
    known_test = beans[beans["Class"] != variety].drop(known.index).sample(1000, random_state=1)
    unknown = beans[beans["Class"] == variety].sample(min(500, (beans["Class"] == variety).sum()), random_state=1)
    Xk, Xkt, Xu = log_scaled(known, known_test, unknown)
    lof_screen = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(Xk)
    s = -lof_screen.score_samples(np.vstack([Xkt, Xu]))
    screen[variety] = roc_auc_score(np.r_[np.zeros(len(Xkt)), np.ones(len(Xu))], s)
screen_table = pd.Series(screen, name="ROC-AUC when held out").sort_values()
screen_table.round(3).to_frame()
'''),
        I("""
BOMBAY is found almost perfectly (ROC-AUC {{screen_bombay}}): too easy. We hold out **{{held_out}}** (ROC-AUC {{screen_held}} in the
screen): a large-seeded variety whose size overlaps CALI and whose shape overlaps SIRA and DERMASON, so the task is
realistic but not trivial: hard enough that the detectors disagree, easy enough that a lab could act on the result.
{{hardest_variety}} is the hardest to spot (ROC-AUC {{screen_hardest}}); you will try it in Exercise 4.
"""),
        M("## 3 · Train on the regular varieties, test on a lot with 5 % foreign grains"),
        M("""
The six regular varieties are split into **training** (60 %), **calibration** (20 %, to set alarm thresholds) and
**test** (20 %) grains. The test lot gets 5 % foreign grains of the held-out variety. Detectors never see a foreign
grain during training. The alarm threshold is set so that only 1 % (or 5 %) of the *calibration* grains of known
varieties raise an alarm: that is the false-alarm rate the lab accepts.
"""),
        C('''
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM

HELD_OUT = "BARBUNYA"
known_beans = beans[beans["Class"] != HELD_OUT]
foreign_beans = beans[beans["Class"] == HELD_OUT]
bean_train, bean_rest = train_test_split(known_beans, test_size=0.4, random_state=0, stratify=known_beans["Class"])
bean_cal, bean_test = train_test_split(bean_rest, test_size=0.5, random_state=0, stratify=bean_rest["Class"])
foreign_in_lot = foreign_beans.sample(int(round(len(bean_test) * 0.05 / 0.95)), random_state=0)
lot = pd.concat([bean_test, foreign_in_lot])
y_lot = (lot["Class"] == HELD_OUT).to_numpy().astype(int)
X_train, X_cal, X_lot, X_foreign = log_scaled(bean_train, bean_cal, lot, foreign_beans)
print(f"train {len(bean_train):,} | calibration {len(bean_cal):,} | test lot {len(lot):,} grains, "
      f"of which {y_lot.sum()} foreign ({y_lot.mean():.1%}) | all {HELD_OUT} grains: {len(foreign_beans):,}")
'''),
        C('''
novelty_detectors = {
    "Isolation forest": IsolationForest(n_estimators=200, random_state=0),
    "LOF (k=35, novelty)": LocalOutlierFactor(n_neighbors=35, novelty=True),
    "Elliptic envelope (MCD)": EllipticEnvelope(support_fraction=0.9, random_state=0),
    "One-class SVM (nu=0.05)": OneClassSVM(nu=0.05, gamma="scale"),
}
svm_rows = np.random.default_rng(0).choice(len(X_train), 3000, replace=False)   # SVM: 3,000 grains keep it fast
bean_rows, bean_scores = {}, {}
for name, det in novelty_detectors.items():
    det.fit(X_train[svm_rows] if name.startswith("One-class") else X_train)
    s_cal, s_lot, s_foreign = (-det.score_samples(X) for X in (X_cal, X_lot, X_foreign))
    thr1, thr5 = np.quantile(s_cal, 0.99), np.quantile(s_cal, 0.95)    # thresholds from known grains only
    bean_scores[name] = s_lot
    bean_rows[name] = {"ROC-AUC": roc_auc_score(y_lot, s_lot), "PR-AUC": average_precision_score(y_lot, s_lot),
                       "caught at 1 % FA": np.mean(s_foreign > thr1), "caught at 5 % FA": np.mean(s_foreign > thr5),
                       "FA rate on test (5 % target)": np.mean(s_lot[y_lot == 0] > thr5)}
bean_board = pd.DataFrame(bean_rows).T.sort_values("PR-AUC", ascending=False)
bean_board.round(3)
'''),
        I("""
**{{bean_best}}** separates the foreign {{held_out}} grains best: ROC-AUC {{bean_best_roc}}, PR-AUC {{bean_best_pr}}, and at a 1 % false-alarm
rate it catches **{{bean_best_c1}} %** of them ({{bean_best_c5}} % at 5 %). The global detectors do worse: {{bean_worst}} catches only
{{bean_worst_c5}} % at 5 % false alarms. The thresholds set on calibration grains hold on new grains: the false-alarm rate on the test
lot is {{bean_fa_min}}-{{bean_fa_max}} % for a 5 % target. The {{held_out}} grains are not far from the known varieties as a whole; they sit in a
gap *between* them, which a local-density method such as LOF sees best.
"""),
        C('''
# Where do the foreign grains sit? Size against roundness, and the LOF scores
best_bean = bean_board.index[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for variety, colour in zip(sorted(known_beans["Class"].unique()), ["#1F5C8B", "#8a979e", "#1F7A6E", "#D4A017", "#6A4C93", "#5B8C1A"]):
    part = bean_test[bean_test["Class"] == variety]
    axes[0].scatter(part["Area"], part["roundness"], s=4, alpha=0.4, color=colour, label=variety)
axes[0].scatter(foreign_in_lot["Area"], foreign_in_lot["roundness"], s=14, color="#B03A2E", marker="x", label=HELD_OUT + " (foreign)")
axes[0].set_xscale("log")
axes[0].set_xlabel("grain area (pixels, log scale)")
axes[0].set_ylabel("roundness")
axes[0].legend(fontsize=7, markerscale=2)
axes[0].set_title("Test lot: known varieties and foreign grains")
bins = np.linspace(np.quantile(bean_scores[best_bean], 0.001), np.quantile(bean_scores[best_bean], 0.999), 60)
axes[1].hist(bean_scores[best_bean][y_lot == 0], bins=bins, density=True, alpha=0.6, color="#1F5C8B", label="known varieties")
axes[1].hist(bean_scores[best_bean][y_lot == 1], bins=bins, density=True, alpha=0.6, color="#B03A2E", label=HELD_OUT)
axes[1].set_xlabel(f"anomaly score: {best_bean}")
axes[1].set_title("Scores of known and foreign grains")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
'''),
        M("## 4 · What it means for the seed-testing lab"),
        C('''
# A working sample of 400 grains from a lot with 2 % admixture of the unknown variety
n_grains, admixture = 400, 0.02
n_foreign = n_grains * admixture
lab = []
for fa in (0.01, 0.05):
    caught = bean_board.loc[best_bean, f"caught at {fa:.0%} FA".replace("%", " %")]
    lab.append({"alarm setting": f"{fa:.0%} false alarms", "foreign grains in sample": n_foreign,
                "foreign grains flagged": round(n_foreign * caught, 1),
                "good grains flagged": round((n_grains - n_foreign) * fa, 1)})
lab_table = pd.DataFrame(lab).set_index("alarm setting")
lab_table
'''),
        I("""
In a 400-grain working sample with 2 % admixture (8 foreign grains), {{bean_best}} at the 1 % setting flags about
**{{lab_c1}}** of the 8 foreign grains and about {{lab_fa1}} good grains; at the 5 % setting about {{lab_c5}} foreign and {{lab_fa5}} good
grains. **Decision support:** use the detector to *prioritise* grains for an analyst's visual or DNA check, not to
reject lots on its own. **Limitations:** one held-out variety, image features from one camera set-up (Koklu & Ozkan 2020),
and grains of the *same* variety from another season or location may also look "novel": recalibrate the threshold on
the lab's own reference grains before use.
"""),
        TEACH("""
Ask the seed-technology participants what an acceptable false-alarm rate is in their lab (each alarm costs an
analyst's time). Show that the *same* detector gives very different catch rates at 1 % and 5 %: the threshold is a
management decision, not a statistical one.
"""),
        X("Exercise 4", "Hold out **CALI**, the hardest variety in the screen, instead of BARBUNYA. What share of CALI grains does LOF catch at 5 % false alarms, compared with BARBUNYA?",
          '''
held_ex4 = "____"
known_ex4 = beans[beans["Class"] != held_ex4]
tr_ex4, rest_ex4 = train_test_split(known_ex4, test_size=0.4, random_state=0, stratify=known_ex4["Class"])
cal_ex4 = train_test_split(rest_ex4, test_size=0.5, random_state=0, stratify=rest_ex4["Class"])[0]
Xtr_ex4, Xcal_ex4, Xf_ex4 = log_scaled(tr_ex4, cal_ex4, beans[beans["Class"] == held_ex4])
lof_ex4 = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(Xtr_ex4)
thr_ex4 = np.quantile(-lof_ex4.score_samples(Xcal_ex4), ____)
print(np.mean(-lof_ex4.score_samples(Xf_ex4) > thr_ex4))
''', '''
held_ex4 = "CALI"
known_ex4 = beans[beans["Class"] != held_ex4]
tr_ex4, rest_ex4 = train_test_split(known_ex4, test_size=0.4, random_state=0, stratify=known_ex4["Class"])
cal_ex4 = train_test_split(rest_ex4, test_size=0.5, random_state=0, stratify=rest_ex4["Class"])[0]
Xtr_ex4, Xcal_ex4, Xf_ex4 = log_scaled(tr_ex4, cal_ex4, beans[beans["Class"] == held_ex4])
lof_ex4 = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(Xtr_ex4)
thr_ex4 = np.quantile(-lof_ex4.score_samples(Xcal_ex4), 0.95)
print(f"LOF catches {np.mean(-lof_ex4.score_samples(Xf_ex4) > thr_ex4):.0%} of CALI grains at 5 % false alarms "
      f"(BARBUNYA: {bean_board.loc['LOF (k=35, novelty)', 'caught at 5 % FA']:.0%})")
'''),
        X("Exercise 5", "A narrower 'normal': train LOF on **DERMASON grains only** (one declared variety, as in a real purity test) and measure how many **SIRA** grains (its closest neighbour) it flags at 5 % false alarms.",
          '''
derm = beans[beans["Class"] == "DERMASON"]
derm_train, derm_cal = train_test_split(derm, test_size=0.3, random_state=0)
Xd_train, Xd_cal, X_sira = log_scaled(derm_train, derm_cal, beans[beans["Class"] == "____"])
lof_ex5 = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(Xd_train)
thr_ex5 = np.quantile(-lof_ex5.score_samples(Xd_cal), ____)
print(np.mean(-lof_ex5.score_samples(X_sira) > thr_ex5))
''', '''
derm = beans[beans["Class"] == "DERMASON"]
derm_train, derm_cal = train_test_split(derm, test_size=0.3, random_state=0)
Xd_train, Xd_cal, X_sira = log_scaled(derm_train, derm_cal, beans[beans["Class"] == "SIRA"])
lof_ex5 = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(Xd_train)
thr_ex5 = np.quantile(-lof_ex5.score_samples(Xd_cal), 0.95)
print(f"LOF trained on DERMASON flags {np.mean(-lof_ex5.score_samples(X_sira) > thr_ex5):.0%} of SIRA grains at 5 % false alarms")
# A detector for one declared variety is much sharper than one for 'any known variety'.
'''),
    ],
)

KEYS["2"] = {
    "held_out": "HELD_OUT", "screen_bombay": "round(screen_table['BOMBAY'], 3)", "screen_held": "round(screen_table[HELD_OUT], 3)",
    "hardest_variety": "screen_table.index[0]", "screen_hardest": "round(screen_table.iloc[0], 3)",
    "n_bean_train": "len(bean_train)", "n_lot": "len(lot)", "n_lot_foreign": "int(y_lot.sum())",
    "bean_best": "bean_board.index[0]", "bean_best_roc": "round(bean_board['ROC-AUC'].iloc[0], 3)",
    "bean_best_pr": "round(bean_board['PR-AUC'].iloc[0], 3)",
    "bean_best_c1": "round(100 * bean_board['caught at 1 % FA'].iloc[0])", "bean_best_c5": "round(100 * bean_board['caught at 5 % FA'].iloc[0])",
    "bean_worst": "bean_board['caught at 5 % FA'].idxmin()", "bean_worst_c5": "round(100 * bean_board['caught at 5 % FA'].min())",
    "bean_fa_min": "round(100 * bean_board['FA rate on test (5 % target)'].min(), 1)",
    "bean_fa_max": "round(100 * bean_board['FA rate on test (5 % target)'].max(), 1)",
    "lab_c1": "lab_table['foreign grains flagged'].iloc[0]", "lab_fa1": "lab_table['good grains flagged'].iloc[0]",
    "lab_c5": "lab_table['foreign grains flagged'].iloc[1]", "lab_fa5": "lab_table['good grains flagged'].iloc[1]",
    "bean_board_json": "bean_board.round(4).to_json()",
}
CHECKS["2"] = [
    "len(beans) == 13543",
    "screen_table['BOMBAY'] > 0.99",
    "0.85 < screen_table[HELD_OUT] < 0.98",
    "screen_table.idxmin() != HELD_OUT",
    "bean_board.index[0].startswith('LOF')",
    "bean_board['caught at 5 % FA'].idxmax() == bean_board.index[0]",
    "bean_board['caught at 1 % FA'].iloc[0] > 0.3",
    "bean_board['FA rate on test (5 % target)'].between(0.03, 0.08).all()",
    "bean_board['caught at 5 % FA'].min() < 0.5 * bean_board['caught at 5 % FA'].max()",
]
