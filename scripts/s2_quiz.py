"""Session 2 quiz: 14 concept questions (Part A) + 6 practical questions whose numbers come from the executed notebooks.

    python scripts/s2_quiz.py      -> results/s2_quiz.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
k1 = json.loads((ROOT / "results" / "s2_nb1_keys.json").read_text())
k2 = json.loads((ROOT / "results" / "s2_nb2_keys.json").read_text())


def Q(q, options, answer, explain, level):
    assert len(options) == 4 and 0 <= answer < 4
    return {"q": q, "options": options, "answer": answer, "explain": explain, "level": level}


concept = [
    Q("At GKVK a maximum temperature of 34 °C is ordinary in April but very unusual in August. What kind of anomaly is 34 °C in August?",
      ["A point (global) anomaly", "A collective anomaly", "A contextual anomaly", "Random noise"], 2,
      "The value is normal in general but unusual <b>for its context</b> (the time of year), which is the definition of a contextual anomaly.", "concept"),
    Q("The modified (robust) z-score of Iglewicz and Hoaglin is M = 0.6745 (x − median) / MAD. Which cut-off do they recommend?",
      ["|M| > 3.5", "|M| > 1.96", "|M| > 2.5", "|M| > 6"], 0,
      "Iglewicz and Hoaglin (1993) suggest flagging |M| &gt; 3.5. The constant 0.6745 makes MAD comparable to the SD for normal data.", "concept"),
    Q("Why is the median absolute deviation (MAD) multiplied by 1.4826 before it is used as a 'robust SD'?",
      ["To convert °C to °F", "So that, for normally distributed data, it estimates the standard deviation", "To make it larger than the SD on purpose", "Because 1.4826 is the 97.5 % normal quantile"], 1,
      "For normal data MAD ≈ 0.6745 σ, so 1.4826 × MAD (= MAD / 0.6745) estimates σ while staying robust to outliers.", "concept"),
    Q("A station file contains a few −99 codes. The global z-score then fails to flag several other clear errors. What is this effect called?",
      ["Swamping", "Overfitting", "Leakage", "Masking"], 3,
      "Gross outliers inflate the mean and SD so that other outliers no longer look extreme: <b>masking</b>. Swamping is the opposite: good values wrongly flagged.", "concept"),
    Q("A seed lab trains a detector only on grains of varieties it knows, and wants alarms for grains of any new variety. Which setting is this?",
      ["Semi-supervised novelty detection", "Supervised classification", "Unsupervised clustering", "Reinforcement learning"], 0,
      "Training on normal examples only and flagging anything new is novelty detection (semi-supervised).", "concept"),
    Q("In an isolation forest, an anomaly typically has…",
      ["a long average path length and a score near 0", "a short average path length and a score s(x) near 1", "a score of exactly 0.5", "the largest number of neighbours"], 1,
      "Anomalies are isolated by few random cuts, so E[h(x)] is short and s(x) = 2<sup>−E[h(x)]/c(n)</sup> approaches 1.", "concept"),
    Q("In the isolation-forest score s(x) = 2<sup>−E[h(x)]/c(n)</sup>, what is c(n) = 2H(n−1) − 2(n−1)/n?",
      ["The number of trees", "The contamination share", "The average path length of an unsuccessful search in a binary search tree of n points, used to normalise h(x)", "The depth of the deepest tree"], 2,
      "c(n) normalises path lengths so that scores are comparable for any subsample size; H(i) ≈ ln i + 0.5772.", "concept"),
    Q("A grain has a local outlier factor (LOF) of 3. What does that mean?",
      ["Its local density is about one third of the density around its neighbours", "It is three standard deviations from the mean", "It has three neighbours", "It belongs to cluster number 3"], 0,
      "LOF = average local density of the neighbours / local density of the point. Values ≫ 1 mean the point sits in a much sparser region than its neighbours.", "concept"),
    Q("Why is the Minimum Covariance Determinant (MCD) used instead of the ordinary covariance when computing Mahalanobis distances for outlier detection?",
      ["It is faster to compute", "It removes the need for a cut-off", "It works only for one variable", "The ordinary mean and covariance are pulled by the outliers themselves; MCD estimates them from the most concentrated subset"], 3,
      "MCD gives a robust centre and covariance; d² can then be compared with a χ²<sub>p</sub> quantile.", "concept"),
    Q("The CUSUM of annual mean temperatures looks like a 'V'. What does that usually indicate?",
      ["A single typing error", "A shift in level, with the change near the bottom of the V", "Perfectly random data", "A stuck sensor"], 1,
      "Deviations below the mean pull the cumulative sum down, deviations above push it up: a level shift turns the CUSUM into a V (or Λ).", "concept"),
    Q("Only 2 % of the records are faulty. Why is accuracy a poor way to compare detectors?",
      ["Accuracy cannot be computed for rare classes", "Accuracy always favours the isolation forest", "A detector that flags nothing is already 98 % accurate; precision, recall and PR-AUC show what matters", "Accuracy ignores true negatives"], 2,
      "With rare anomalies the trivial 'all normal' rule is highly accurate and useless. PR-AUC's baseline equals the anomaly share, so it separates good from useless detectors.", "concept"),
    Q("A humidity sensor repeats exactly the same value for eight days; each value is normal for the season. Which test catches it?",
      ["A run-length (stuck-sensor) test for collective anomalies", "A global z-score", "A seasonal z-score", "Tukey's IQR fences"], 0,
      "Each value is ordinary; only the run is unusual, so a collective test (run length compared with trusted data) is needed.", "concept"),
    Q("Before averaging the scores of an isolation forest, LOF and a one-class SVM in an ensemble, you should…",
      ["average the raw scores directly", "keep only the highest raw score", "put them on a common scale (ranks or robust z-scores)", "multiply them"], 2,
      "The detectors' scores have different units and ranges; normalise them (ranks, robust z) before combining.", "concept"),
    Q("A detector flags a day with 126 mm of rain, full cloud and 97 % RH. The other variables agree that it was a real storm. What should the QC officer do?",
      ["Delete it: it is an outlier", "Replace it with the monthly mean", "Keep the value with its flag and note that it was reviewed and confirmed as a real extreme", "Delete the whole year"], 2,
      "<b>Flag ≠ delete.</b> Real extremes are exactly the records that pest models, insurance schemes and advisories need.", "concept"),
]

practical = [
    Q(f"In Notebook 1 the physical range and consistency rules flagged {k1['rule_flagged']} values. What did the answer key show?",
      [f"All {k1['rule_flagged']} were real faults, but the rules missed every spike, RH dip and stuck sensor",
       "About half were false alarms",
       "They found every injected fault",
       "They found only the stuck sensors"], 0,
      f"Rule precision was {k1['rule_precision']} %, but {k1['rule_missed']} of the {k1['n_fault_values']} faulty values passed every rule: they need statistics and context.", "practical"),
    Q(f"The global z-score (|z| > 3) found {k1['glob_spikes']} of the {k1['n_spikes']} injected Tmax spikes. Why?",
      ["The spikes were too large",
       f"The −99 codes and °F values inflated the SD of Tmax to {k1['tmax_sd_raw']} °C (it is {k1['tmax_sd_clean']} °C after the rules), and the spikes lie inside the whole-year range",
       "The z-score only works for rainfall",
       "The threshold of 3 is too low"], 1,
      "Masking by gross errors plus a whole-year threshold: a seasonal spike stays inside the annual range.", "practical"),
    Q(f"Judging Tmax against its own season (climatology z) changed the PR-AUC for Tmax faults from {k1['auc_glob']} (global z) to…",
      [str(k1['auc_rob']), str(k1['auc_glob']), "1.00", str(k1['auc_clim'])], 3,
      f"The contextual z-score found {k1['clim_spikes']} of {k1['n_spikes']} spikes; its remaining false alarms were genuinely unusual days, to be reviewed, not deleted.", "practical"),
    Q("Which single detector ranked the single-day faults of Notebook 1 best (highest PR-AUC), and which worst?",
      [f"Best: {k1['worst_single']}; worst: {k1['best_single']}",
       f"Best: {k1['best_single']} ({k1['best_single_ap']}); worst: {k1['worst_single']} ({k1['worst_single_ap']})",
       "All detectors were equal",
       "Best: the one-class SVM; worst: LOF"], 1,
      f"The four-detector ensemble (average robust z) reached {k1['ens_z_ap']}: close to the best without knowing in advance which detector suits the station.", "practical"),
    Q(f"The CUSUM of GKVK annual mean Tmax (ERA5) turned at {k1['cp_year']}. What was found?",
      [f"Annual mean Tmax rose from {k1['cp_before']} to {k1['cp_after']} °C (Pettitt p = {k1['pettitt_p']}): a real shift, not an error to delete",
       "A stuck sensor in 2015",
       "No change at all",
       f"A drop of {k1['cp_shift']} °C caused by the injected faults"], 0,
      "The shift is in the original ERA5 record (no injected faults). In a station record it would prompt a check of the station history and homogenisation.", "practical"),
    Q(f"In Notebook 2, {k2['bean_best']} was trained only on six known bean varieties. At a 1 % false-alarm rate it caught what share of the unseen {k2['held_out']} grains?",
      [f"{k2['bean_worst_c5']} %", "100 %", f"{k2['bean_best_c1']} %", "1 %"], 2,
      f"{k2['bean_best_c1']} % at 1 % false alarms ({k2['bean_best_c5']} % at 5 %). The detector should prioritise grains for an analyst's check, not reject lots on its own.", "practical"),
]

quiz = concept + practical
assert len(quiz) == 20
pos = [q["answer"] for q in quiz]
assert len(set(pos)) == 4, pos
(ROOT / "results" / "s2_quiz.json").write_text(json.dumps(quiz, indent=1, ensure_ascii=False))
print(f"results/s2_quiz.json: {len(quiz)} questions ({len(concept)} concept, {len(practical)} practical); answer positions {pos}")
