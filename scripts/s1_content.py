"""Session 1 · Ensemble learning: practical notebooks (Part B).

NB1  Dry Bean variety classification as automated seed grading (≈ 40 min)
NB2  Las Rosas maize N trial: yield prediction, honest (blocked) validation and the economic N rate (≈ 20 min)
"""
from shared import C, FLOW, I, M, PAGES, SETUP, TEACH, X

META = {"ho": "s1", "label": "Session 1", "title": "Ensemble Learning", "page": "ensemble.html",
        "data_note": "Dry Bean dataset (Koklu &amp; Ozkan 2020, *Computers and Electronics in Agriculture* 174: 105507; "
                     "UCI Machine Learning Repository, CC BY 4.0): 13,611 grains of 7 registered Turkish dry-bean "
                     "varieties, 16 shape features measured from images. Las Rosas maize nitrogen trial, Córdoba, Argentina, "
                     "1999 and 2001 (Anselin, Bongiovanni &amp; Lowenberg-DeBoer 2004, *Am. J. Agric. Econ.* 86: 675-687; "
                     "R package agridat): 3,443 yield-monitor points."}

SETUP_S1 = SETUP('\nos.environ.setdefault("OMP_NUM_THREADS", "1")   # one CPU core per model, as in the browser: fair fit times')

NOTEBOOKS = {}
KEYS = {}
CHECKS = {}

# ==================================================================================================== NB1
NOTEBOOKS["1"] = dict(
    file="S1_NB1_Ensemble_Seed_Grading", title="Ensembles for automated seed grading (Dry Bean)",
    parts="≈ 40 min · bagging, forests, boosting, voting, stacking, reject option",
    intro="""
A camera photographs every grain of a seed lot and measures 16 shape features. Can a model name the
variety, so that mixed or mislabelled lots are caught before they reach farmers? We compare one decision
tree with the main ensemble methods on the same data, look at **why** the ensembles win, and finish with a
**decision rule**: which grains can be graded automatically and which should go to a seed analyst.
""",
    cells=[
        SETUP_S1,
        M("## 1 · The task: grading seed by variety from grain images"),
        M("""
Each row is **one grain**. The image-processing step (not part of this notebook) has already measured
its size (area, perimeter, length = major axis, width = minor axis, convex area, equivalent diameter) and its
shape (aspect ratio, eccentricity, extent, solidity, roundness, compactness and four shape factors).
The label `Class` is the variety. Before modelling we check the class sizes and remove exact duplicate rows:
a duplicated grain could land in both the training and the test set and make the model look better than it is.
"""),
        FLOW("seed_grading", "Automated seed grading with an ensemble"),
        C('''
# Load the grain measurements and remove exact duplicate rows
beans_raw = pd.read_csv(data_path("dry_bean.csv"))
n_dup = int(beans_raw.duplicated().sum())
beans = beans_raw.drop_duplicates().reset_index(drop=True)
features = [c for c in beans.columns if c != "Class"]
class_counts = beans["Class"].value_counts()
print(f"{len(beans_raw):,} grains x {len(features)} shape features; {n_dup} exact duplicate rows removed -> {len(beans):,} grains")
class_counts.rename("grains").to_frame().T
'''),
        C('''
# Two of the 16 features, grain length and width (in pixels), for a random 4,000 grains
look = beans.sample(4000, random_state=0)
plt.figure(figsize=(8, 5))
for variety, part in look.groupby("Class"):
    plt.scatter(part["MajorAxisLength"], part["MinorAxisLength"], s=4, alpha=0.5, label=variety)
plt.xlabel("major axis length = grain length (pixels)")
plt.ylabel("minor axis length = grain width (pixels)")
plt.legend(markerscale=4, fontsize=8)
plt.show()
median_area = beans.groupby("Class")["Area"].median().sort_values()
median_area.round(0).to_frame("median area (pixels)").T
'''),
        I("""
After removing **{{n_dup}} duplicates**, {{n_beans}} grains remain. The classes are unbalanced: {{big_class}} has
{{n_big}} grains and {{small_class}} only {{n_small}} ({{imb_ratio}} times fewer). With unbalanced classes, plain accuracy can hide a
poor result on a small variety, so we also report **balanced accuracy** and **macro-F1**, which give every variety the
same weight. {{small_class}} grains are by far the largest (median area {{bombay_area}} pixels, against {{second_area}} for
{{second_variety}}), so they are easy to recognise; the smaller varieties overlap in length and width, and the model must use shape as well.
"""),
        TEACH("""
Ask the room how a seed analyst tells varieties apart (size, shape, colour, hilum). Point out that this data set has
**no colour**: only shape. Then ask: "if two rows are identical, why might that inflate the test score?" (the same grain
in training and test). Keep the class table on screen: it explains later why BOMBAY is never wrong.
"""),
        M("## 2 · Training and test grains"),
        M("""
We train on a **stratified random sample of 3,000 grains** (every variety in its true proportion) and test on **all the
other grains**. Training on all 13,500 grains would gain a little accuracy, but 3,000 keeps every model fast enough to run
in your browser; the large test set makes the comparison precise. `random_state` fixes the sample, so everyone gets the
same split. Scores are computed once per model by a small helper and collected in a table.
"""),
        C('''
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
import time

encoder = LabelEncoder().fit(beans["Class"])
class_names = list(encoder.classes_)                      # varieties in alphabetical order = codes 0..6
X_all, y_all = beans[features], encoder.transform(beans["Class"])
X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, train_size=3000, stratify=y_all, random_state=42)
print(f"training {len(X_train):,} grains | test {len(X_test):,} grains")
pd.DataFrame({"train_%": 100 * np.bincount(y_train) / len(y_train), "test_%": 100 * np.bincount(y_test) / len(y_test)},
             index=class_names).round(1).T
'''),
        C('''
results, fitted, test_preds = [], {}, {}

def record(name, family, pred, fit_s):
    """Score predictions on the test grains; one row per model (re-running a cell replaces its row)."""
    results[:] = [r for r in results if r["model"] != name]
    row = {"model": name, "family": family,
           "accuracy_%": 100 * accuracy_score(y_test, pred),
           "balanced_acc_%": 100 * balanced_accuracy_score(y_test, pred),
           "macro_F1_%": 100 * f1_score(y_test, pred, average="macro"),
           "kappa": cohen_kappa_score(y_test, pred), "fit_s": fit_s}
    results.append(row)
    test_preds[name] = pred
    print(f"{name:30s} accuracy {row['accuracy_%']:.1f} % | balanced {row['balanced_acc_%']:.1f} % | "
          f"macro-F1 {row['macro_F1_%']:.1f} % | kappa {row['kappa']:.3f} | fit {fit_s:.2f} s")
    return row

def fit_and_score(name, family, model):
    """Fit on the training grains (timed) and score on the test grains."""
    t0 = time.time()
    model.fit(X_train, y_train)
    fit_s = time.time() - t0
    fitted[name] = model
    return record(name, family, model.predict(X_test), fit_s)

print("helpers ready")
'''),
        M("## 3 · The base learner: one decision tree"),
        M("""
A decision tree asks a sequence of yes/no questions ("is the area ≤ 44,000 pixels?") and labels each final group
(leaf) with its majority variety. Grown to full depth, it can memorise the training grains; cut at depth 3, it is
simple but crude. Compare training and test accuracy.
"""),
        C('''
from sklearn.tree import DecisionTreeClassifier
deep_tree = DecisionTreeClassifier(random_state=0)                    # grown until every leaf is pure
shallow_tree = DecisionTreeClassifier(max_depth=3, random_state=0)    # at most 3 questions per grain
fit_and_score("Single deep tree", "single tree", deep_tree)
fit_and_score("Shallow tree (depth 3)", "single tree", shallow_tree)
tree_check = pd.DataFrame({
    "leaves": [deep_tree.get_n_leaves(), shallow_tree.get_n_leaves()],
    "depth": [deep_tree.get_depth(), shallow_tree.get_depth()],
    "train_accuracy_%": [100 * deep_tree.score(X_train, y_train), 100 * shallow_tree.score(X_train, y_train)],
    "test_accuracy_%": [100 * deep_tree.score(X_test, y_test), 100 * shallow_tree.score(X_test, y_test)]},
    index=["deep tree", "shallow tree"])
tree_check.round(1)
'''),
        I("""
The deep tree has **{{deep_leaves}} leaves** for 3,000 grains and is **{{deep_train_acc}} %** right on its own training grains,
but only **{{deep_test_acc}} %** on new grains: it has learned noise (low bias, **high variance**). The depth-3 tree is
{{shallow_train_acc}} % right in training and {{shallow_test_acc}} % in test: stable, but too simple (high bias). Ensembles
keep the flexible deep tree and remove most of its variance.
"""),
        M("## 4 · How unstable is one tree?"),
        M("""
Draw 3,000 grains **with replacement** from the 3,000 training grains (a *bootstrap sample*: some grains twice, some
not at all), grow a deep tree, and repeat 30 times. If one tree were reliable, the 30 trees would agree.
"""),
        C('''
# Grow 30 deep trees, each on a different bootstrap sample of the 3,000 training grains
rng = np.random.default_rng(1)
n_tr = len(X_train)
boot_acc, boot_pred, left_out = [], [], []
for b in range(30):
    rows = rng.integers(0, n_tr, n_tr)                        # n row numbers drawn WITH replacement
    left_out.append(1 - len(np.unique(rows)) / n_tr)          # share of grains never drawn (out-of-bag)
    tree_b = DecisionTreeClassifier(random_state=b).fit(X_train.iloc[rows], y_train[rows])
    boot_pred.append(tree_b.predict(X_test))
    boot_acc.append(100 * accuracy_score(y_test, boot_pred[-1]))
boot_acc, boot_pred = np.array(boot_acc), np.array(boot_pred)
disagree_pct = 100 * np.mean((boot_pred != boot_pred[0]).any(axis=0))   # grains on which the 30 trees do not all agree
votes30 = np.zeros((len(X_test), len(class_names)))
for p in boot_pred:
    votes30[np.arange(len(X_test)), p] += 1                   # one vote per tree
vote30_acc = 100 * accuracy_score(y_test, votes30.argmax(axis=1))
print(f"grains left out of each bootstrap sample: {100 * np.mean(left_out):.1f} % on average")
print(f"single-tree test accuracy: min {boot_acc.min():.1f} %, mean {boot_acc.mean():.1f} %, max {boot_acc.max():.1f} %")
print(f"the 30 trees do not all agree on {disagree_pct:.1f} % of the test grains")
print(f"majority vote of the same 30 trees: {vote30_acc:.1f} %")

plt.figure(figsize=(8, 3.2))
plt.hist(boot_acc, bins=12, color="#9fb0ba", edgecolor="white", label="30 single trees")
plt.axvline(vote30_acc, color="#C0632B", lw=3, label="majority vote of the same 30 trees")
plt.xlabel("test accuracy (%)")
plt.ylabel("number of trees")
plt.legend(fontsize=8)
plt.show()
'''),
        I("""
On average **{{oob_pct}} %** of the training grains are missing from each bootstrap sample, as theory predicts
((1 − 1/n)<sup>n</sup> → e<sup>−1</sup> ≈ 36.8 %). The 30 trees score between **{{boot_min}} %** and **{{boot_max}} %** (mean {{boot_mean}} %),
and they do not all agree on **{{disagree_pct}} %** of the test grains. Yet the **majority vote of the same 30 trees** reaches
**{{vote30_acc}} %**, better than even the best single tree. Nothing new was learned: averaging cancelled the trees'
individual mistakes. This is **bagging** (bootstrap aggregating).
"""),
        TEACH("""
This is the key slide of the hour. Ask: "which of the 30 trees would you deploy?" Nobody can know in advance which tree
is lucky; the vote is better than all of them. Link back to the Part A crowd explorer (C1): the trees are right on most
grains, and their mistakes are only partly correlated.
"""),
        M("## 5 · Bagging, random forest and Extra-Trees"),
        M("""
**Bagging** grows many deep trees on bootstrap samples and lets them vote. A **random forest** adds one more source of
diversity: at every split, a tree may only choose among a random subset of the features (`max_features`, often √16 = 4),
so the trees are less alike. **Extra-Trees** go further and also draw the split thresholds at random. Bagging and the
forest give a free accuracy estimate: each grain is scored only by the trees that did **not** see it (**out-of-bag**, OOB).
"""),
        C('''
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier
bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, oob_score=True, random_state=0)
forest = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=0, n_jobs=1)   # max_features="sqrt": 4 of 16
extra = ExtraTreesClassifier(n_estimators=200, random_state=0, n_jobs=1)                      # random thresholds as well
fit_and_score("Bagging (100 trees)", "bagging family", bagging)
fit_and_score("Random forest (200 trees)", "bagging family", forest)
fit_and_score("Extra-Trees (200 trees)", "bagging family", extra)
oob_table = pd.DataFrame({
    "OOB_accuracy_%": [100 * bagging.oob_score_, 100 * forest.oob_score_],
    "test_accuracy_%": [100 * accuracy_score(y_test, test_preds["Bagging (100 trees)"]),
                        100 * accuracy_score(y_test, test_preds["Random forest (200 trees)"])]},
    index=["Bagging", "Random forest"])
oob_table.round(1)
'''),
        I("""
Bagging reaches **{{bag_test}} %** and the random forest **{{rf_test}} %** on the test grains, against {{deep_test_acc}} % for one deep
tree; Extra-Trees reach {{et_test}} %. Here the random forest {{rf_vs_bag}} plain bagging: the 16 features are strongly
correlated (size measures move together), so restricting each split to 4 features changes less than on data with a few
dominant, independent predictors. The **OOB estimate** ({{rf_oob}} % for the forest) is within {{rf_oob_gap}} points of the
test accuracy, without setting aside a single grain: useful when data are scarce.
"""),
        X("Exercise 1 · How many features per split?",
          "Fit random forests (100 trees) with `max_features` = 2, `\"sqrt\"` (4) and `1.0` (all 16 features: this is plain bagging) "
          "and compare their **OOB** accuracy. Which value works best here, and why might it differ on another data set?",
          '''
for mtry in [2, "sqrt", ____]:
    rf_try = RandomForestClassifier(n_estimators=100, max_features=mtry, oob_score=True, random_state=0, n_jobs=1)
    rf_try.fit(X_train, y_train)
    print(mtry, round(100 * rf_try.oob_score_, 1))
''', '''
mtry_oob = {}
for mtry in [2, "sqrt", 1.0]:
    rf_try = RandomForestClassifier(n_estimators=100, max_features=mtry, oob_score=True, random_state=0, n_jobs=1)
    rf_try.fit(X_train, y_train)
    mtry_oob[str(mtry)] = round(100 * rf_try.oob_score_, 1)
print("OOB accuracy (%) by max_features:", mtry_oob)
# The differences are small here because the 16 features are highly correlated; with many weak,
# independent predictors (e.g. many spectral bands or weather variables), small max_features often helps more.
'''),
        M("## 6 · Boosting: AdaBoost and gradient boosting"),
        M("""
Boosting builds the trees **one after another**, each one concentrating on what the previous ones got wrong.
**AdaBoost** raises the weight of misclassified grains and gives every tree a say α that depends on its weighted
error ε. scikit-learn uses the multi-class version SAMME: α = learning rate × [ln((1 − ε)/ε) + ln(K − 1)], with K = 7 varieties.
"""),
        C('''
from sklearn.ensemble import AdaBoostClassifier
ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=100, learning_rate=0.5, random_state=0)
fit_and_score("AdaBoost (100 trees)", "boosting", ada)
K = len(class_names)
eps1 = ada.estimator_errors_[0]
alpha1 = 0.5 * (np.log((1 - eps1) / eps1) + np.log(K - 1))          # learning rate 0.5 x SAMME weight
print(f"tree 1: weighted error eps = {eps1:.3f} -> alpha = 0.5 x (ln((1 - eps)/eps) + ln({K} - 1)) = {alpha1:.3f}; "
      f"scikit-learn stored {ada.estimator_weights_[0]:.3f}")
pd.DataFrame({"weighted_error": ada.estimator_errors_[:6], "alpha": ada.estimator_weights_[:6]},
             index=[f"tree {i + 1}" for i in range(6)]).round(3).T
'''),
        I("""
The first tree has weighted error ε = {{ada_eps1}} and receives α = {{ada_alpha1}} (our formula gives exactly what
scikit-learn stored). Later trees face the grains that earlier trees found hard, so their weighted errors are larger and their
α smaller. AdaBoost reaches **{{ada_test}} %**.
"""),
        M("""
**Gradient boosting** starts from a constant guess and adds small trees, each fitted to the **negative gradient** of the loss
(for squared error: the residuals), multiplied by a **learning rate** η. For 7 varieties every boosting round grows 7 small trees,
one per variety. We fit scikit-learn's histogram gradient boosting, **XGBoost** and **LightGBM** with similar, modest settings.
"""),
        C('''
from sklearn.ensemble import HistGradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb
hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15, early_stopping=False, random_state=0)
xgbm = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                         n_jobs=1, random_state=0)
lgbm = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=15, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=0)
fit_and_score("Gradient boosting (HistGB)", "boosting", hgb)
fit_and_score("XGBoost", "boosting", xgbm)
fit_and_score("LightGBM", "boosting", lgbm)
'''),
        C('''
# Early stopping: hold back 15 % of the training grains; stop when 10 more rounds do not improve their loss
hgb_es = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1, max_leaf_nodes=15, early_stopping=True,
                                        validation_fraction=0.15, n_iter_no_change=10, random_state=0)
fit_and_score("HistGB + early stopping", "boosting", hgb_es)
print(f"stopped after {hgb_es.n_iter_} rounds (allowed: 500); each round adds {len(class_names)} small trees")
'''),
        I("""
The three gradient-boosting libraries score **{{hgb_test}} %** (HistGB), **{{xgb_test}} %** (XGBoost) and **{{lgbm_test}} %**
(LightGBM). With early stopping, HistGB stopped by itself after **{{es_iter}} rounds** and scored {{es_test}} %: we did not have to
guess the number of trees.
"""),
        X("Exercise 2 · Learning rate and early stopping",
          "Refit `HistGradientBoostingClassifier` with early stopping (as above) for learning rates **0.03** and **0.3**. "
          "How many rounds does each need, and what test accuracy does each reach?",
          '''
for lr in [0.03, ____]:
    hgb_try = HistGradientBoostingClassifier(max_iter=500, learning_rate=lr, max_leaf_nodes=15, early_stopping=True,
                                             validation_fraction=0.15, n_iter_no_change=10, random_state=0)
    hgb_try.fit(X_train, y_train)
    print(lr, hgb_try.n_iter_, round(100 * accuracy_score(y_test, hgb_try.predict(X_test)), 1))
''', '''
lr_rows = []
for lr in [0.03, 0.3]:
    hgb_try = HistGradientBoostingClassifier(max_iter=500, learning_rate=lr, max_leaf_nodes=15, early_stopping=True,
                                             validation_fraction=0.15, n_iter_no_change=10, random_state=0)
    hgb_try.fit(X_train, y_train)
    lr_rows.append({"learning_rate": lr, "rounds": hgb_try.n_iter_,
                    "test_accuracy_%": round(100 * accuracy_score(y_test, hgb_try.predict(X_test)), 1)})
pd.DataFrame(lr_rows)
# A small learning rate needs many more rounds; a large one stops early. Accuracy is similar:
# shrinkage mainly trades training time against a little stability.
'''),
        M("## 7 · The scoreboard"),
        M("""
Always compare with a **simple benchmark**. Here it is a multinomial **logistic regression** on standardised features: one linear
equation per variety, no trees, no ensemble.
"""),
        C('''
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
fit_and_score("Logistic regression", "linear benchmark", logit)
board = pd.DataFrame(results).set_index("model").sort_values("macro_F1_%", ascending=False)
board.round({"accuracy_%": 1, "balanced_acc_%": 1, "macro_F1_%": 1, "kappa": 3, "fit_s": 2})
'''),
        C('''
family_colour = {"single tree": "#9fb0ba", "bagging family": "#1F5C8B", "boosting": "#C0632B",
                 "combination": "#1F7A6E", "linear benchmark": "#6A4C93"}
order = board.sort_values("accuracy_%")
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.barh(order.index, order["accuracy_%"], color=[family_colour[f] for f in order["family"]])
for i, acc in enumerate(order["accuracy_%"]):
    ax.text(acc + 0.15, i, f"{acc:.1f}", va="center", fontsize=8)
ax.set_xlim(75, 96)
ax.set_xlabel("test accuracy (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=col, label=fam) for fam, col in family_colour.items() if fam in set(order["family"])],
          fontsize=8, loc="lower right")
plt.show()
'''),
        I("""
Every ensemble ({{ens_min}}-{{ens_max}} %) beats the single deep tree ({{deep_test_acc}} %) by **{{gain_min}} to {{gain_max}} points**, and
Cohen's κ rises from {{deep_kappa}} to as much as {{ens_kappa_max}}. The best ensemble so far by macro-F1 is **{{best_so_far}}**. Among the
ensembles the spread is only {{ens_spread}} points, most of it due to AdaBoost; the others lie within about one point. With {{n_test}}
test grains the standard error of an accuracy near 92 % is about {{acc_se}} points, and another random training sample would
reshuffle differences of a few tenths of a point, so do not over-read the ranking. The **logistic regression**
reaches {{logit_acc}} %: {{logit_sentence}}
"""),
        TEACH("""
Ask the room to guess the winner before showing the table. Then make two points: (1) **any** ensemble is a big step up from one
tree; (2) once you have an ensemble, the choice between forest and boosting matters much less than good data and honest
validation. The `fit_s` column shows the price; boosting libraries are fast. The logistic benchmark is a reminder that a simple
model must always be in the comparison.
"""),
        M("## 8 · How many trees are enough?"),
        M("""
Add the forest's trees one at a time and score the vote after 1, 2, 3, ... 200 trees. For boosting, scikit-learn can replay the
model round by round (`staged_predict_proba`).
"""),
        C('''
checkpoints = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200]

def vote_curve(trees):
    """Accuracy of the majority vote of the first i trees, at each checkpoint; also returns all the votes."""
    votes, acc = np.zeros((len(X_test), len(class_names))), {}
    for i, t in enumerate(trees, start=1):
        votes[np.arange(len(X_test)), t.predict(X_test.values).astype(int)] += 1
        if i in checkpoints:
            acc[i] = 100 * accuracy_score(y_test, votes.argmax(axis=1))
    return acc, votes

rf_curve, rf_votes = vote_curve(forest.estimators_)
et_curve, _ = vote_curve(extra.estimators_)
hgb_curve = {i: 100 * accuracy_score(y_test, p.argmax(axis=1))
             for i, p in enumerate(hgb.staged_predict_proba(X_test), start=1) if i in checkpoints}
trees_curve = pd.DataFrame({"Random forest": rf_curve, "Extra-Trees": et_curve, "HistGB (rounds)": hgb_curve})

plt.figure(figsize=(8, 4))
for col, colour in zip(trees_curve.columns, ["#1F5C8B", "#1F7A6E", "#C0632B"]):
    plt.plot(trees_curve.index, trees_curve[col], "o-", ms=4, color=colour, label=col)
plt.axhline(deep_tree.score(X_test, y_test) * 100, color="#9fb0ba", ls="--", label="single deep tree")
plt.xscale("log")
plt.xlabel("number of trees (boosting: rounds)")
plt.ylabel("test accuracy (%)")
plt.legend(fontsize=8)
plt.show()
trees_curve.round(1).T
'''),
        I("""
One random-forest tree scores {{rf_1}} %, ten trees {{rf_10}} %, fifty trees {{rf_50}} % and 200 trees {{rf_200}} %: almost all the gain comes
in the first few dozen trees. Adding trees to a forest **never makes it overfit**; it only stops helping (and costs time).
Boosting is different: it starts from a weak model ({{hgb_1}} % after one round), climbs fast, peaks at {{hgb_peak}} % after
{{hgb_peak_round}} rounds and then slips to {{hgb_200}} % after 200 rounds. Boosting **can** overfit when it runs too long (or with a
high learning rate or deep trees), which is why early stopping matters.
"""),
        M("## 9 · Voting and stacking: combining different models"),
        M("""
So far each ensemble combined trees of one kind. We can also combine **different** models: a random forest, a boosted model and the
logistic regression. **Hard voting** counts their votes; **soft voting** averages their predicted probabilities; **stacking** trains a
small *meta-model* (here a logistic regression) on their **out-of-fold** probabilities (5-fold cross-validation inside the training
grains), so it learns how much to trust each member.
"""),
        C('''
from sklearn.ensemble import VotingClassifier, StackingClassifier

def members():
    """Three different kinds of model: a forest, a boosted model and a linear model."""
    return [("forest", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)),
            ("boost", HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=0)),
            ("logit", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))]

soft_vote = VotingClassifier(members(), voting="soft")
fit_and_score("Soft voting (3 models)", "combination", soft_vote)
member_pred = np.array([m.predict(X_test) for m in soft_vote.estimators_])     # each member's own prediction
member_acc = {n: 100 * accuracy_score(y_test, p) for n, p in zip(["forest", "boost", "logit"], member_pred)}
hard_pred = np.array([np.bincount(col, minlength=len(class_names)).argmax() for col in member_pred.T])
record("Hard voting (3 models)", "combination", hard_pred, fit_s=[r for r in results if r["model"] == "Soft voting (3 models)"][0]["fit_s"])
stacker = StackingClassifier(members(), final_estimator=LogisticRegression(max_iter=2000), cv=5)
fit_and_score("Stacking (3 models + logistic)", "combination", stacker)
print("members alone:", {k: round(v, 1) for k, v in member_acc.items()})
'''),
        C('''
board_all = pd.DataFrame(results).set_index("model").sort_values("macro_F1_%", ascending=False)
ensembles = board_all[board_all["family"].isin(["bagging family", "boosting", "combination"])]
best_name = ensembles.index[0]
print("best ensemble by macro-F1:", best_name)
board_all.round({"accuracy_%": 1, "balanced_acc_%": 1, "macro_F1_%": 1, "kappa": 3, "fit_s": 2})
'''),
        I("""
Alone, the three members score {{m_forest}} % (forest), {{m_boost}} % (boosting) and {{m_logit}} % (logistic). Hard voting gives
{{hard_acc}} %, soft voting {{soft_acc}} % and stacking **{{stack_acc}} %**, {{stack_vs_member}} The best ensemble overall by macro-F1
is **{{best_name}}** ({{best_acc}} % accuracy, macro-F1 {{best_f1}} %, κ {{best_kappa}}). Combining different models helps most when
they make **different** mistakes; here the members already agree on most grains, so the gain is small, and stacking took
{{stack_fit}} s to fit against {{soft_fit}} s for soft voting.
"""),
        TEACH("""
Stress the **out-of-fold** rule: a meta-model trained on the members' predictions for grains they were trained on would learn to
trust the most over-fitted member. `StackingClassifier(cv=5)` does this correctly. Blending (a single hold-out set instead of 5 folds)
is a cheaper alternative for big data.
"""),
        M("## 10 · Which varieties get confused?"),
        C('''
best_pred = test_preds[best_name]
cm = confusion_matrix(y_test, best_pred)
cm_pct = 100 * cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(cm_pct, cmap="Greens")
for i in range(K):
    for j in range(K):
        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8, color="white" if cm_pct[i, j] > 60 else "black")
ax.set_xticks(range(K), class_names, rotation=45, ha="right")
ax.set_yticks(range(K), class_names)
ax.set_xlabel("predicted variety")
ax.set_ylabel("true variety")
ax.grid(False)
plt.show()
off = cm.copy()
np.fill_diagonal(off, 0)
pair = off + off.T                                        # confusions in both directions
pa, pb = np.unravel_index(np.triu(pair).argmax(), pair.shape)
recall = pd.Series(np.diag(cm_pct), index=class_names).sort_values()
print(f"most confused pair: {class_names[pa]} and {class_names[pb]}: {pair[pa, pb]} grains "
      f"({off[pa, pb]} {class_names[pa]} graded as {class_names[pb]}, {off[pb, pa]} the other way)")
recall.round(1).to_frame("recall_% (share of each variety graded correctly)").T
'''),
        I("""
The most frequent confusion is between **{{pair_a}} and {{pair_b}}**: {{pair_n}} test grains ({{pair_share}} % of all errors of the
{{best_name}}). {{worst_class}} is the hardest variety (recall {{worst_recall}} %), while {{best_class}} is graded correctly
{{best_recall}} % of the time. Similar-sized, similar-shaped varieties are confused; colour or texture features from the same images
would probably help more than a different ensemble.
"""),
        M("## 11 · What does the forest look at?"),
        M("""
Two importance measures. **Impurity importance** (mean decrease in impurity, MDI) adds up how much each feature's splits purified the
training grains. **Permutation importance** shuffles one feature in the test grains and measures how much accuracy drops. We use 2,000
test grains and 5 shuffles to keep it quick.
"""),
        C('''
from sklearn.inspection import permutation_importance
imp_pos = np.random.default_rng(0).choice(len(X_test), 2000, replace=False)
perm = permutation_importance(forest, X_test.iloc[imp_pos], y_test[imp_pos], n_repeats=5, random_state=0, scoring="accuracy")
importance = pd.DataFrame({"impurity_MDI": forest.feature_importances_,
                           "permutation_drop_points": 100 * perm.importances_mean}, index=features)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
order_imp = importance.sort_values("impurity_MDI").index
axes[0].barh(order_imp, importance.loc[order_imp, "impurity_MDI"], color="#1F5C8B")
axes[0].set_xlabel("impurity importance (share of total)")
axes[1].barh(order_imp, importance.loc[order_imp, "permutation_drop_points"], color="#C0632B")
axes[1].set_xlabel("permutation importance (accuracy drop, points)")
plt.tight_layout()
plt.show()
rank_r = importance.corr(method="spearman").iloc[0, 1]
size_r = beans[["Area", "ConvexArea", "EquivDiameter", "Perimeter"]].corr().values.min()
print(f"rank agreement of the two measures (Spearman): {rank_r:.2f}; the 4 size features correlate at r >= {size_r:.3f}")
importance.sort_values("permutation_drop_points", ascending=False).head(6).round(3)
'''),
        I("""
Impurity importance ranks **{{imp_top}}** first; permutation importance ranks **{{perm_top}}** first, and the two rankings hardly agree
(Spearman rank correlation {{imp_rank_r}}). The reason is **correlation**: the four size features correlate at r ≥ {{size_r}}. Shuffling one
of them costs little accuracy because the others still carry the same information, while impurity importance spreads the credit
among them. Read importance as "what the model uses", not as a cause, and check groups of correlated features together.
Partial dependence (Notebook 2) and SHAP values go one step further and show **how** a feature changes the prediction.
"""),
        M("## 12 · From prediction to decision: a reject option"),
        M("""
For every grain we know how many of the forest's 200 trees voted for the winning variety. A grain with **99 % of the votes** is a
safe call; a grain with **40 %** is a coin toss among varieties. A practical rule: grade a grain automatically only if its
**vote share** reaches a threshold τ, and send the rest to a seed analyst.
"""),
        FLOW("reject_option", "Vote share and the reject option"),
        C('''
vote_share = rf_votes.max(axis=1) / len(forest.estimators_)      # share of the 200 trees backing the winning variety
vote_pred = rf_votes.argmax(axis=1)
vote_correct = vote_pred == y_test
reject_rows = []
for thr in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    auto = vote_share >= thr
    reject_rows.append({"min_vote_share": thr, "auto_graded_%": 100 * auto.mean(),
                        "accuracy_on_auto_%": 100 * vote_correct[auto].mean(),
                        "sent_to_analyst_%": 100 * (1 - auto.mean()),
                        "wrong_auto_grades_per_1000": 1000 * (auto & ~vote_correct).sum() / len(auto)})
reject_table = pd.DataFrame(reject_rows).set_index("min_vote_share")
reject_table.round(1)
'''),
        C('''
taus = np.round(np.arange(0.30, 1.001, 0.01), 2)
cover = np.array([100 * np.mean(vote_share >= t) for t in taus])
acc_auto = np.array([100 * vote_correct[vote_share >= t].mean() for t in taus])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist([vote_share[vote_correct], vote_share[~vote_correct]], bins=20, stacked=True,
             color=["#1F7A6E", "#B03A2E"], label=["graded correctly", "graded wrongly"])
axes[0].set_xlabel("vote share of the winning variety")
axes[0].set_ylabel("test grains")
axes[0].legend(fontsize=8)
axes[1].plot(cover, acc_auto, color="#0F1D26")
for t in [0.5, 0.7, 0.9]:
    k = int(np.argmin(np.abs(taus - t)))
    axes[1].plot(cover[k], acc_auto[k], "o", color="#C0632B")
    axes[1].annotate(f"τ = {t}", (cover[k], acc_auto[k]), textcoords="offset points", xytext=(6, -12), fontsize=8)
axes[1].set_xlabel("grains graded automatically (%)")
axes[1].set_ylabel("accuracy on those grains (%)")
plt.tight_layout()
plt.show()
'''),
        C('''
TARGET_ACC = 98.0     # ASSUMPTION: accuracy the seed lab requires on automatically graded grains (edit it)
meets = [t for t in taus if 100 * vote_correct[vote_share >= t].mean() >= TARGET_ACC]
chosen_tau = float(meets[0])
auto_mask = vote_share >= chosen_tau
auto_pct = 100 * auto_mask.mean()
auto_acc = 100 * vote_correct[auto_mask].mean()
system_acc = 100 * (vote_correct & auto_mask | ~auto_mask).mean()      # if the analyst grades every referred grain correctly
print(f"lowest threshold meeting {TARGET_ACC} %: tau = {chosen_tau:.2f}")
print(f"-> {auto_pct:.1f} % of grains graded automatically at {auto_acc:.1f} % accuracy; {100 - auto_pct:.1f} % go to the analyst")
print(f"-> accuracy of the whole system (model + analyst): {system_acc:.1f} %, against {100 * vote_correct.mean():.1f} % for the model alone")
'''),
        I("""
Grains graded wrongly mostly have **low vote shares**: the forest "knows" when it is unsure. Grading everything gives {{rf_vote_acc}} %;
grading only grains with vote share ≥ 0.9 gives {{acc_at_90}} % accuracy on {{cover_at_90}} % of the grains. To reach the assumed
target of **{{target_acc}} %** on automatic grades, the threshold is τ = **{{chosen_tau}}**: {{auto_pct}} % of grains are graded
automatically ({{auto_acc}} % correct) and **{{manual_pct}} %** go to the analyst, raising the accuracy of the whole system to {{system_acc}} %.
"""),
        X("Exercise 3 · Choose the threshold by cost",
          "Suppose a manual check costs **1** unit per grain and a wrongly graded grain that reaches a farmer costs **20** units. "
          "For each threshold in `taus`, compute the total cost per 1,000 grains and find the cheapest threshold.",
          '''
COST_CHECK, COST_ERROR = 1, ____
cost = [1000 * (COST_CHECK * np.mean(vote_share < t) + COST_ERROR * np.mean((vote_share >= t) & ~vote_correct)) for t in taus]
best_cost_tau = taus[int(np.argmin(cost))]
print(best_cost_tau, round(min(cost), 1))
''', '''
COST_CHECK, COST_ERROR = 1, 20
cost = [1000 * (COST_CHECK * np.mean(vote_share < t) + COST_ERROR * np.mean((vote_share >= t) & ~vote_correct)) for t in taus]
best_cost_tau = taus[int(np.argmin(cost))]
print(f"cheapest threshold tau = {best_cost_tau:.2f}: {min(cost):.1f} cost units per 1,000 grains "
      f"(grading everything: {cost[0]:.1f}; checking everything: {1000 * COST_CHECK})")
# The more an error costs relative to a check, the higher the threshold and the more grains go to the analyst.
'''),
        M("## 13 · Recommendation for the seed lab"),
        I("""
**Recommendation.** Grade grains with the {{best_name}} or the 200-tree random forest (they differ by {{best_vs_rf}} points of accuracy)
and use the forest's **vote share** as the confidence score. At τ = {{chosen_tau}}, about {{auto_pct}} % of grains are graded automatically
with {{auto_acc}} % accuracy and {{manual_pct}} % are referred to the analyst. Pay most attention to the {{pair_a}}/{{pair_b}} pair.

**Limitations.** One set of images from one source (Koklu &amp; Ozkan 2020): new cameras, lighting, seasons or seed lots can shift the
measurements, so re-check accuracy on local grains before use and monitor it. Only shape features are available (no colour). The
model knows only these 7 varieties: a grain of any other variety will still be given one of the 7 names, so off-types need a separate
check (Session 2: anomaly detection). The threshold depends on the assumed {{target_acc}} % target, which the lab must set.
"""),
        TEACH("""
End by asking: "who decides τ?" Not the data scientist: the seed lab, from the cost of a check and the cost of a wrong grade
(Exercise 3). This is the bridge to Session 2: a grain from an unknown variety is an **anomaly** the classifier cannot flag by itself.
"""),
    ],
)

KEYS["1"] = {
    "n_dup": "n_dup", "n_beans": "f'{len(beans):,}'",
    "big_class": "class_counts.idxmax()", "n_big": "f'{class_counts.max():,}'",
    "small_class": "class_counts.idxmin()", "n_small": "int(class_counts.min())",
    "imb_ratio": "round(class_counts.max() / class_counts.min(), 1)",
    "bombay_area": "f'{median_area.iloc[-1]:,.0f}'", "second_area": "f'{median_area.iloc[-2]:,.0f}'",
    "second_variety": "median_area.index[-2]",
    "n_test": "f'{len(X_test):,}'",
    "deep_leaves": "int(deep_tree.get_n_leaves())",
    "deep_train_acc": "round(tree_check.loc['deep tree', 'train_accuracy_%'], 1)",
    "deep_test_acc": "round(tree_check.loc['deep tree', 'test_accuracy_%'], 1)",
    "shallow_train_acc": "round(tree_check.loc['shallow tree', 'train_accuracy_%'], 1)",
    "shallow_test_acc": "round(tree_check.loc['shallow tree', 'test_accuracy_%'], 1)",
    "oob_pct": "round(100 * np.mean(left_out), 1)",
    "boot_min": "round(boot_acc.min(), 1)", "boot_max": "round(boot_acc.max(), 1)", "boot_mean": "round(boot_acc.mean(), 1)",
    "disagree_pct": "round(disagree_pct, 1)", "vote30_acc": "round(vote30_acc, 1)",
    "bag_test": "round(board.loc['Bagging (100 trees)', 'accuracy_%'], 1)",
    "rf_test": "round(board.loc['Random forest (200 trees)', 'accuracy_%'], 1)",
    "et_test": "round(board.loc['Extra-Trees (200 trees)', 'accuracy_%'], 1)",
    "rf_vs_bag": "(lambda d: 'is slightly better than' if d > 0.3 else ('is slightly behind' if d < -0.3 else 'is level with'))"
                 "(board.loc['Random forest (200 trees)', 'accuracy_%'] - board.loc['Bagging (100 trees)', 'accuracy_%'])",
    "rf_oob": "round(100 * forest.oob_score_, 1)",
    "rf_oob_gap": "round(abs(100 * forest.oob_score_ - board.loc['Random forest (200 trees)', 'accuracy_%']), 1)",
    "ada_eps1": "round(eps1, 3)", "ada_alpha1": "round(alpha1, 3)",
    "ada_test": "round(board.loc['AdaBoost (100 trees)', 'accuracy_%'], 1)",
    "hgb_test": "round(board.loc['Gradient boosting (HistGB)', 'accuracy_%'], 1)",
    "xgb_test": "round(board.loc['XGBoost', 'accuracy_%'], 1)", "lgbm_test": "round(board.loc['LightGBM', 'accuracy_%'], 1)",
    "es_iter": "int(hgb_es.n_iter_)", "es_test": "round(board.loc['HistGB + early stopping', 'accuracy_%'], 1)",
    "ens_min": "round(board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].min(), 1)",
    "ens_max": "round(board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].max(), 1)",
    "gain_min": "round(board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].min() - board.loc['Single deep tree', 'accuracy_%'], 1)",
    "gain_max": "round(board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].max() - board.loc['Single deep tree', 'accuracy_%'], 1)",
    "deep_kappa": "round(board.loc['Single deep tree', 'kappa'], 3)",
    "ens_kappa_max": "round(board[board.family.isin(['bagging family', 'boosting'])]['kappa'].max(), 3)",
    "best_so_far": "board[board.family.isin(['bagging family', 'boosting'])].index[0]",
    "ens_spread": "round(board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].max() - board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].min(), 1)",
    "acc_se": "round(100 * np.sqrt(0.92 * 0.08 / len(X_test)), 2)",
    "logit_acc": "round(board.loc['Logistic regression', 'accuracy_%'], 1)",
    "logit_sentence": "(lambda d: 'as good as the best ensembles. These 16 shape features separate the varieties almost linearly, so a '"
                      "'well-specified simple model is hard to beat here; ensembles shine when relations are non-linear or involve '"
                      "'interactions, and they need no feature scaling or transformation.' if d >= -0.5 else "
                      "f'{-d:.1f} points below the best ensemble, so the ensembles capture something the linear model misses.')"
                      "(board.loc['Logistic regression', 'accuracy_%'] - board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].max())",
    "rf_1": "round(trees_curve.loc[1, 'Random forest'], 1)", "rf_10": "round(trees_curve.loc[10, 'Random forest'], 1)",
    "rf_50": "round(trees_curve.loc[50, 'Random forest'], 1)", "rf_200": "round(trees_curve.loc[200, 'Random forest'], 1)",
    "hgb_1": "round(trees_curve.loc[1, 'HistGB (rounds)'], 1)",
    "hgb_peak": "round(trees_curve['HistGB (rounds)'].max(), 1)", "hgb_peak_round": "int(trees_curve['HistGB (rounds)'].idxmax())",
    "hgb_200": "round(trees_curve.loc[200, 'HistGB (rounds)'], 1)",
    "m_forest": "round(member_acc['forest'], 1)", "m_boost": "round(member_acc['boost'], 1)", "m_logit": "round(member_acc['logit'], 1)",
    "hard_acc": "round(board_all.loc['Hard voting (3 models)', 'accuracy_%'], 1)",
    "soft_acc": "round(board_all.loc['Soft voting (3 models)', 'accuracy_%'], 1)",
    "stack_acc": "round(board_all.loc['Stacking (3 models + logistic)', 'accuracy_%'], 1)",
    "stack_vs_member": "(lambda d: f'{d:.1f} points above the best single member.' if d >= 0.05 else "
                       "(f'{-d:.1f} points below the best single member.' if d <= -0.05 else 'level with the best single member.'))"
                       "(board_all.loc['Stacking (3 models + logistic)', 'accuracy_%'] - max(member_acc.values()))",
    "stack_fit": "round(board_all.loc['Stacking (3 models + logistic)', 'fit_s'], 1)",
    "soft_fit": "round(board_all.loc['Soft voting (3 models)', 'fit_s'], 1)",
    "best_name": "best_name", "best_acc": "round(board_all.loc[best_name, 'accuracy_%'], 1)",
    "best_f1": "round(board_all.loc[best_name, 'macro_F1_%'], 1)", "best_kappa": "round(board_all.loc[best_name, 'kappa'], 3)",
    "best_vs_rf": "round(abs(board_all.loc[best_name, 'accuracy_%'] - board_all.loc['Random forest (200 trees)', 'accuracy_%']), 1)",
    "pair_a": "class_names[pa]", "pair_b": "class_names[pb]", "pair_n": "int(pair[pa, pb])",
    "pair_share": "round(100 * pair[pa, pb] / off.sum(), 0)",
    "worst_class": "recall.index[0]", "worst_recall": "round(recall.iloc[0], 1)",
    "best_class": "recall.index[-1]", "best_recall": "round(recall.iloc[-1], 1)",
    "imp_top": "importance['impurity_MDI'].idxmax()", "perm_top": "importance['permutation_drop_points'].idxmax()",
    "imp_rank_r": "round(rank_r, 2)", "size_r": "round(size_r, 3)",
    "rf_vote_acc": "round(100 * vote_correct.mean(), 1)",
    "acc_at_90": "round(reject_table.loc[0.9, 'accuracy_on_auto_%'], 1)", "cover_at_90": "round(reject_table.loc[0.9, 'auto_graded_%'], 1)",
    "target_acc": "TARGET_ACC", "chosen_tau": "f'{chosen_tau:.2f}'", "auto_pct": "round(auto_pct, 1)",
    "auto_acc": "round(auto_acc, 1)", "manual_pct": "round(100 - auto_pct, 1)", "system_acc": "round(system_acc, 1)",
    # exported for the page (Part C explorers and the theory text); not shown in the notebook
    "trees_json": "trees_curve.round(2).to_json()",
    "board_json": "board_all[['family', 'accuracy_%', 'macro_F1_%', 'kappa', 'fit_s']].round(3).to_json(orient='index')",
    "boot_json": "json.dumps({'trees': [round(float(a), 2) for a in boot_acc], 'vote': round(float(vote30_acc), 2)})",
    "reject_json": "json.dumps({'tau': [float(t) for t in taus], 'cover': [round(float(c), 2) for c in cover], 'acc': [round(float(a), 2) for a in acc_auto]})",
}
CHECKS["1"] = [
    "n_dup == 68", "len(beans) == 13543",
    "class_counts.idxmin() == 'BOMBAY' and median_area.index[-1] == 'BOMBAY'",
    "median_area.iloc[-1] > 1.5 * median_area.iloc[-2]",
    "tree_check.loc['deep tree', 'train_accuracy_%'] == 100",
    "tree_check.loc['deep tree', 'test_accuracy_%'] > tree_check.loc['shallow tree', 'test_accuracy_%']",
    "tree_check.loc['shallow tree', 'train_accuracy_%'] < 90",
    "abs(np.mean(left_out) - 0.368) < 0.01",
    "vote30_acc > boot_acc.max()",
    "abs(100 * forest.oob_score_ - board.loc['Random forest (200 trees)', 'accuracy_%']) < 1.5",
    "abs(alpha1 - ada.estimator_weights_[0]) < 1e-9",
    "ada.estimator_errors_[1:6].mean() > ada.estimator_errors_[0]",
    "board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].min() > board.loc['Single deep tree', 'accuracy_%'] + 1.5",
    "hgb_es.n_iter_ < 500",
    "trees_curve.loc[200, 'Random forest'] > trees_curve.loc[1, 'Random forest'] + 2",
    "trees_curve.loc[50, 'Random forest'] > trees_curve.loc[10, 'Random forest']",
    "abs(trees_curve.loc[200, 'Random forest'] - trees_curve.loc[100, 'Random forest']) < 0.5",
    "trees_curve.loc[1, 'HistGB (rounds)'] < trees_curve.loc[200, 'HistGB (rounds)'] - 2",
    "abs(board_all.loc['Stacking (3 models + logistic)', 'accuracy_%'] - max(member_acc.values())) < 1.5",
    "recall.idxmax() == 'BOMBAY'",
    "{class_names[pa], class_names[pb]} == {'SIRA', 'DERMASON'}",
    "importance.corr(method='spearman').iloc[0, 1] < 0.4",
    "trees_curve['HistGB (rounds)'].max() > trees_curve.loc[200, 'HistGB (rounds)'] + 0.2",
    "trees_curve['HistGB (rounds)'].idxmax() <= 50",
    "board[board.family.isin(['bagging family', 'boosting'])].drop('AdaBoost (100 trees)')['accuracy_%'].pipe(lambda s: s.max() - s.min()) < 1.3",
    "board[board.family.isin(['bagging family', 'boosting'])]['accuracy_%'].idxmin() == 'AdaBoost (100 trees)'",
    "size_r > 0.95",
    "reject_table['accuracy_on_auto_%'].is_monotonic_increasing",
    "vote_share[~vote_correct].mean() < vote_share[vote_correct].mean() - 0.15",
    "auto_acc >= TARGET_ACC and system_acc > 100 * vote_correct.mean()",
]

# ==================================================================================================== NB2
NOTEBOOKS["2"] = dict(
    file="S1_NB2_Ensemble_Yield_N_Recommendation", title="Yield prediction and an N recommendation (Las Rosas maize)",
    parts="≈ 20 min · regression ensembles, blocked CV, partial dependence, EONR",
    intro="""
An on-farm nitrogen trial in maize: six N rates in strips across a field with hills and low areas, yield measured by a
combine's yield monitor at thousands of points. We predict yield with a linear model, a random forest and gradient
boosting, validate them **honestly** (neighbouring points are not independent), and turn the ensemble's N-response
curves into an **economically optimal N rate** for each landscape position.
""",
    cells=[
        SETUP_S1,
        M("## 1 · The trial"),
        M("""
Las Rosas farm, Córdoba, Argentina, 1999 and 2001. Each row is one yield-monitor point: yield (quintals per ha; 1 q = 100 kg),
the N rate of its strip, the **landscape position** (`topo`: W = west slope, HT = hilltop, E = east slope, LO = low area), the soil
**brightness value** `bv` from imagery (a proxy for soil organic matter: brighter soils usually hold less), and the replicate block.
"""),
        C('''
corn = pd.read_csv(data_path("lasrosas_corn.csv"))
TOPOS = ["W", "HT", "E", "LO"]          # west slope, hilltop, east slope, low area (west -> east across the field)
print(f"{len(corn):,} yield-monitor points | years {sorted(corn['year'].unique())} | landscape positions {TOPOS}")
for yr, part in corn.groupby("year"):
    print(yr, "N rates (kg N/ha):", sorted(part["n_kg_ha"].unique()))
mean_yield = corn.pivot_table(index="topo", columns="year", values="yield_q_ha", aggfunc="mean").loc[TOPOS]
mean_yield.round(1)
'''),
        C('''
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (yr, part) in zip(axes, corn.groupby("year")):
    for t in TOPOS:
        m = part[part["topo"] == t].groupby("n_kg_ha")["yield_q_ha"].mean()
        ax.plot(m.index, m.values, "o-", ms=4, label=t)
    ax.set_title(str(yr))
    ax.set_xlabel("N rate (kg N/ha)")
axes[0].set_ylabel("mean yield (q/ha)")
axes[1].legend(title="landscape", fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
plt.show()
n_gain = corn.groupby(["year", "n_kg_ha"])["yield_q_ha"].mean().groupby("year").agg(lambda s: s.iloc[-1] - s.iloc[0])
topo_range = mean_yield.max() - mean_yield.min()
'''),
        I("""
The landscape dominates: in 2001 the low area yields {{lo_2001}} q/ha on average and the hilltop only {{ht_2001}} q/ha (a range of
{{topo_range_2001}} q/ha across positions; {{topo_range_1999}} q/ha in 1999). Nitrogen matters much less: the highest rate yields
{{n_gain_1999}} q/ha more than no N in 1999 and {{n_gain_2001}} q/ha more in 2001. The N rates also differ between the two years.
A good model must capture the landscape-by-year pattern, and the N response must be read **within** each landscape position.
"""),
        M("## 2 · Three models"),
        M("""
* An **agronomist's linear model**: N and N² (a curved response), landscape, N × landscape, year × landscape and `bv`. Every
  interaction had to be written by hand.
* A **random forest** and **gradient boosting** on the plain inputs (N, `bv`, year, landscape): they find curves and interactions
  by themselves.
"""),
        C('''
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score

def tree_features(d):
    """Plain inputs: N rate, soil brightness, year and landscape position (one 0/1 column each)."""
    f = pd.DataFrame({"n_kg_ha": d["n_kg_ha"], "bv": d["bv"], "year_2001": (d["year"] == 2001).astype(float)})
    for t in TOPOS:
        f[f"topo_{t}"] = (d["topo"] == t).astype(float)
    return f

def linear_features(d):
    """The same inputs plus N squared and the interactions an agronomist would specify (W is the reference)."""
    f = tree_features(d)
    f["n_sq"] = f["n_kg_ha"] ** 2
    for t in TOPOS[1:]:
        f[f"n_x_{t}"] = f["n_kg_ha"] * f[f"topo_{t}"]
        f[f"y2001_x_{t}"] = f["year_2001"] * f[f"topo_{t}"]
    return f.drop(columns="topo_W")

LIN, RF, GB = "Linear model", "Random forest", "Gradient boosting"
def corn_models():
    return {LIN: (LinearRegression(), linear_features),
            RF: (RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=1), tree_features),
            GB: (GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0), tree_features)}
y_corn = corn["yield_q_ha"]
print("models ready; tree inputs:", list(tree_features(corn).columns))
'''),
        M("## 3 · Honest validation for field data"),
        M("""
Yield-monitor points a few metres apart share soil, water and machine effects. **Random K-fold cross-validation** puts each point's
neighbours in the training set, so the model is tested on near-copies of what it has seen. **Blocked cross-validation** holds out a
whole spatial block at a time: here the 6 strip blocks (3 replicate blocks × 2 years), each containing every N rate and landscape position.
"""),
        FLOW("blocked_cv", "Random versus blocked cross-validation for field data"),
        C('''
blocks = corn["year"].astype(str) + "-" + corn["rep"]          # 6 spatial blocks of strips
cv_rows = []
for name, (model, make_x) in corn_models().items():
    for cv_name, cv, groups in [("random 5-fold", KFold(5, shuffle=True, random_state=0), None),
                                ("blocked (6 strip blocks)", LeaveOneGroupOut(), blocks)]:
        pred = cross_val_predict(model, make_x(corn), y_corn, cv=cv, groups=groups)
        cv_rows.append({"model": name, "CV": cv_name, "RMSE_q_ha": np.sqrt(mean_squared_error(y_corn, pred)), "R2": r2_score(y_corn, pred)})
cv_board = pd.DataFrame(cv_rows).pivot(index="model", columns="CV", values=["RMSE_q_ha", "R2"])
cv_board.round(3)
'''),
        I("""
For every model, blocked CV gives a larger error than random CV: random CV is **optimistic**, here by {{opt_min}}-{{opt_max}} % in RMSE.
The gap is modest because the inputs (N rate, brightness, landscape, year) do not pin down where a point lies; the next cell shows what
happens when they do. Under
honest blocked CV the best model is **{{best_cv_model}}** (RMSE {{best_cv_rmse}} q/ha, R² {{best_cv_r2}}); the random forest reaches
{{rf_cv_rmse}} q/ha and the agronomist's linear model {{lin_cv_rmse}} q/ha (R² {{lin_cv_r2}}). The ensembles found the curves and
interactions without being told; the linear model needed them written out, and is still behind.
"""),
        C('''
# What if the model may also use the GPS coordinates of each point?
X_geo = tree_features(corn).assign(lat=corn["lat"], long=corn["long"])
geo_rf = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
geo_r2 = {}
for cv_name, cv, groups in [("random 5-fold", KFold(5, shuffle=True, random_state=0), None), ("blocked", LeaveOneGroupOut(), blocks)]:
    geo_pred = cross_val_predict(geo_rf, X_geo, y_corn, cv=cv, groups=groups)
    geo_r2[cv_name] = r2_score(y_corn, geo_pred)
    print(f"random forest + coordinates, {cv_name:14s}: RMSE {np.sqrt(mean_squared_error(y_corn, geo_pred)):.2f} q/ha, R2 {geo_r2[cv_name]:.3f}")
'''),
        I("""
With coordinates, random CV reports R² = **{{geo_rand_r2}}**, an apparently excellent model. Blocked CV gives {{geo_block_r2}}. The
"excellent" model has partly learned **where** each point is and copies the yield of its neighbours: useful for mapping this field,
useless for a new field. Whenever data have a spatial, temporal or grouped structure (plots, farms, years, villages), validate by
**leaving out whole groups**.
"""),
        TEACH("""
Ask: "a colleague reports R² = 0.95 for a yield model built from yield-monitor points; what is your first question?" (How was it
validated?) Field trials, multi-location trials, plots within farms and repeated seasons all need grouped or blocked CV. Leaving out
a whole **year** is the hardest and most honest test: Exercise 4.
"""),
        X("Exercise 4 · Can 1999 predict 2001?",
          "Train gradient boosting on **1999 only** (drop the year column) and predict **2001**. Report RMSE and R². "
          "What does this tell you about using one season to predict another?",
          '''
train99, test01 = corn[corn["year"] == 1999], corn[corn["year"] == ____]
gb_year = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0)
gb_year.fit(tree_features(train99).drop(columns="year_2001"), train99["yield_q_ha"])
p01 = gb_year.predict(tree_features(test01).drop(columns="year_2001"))
print(np.sqrt(mean_squared_error(test01["yield_q_ha"], p01)), r2_score(test01["yield_q_ha"], p01))
''', '''
train99, test01 = corn[corn["year"] == 1999], corn[corn["year"] == 2001]
gb_year = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0)
gb_year.fit(tree_features(train99).drop(columns="year_2001"), train99["yield_q_ha"])
p01 = gb_year.predict(tree_features(test01).drop(columns="year_2001"))
print(f"1999 -> 2001: RMSE {np.sqrt(mean_squared_error(test01['yield_q_ha'], p01)):.1f} q/ha, "
      f"R2 {r2_score(test01['yield_q_ha'], p01):.2f}")
# Much worse than any CV score above: 2001 was a different season (the low area yielded far more, the hilltop less).
# Two seasons cannot tell us how the next season will behave.
'''),
        M("## 4 · N-response curves from the ensemble (partial dependence)"),
        M("""
A **partial-dependence curve** asks the model: "if every point of the hilltop had received N rate n (keeping its own soil and year),
what would the average yield be?" We repeat this for n = 0, 5, ..., 125 kg N/ha and for each landscape position, with all three models
fitted on all the data.
"""),
        C('''
N_GRID = np.arange(0, 126, 5.0)          # 0 ... 125 kg N/ha: inside the tested range of both years

def response_curve(model, make_x, topo):
    """Average predicted yield of all points of one landscape position, had every point received N rate n."""
    pts = corn[corn["topo"] == topo]
    grid = pd.concat([pts.assign(n_kg_ha=n) for n in N_GRID], ignore_index=True)
    return model.predict(make_x(grid)).reshape(len(N_GRID), len(pts)).mean(axis=1)

final_models = {name: (model.fit(make_x(corn), y_corn), make_x) for name, (model, make_x) in corn_models().items()}
curves = pd.DataFrame({(name, t): response_curve(m, make_x, t) for name, (m, make_x) in final_models.items() for t in TOPOS},
                      index=N_GRID)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, t in zip(axes, TOPOS):
    for name, colour in [(GB, "#C0632B"), (RF, "#1F5C8B"), (LIN, "#9fb0ba")]:
        ax.plot(N_GRID, curves[(name, t)], color=colour, lw=2, label=name)
    ax.set_title(f"landscape {t}")
    ax.set_xlabel("N rate (kg N/ha)")
axes[0].set_ylabel("predicted yield (q/ha)")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.show()
pd_gain = {t: curves[(GB, t)].iloc[-1] - curves[(GB, t)].iloc[0] for t in TOPOS}
print("gradient boosting, yield gain from 0 to 125 kg N/ha (q/ha):", {t: round(v, 1) for t, v in pd_gain.items()})
'''),
        I("""
The tree ensembles draw **step-shaped** curves (trees can only split between the tested rates) and the linear model a smooth parabola,
but the message is consistent: the
response to N is **largest on the {{max_resp_topo}}** ({{max_resp}} q/ha from 0 to 125 kg N/ha, gradient boosting) and **smallest on the
{{min_resp_topo}}** ({{min_resp}} q/ha). The landscape positions differ far more in their yield level than in their response to N.
"""),
        M("## 5 · The economically optimal N rate (EONR)"),
        M("""
Extra nitrogen pays as long as the extra grain is worth more than the extra N. With the **price ratio** r = (price of 1 kg N) ÷
(price of 1 kg grain), i.e. the kilograms of grain needed to pay for one kilogram of N, the optimum is where the response curve's slope
equals r: dY/dN = r. We smooth each curve with a quadratic Y = a₀ + a₁N + a₂N² and find the N that maximises
**net return = 100 × (Y(N) − Y(0)) − r × N** (kg grain-equivalent per ha; ×100 converts q to kg). Because the three models give
somewhat different curves, we also **average the three curves** (model averaging: one more ensemble) and use that for the decision.
"""),
        FLOW("eonr", "From an ensemble's response curve to an N recommendation"),
        C('''
PRICE_RATIO = 6.0    # ASSUMPTION: kg of grain that pay for 1 kg of N (price of N per kg / price of grain per kg). Edit it.
TOLERANCE = 25       # kg grain/ha: net returns closer than this to the best are treated as equally good
N_FINE = np.arange(0, 125.01, 0.5)
AVG = "Average of 3 models"
for t in TOPOS:
    curves[(AVG, t)] = curves[[(m, t) for m in (LIN, RF, GB)]].mean(axis=1)

def eonr(curve, ratio, tol=TOLERANCE):
    """Quadratic smooth of a response curve, then the N rate with the highest net return (and the near-optimal range)."""
    a2, a1, a0 = np.polyfit(N_GRID, curve, 2)
    fit = a0 + a1 * N_FINE + a2 * N_FINE ** 2
    net = 100 * (fit - fit[0]) - ratio * N_FINE           # kg grain gained per ha minus the N cost in kg grain
    i = int(np.argmax(net))
    near = N_FINE[net >= net[i] - tol]
    return {"EONR": N_FINE[i], "yield_0N": fit[0], "yield_EONR": fit[i], "net_gain_kg": net[i],
            "near_lo": near.min(), "near_hi": near.max(), "slope_0N": 100 * a1}

eonr_rows = []
for t in TOPOS:
    avg_t = eonr(curves[(AVG, t)], PRICE_RATIO)
    eonr_rows.append({"landscape": t, "EONR_linear": eonr(curves[(LIN, t)], PRICE_RATIO)["EONR"],
                      "EONR_RF": eonr(curves[(RF, t)], PRICE_RATIO)["EONR"], "EONR_GB": eonr(curves[(GB, t)], PRICE_RATIO)["EONR"],
                      "EONR_average": avg_t["EONR"], "near_optimal_range": f"{avg_t['near_lo']:.0f}-{avg_t['near_hi']:.0f}",
                      "slope_at_0N_kg_per_kg": avg_t["slope_0N"], "yield_0N_q": avg_t["yield_0N"],
                      "yield_EONR_q": avg_t["yield_EONR"], "net_gain_kg_grain": avg_t["net_gain_kg"]})
eonr_table = pd.DataFrame(eonr_rows).set_index("landscape")
print(f"price ratio r = {PRICE_RATIO} kg grain per kg N (assumption); near-optimal = within {TOLERANCE} kg grain/ha of the best")
eonr_table.round(1)
'''),
        C('''
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, t in zip(axes, TOPOS):
    for name, colour in [(LIN, "#9fb0ba"), (RF, "#1F5C8B"), (GB, "#C0632B"), (AVG, "#0F1D26")]:
        a2, a1, a0 = np.polyfit(N_GRID, curves[(name, t)], 2)
        ax.plot(N_FINE, 100 * (a1 * N_FINE + a2 * N_FINE ** 2) - PRICE_RATIO * N_FINE, color=colour,
                lw=3 if name == AVG else 1.5, label=name)
    ax.axvspan(*[float(v) for v in eonr_table.loc[t, "near_optimal_range"].split("-")], color="#C6E84B", alpha=0.35)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"landscape {t}")
    ax.set_xlabel("N rate (kg N/ha)")
axes[0].set_ylabel("net return (kg grain/ha)")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.show()
'''),
        I("""
At the assumed price ratio of **{{ratio}} kg grain per kg N**, the averaged curves put the EONR at **{{eonr_W}}** (W), **{{eonr_HT}}**
(HT), **{{eonr_E}}** (E) and **{{eonr_LO}}** (LO) kg N/ha. The models agree on the hilltop (EONR {{ht_min}}-{{ht_max}} kg N/ha),
where the first kilogram of N returns about {{ht_slope}} kg of grain, far above the price ratio. Elsewhere the first kilogram returns
only {{low_slope_min}}-{{low_slope_max}} kg of grain, close to the price ratio, and the single models disagree widely (on the {{wide_topo}}
from {{wide_min}} to {{wide_max}} kg N/ha). The green bands show why this matters less than it seems: the net return is **flat** near the
optimum, and every rate inside the band earns within {{tol}} kg grain/ha of the best.
"""),
        TEACH("""
The flat payoff is the most important economic lesson of N trials: being 20-30 kg N/ha away from the optimum usually costs very little,
so a robust, simple recommendation is better than a falsely precise one. Ask the economists in the room to read the green bands aloud.
"""),
        X("Exercise 5 · Prices change",
          "Recompute the EONR of the averaged curves for price ratios **3** (cheap N) and **10** (expensive N).",
          '''
for r in [3, ____]:
    print(r, {t: eonr(curves[(AVG, t)], r)["EONR"] for t in TOPOS})
''', '''
ratio_table = pd.DataFrame({r: {t: eonr(curves[(AVG, t)], r)["EONR"] for t in TOPOS} for r in [3, PRICE_RATIO, 10]})
ratio_table.columns = [f"r = {r}" for r in ratio_table.columns]
ratio_table
# Cheap N pushes every EONR up; expensive N pushes it down, on the weakly responding positions to zero.
# The Part C explorer (C4) does the same with a slider.
'''),
        C('''
# Does variable-rate N pay compared with one uniform rate for the whole field?
share = corn["topo"].value_counts(normalize=True).reindex(TOPOS)
field_curve = sum(share[t] * curves[(AVG, t)] for t in TOPOS)
uniform = eonr(field_curve, PRICE_RATIO)

def net_at(curve, n, ratio):
    a2, a1, a0 = np.polyfit(N_GRID, curve, 2)
    return 100 * (a1 * n + a2 * n ** 2) - ratio * n

variable_net = sum(share[t] * eonr_table.loc[t, "net_gain_kg_grain"] for t in TOPOS)
uniform_net = sum(share[t] * net_at(curves[(AVG, t)], uniform["EONR"], PRICE_RATIO) for t in TOPOS)
vr_gain = variable_net - uniform_net
print(f"uniform EONR {uniform['EONR']:.1f} kg N/ha: net gain {uniform_net:.0f} kg grain/ha over no N")
print(f"variable rate by landscape: net gain {variable_net:.0f} kg grain/ha -> extra {vr_gain:.0f} kg grain/ha for variable-rate N")
'''),
        I("""
One uniform rate for the whole field would be {{uni_eonr}} kg N/ha, returning {{uni_net}} kg grain/ha more than no N (after paying for
the N). Matching the rate to the landscape position adds only about **{{vr_gain}} kg grain/ha**: real, but small next to the yield
differences between positions and to the uncertainty of the curves. Whether variable-rate application pays depends on the cost of
the equipment and of mapping the zones.
"""),
        M("## 6 · Recommendation"),
        C('''
recommend = pd.DataFrame({
    "landscape": ["west slope (W)", "hilltop (HT)", "east slope (E)", "low area (LO)"],
    "recommended_N_kg_ha": [int(5 * round(eonr_table.loc[t, "EONR_average"] / 5)) for t in TOPOS],
    "near_optimal_range": [eonr_table.loc[t, "near_optimal_range"] for t in TOPOS],
    "range_of_single_models": [f"{eonr_table.loc[t, ['EONR_linear', 'EONR_RF', 'EONR_GB']].min():.0f}-"
                               f"{eonr_table.loc[t, ['EONR_linear', 'EONR_RF', 'EONR_GB']].max():.0f}" for t in TOPOS],
    "expected_yield_q_ha": [round(eonr_table.loc[t, "yield_EONR_q"], 1) for t in TOPOS],
    "net_gain_kg_grain_ha": [round(eonr_table.loc[t, "net_gain_kg_grain"]) for t in TOPOS]}).set_index("landscape")
print(f"price ratio {PRICE_RATIO} kg grain per kg N (assumption); uniform alternative {5 * round(uniform['EONR'] / 5)} kg N/ha")
recommend
'''),
        I("""
**Recommendation** (price ratio {{ratio}}, an assumption): about **{{rec_HT}} kg N/ha on the hilltop**, {{rec_W}} on the west slope,
{{rec_E}} on the east slope and {{rec_LO}} in the low area, or a single {{rec_uni}} kg N/ha if variable-rate equipment is not
available. The hilltop is the one position where the extra N clearly pays; on the others any rate in the near-optimal range is
economically equivalent.

**Caveats.** Two seasons on one farm in Argentina; the two years behaved very differently (Exercise 4), so these rates are a starting
point for local trials, not a prescription for other fields. The curves come from models of yield-monitor data, the N rates were not
the same in both years, the quadratic smoothing is a choice, and no confidence interval is shown (a bootstrap over strip blocks would
give one). Change the price ratio to your own prices: the EONR moves a lot with it (Exercise 5, Part C explorer C4).
"""),
        TEACH("""
Close the loop with the economists in the room: the models provide the response curves; prices and risk attitude provide the decision.
Ask what a farmer facing subsidised urea (a much lower price ratio) would do: move the slider in Part C (C4).
"""),
    ],
)

KEYS["2"] = {
    "lo_2001": "round(mean_yield.loc['LO', 2001], 1)", "ht_2001": "round(mean_yield.loc['HT', 2001], 1)",
    "topo_range_2001": "round(topo_range[2001], 1)", "topo_range_1999": "round(topo_range[1999], 1)",
    "n_gain_1999": "round(n_gain[1999], 1)", "n_gain_2001": "round(n_gain[2001], 1)",
    "opt_min": "int(round(min(100 * (cv_board.loc[m, ('RMSE_q_ha', 'blocked (6 strip blocks)')] / cv_board.loc[m, ('RMSE_q_ha', 'random 5-fold')] - 1) for m in cv_board.index)))",
    "opt_max": "int(round(max(100 * (cv_board.loc[m, ('RMSE_q_ha', 'blocked (6 strip blocks)')] / cv_board.loc[m, ('RMSE_q_ha', 'random 5-fold')] - 1) for m in cv_board.index)))",
    "best_cv_model": "cv_board[('RMSE_q_ha', 'blocked (6 strip blocks)')].idxmin()",
    "best_cv_rmse": "round(cv_board[('RMSE_q_ha', 'blocked (6 strip blocks)')].min(), 2)",
    "best_cv_r2": "round(cv_board.loc[cv_board[('RMSE_q_ha', 'blocked (6 strip blocks)')].idxmin(), ('R2', 'blocked (6 strip blocks)')], 3)",
    "rf_cv_rmse": "round(cv_board.loc[RF, ('RMSE_q_ha', 'blocked (6 strip blocks)')], 2)",
    "lin_cv_rmse": "round(cv_board.loc[LIN, ('RMSE_q_ha', 'blocked (6 strip blocks)')], 2)",
    "lin_cv_r2": "round(cv_board.loc[LIN, ('R2', 'blocked (6 strip blocks)')], 3)",
    "geo_rand_r2": "round(geo_r2['random 5-fold'], 3)", "geo_block_r2": "round(geo_r2['blocked'], 3)",
    "max_resp_topo": "{'W': 'west slope (W)', 'HT': 'hilltop (HT)', 'E': 'east slope (E)', 'LO': 'low area (LO)'}[max(pd_gain, key=pd_gain.get)]",
    "max_resp": "round(max(pd_gain.values()), 1)",
    "min_resp_topo": "{'W': 'west slope (W)', 'HT': 'hilltop (HT)', 'E': 'east slope (E)', 'LO': 'low area (LO)'}[min(pd_gain, key=pd_gain.get)]",
    "min_resp": "round(min(pd_gain.values()), 1)",
    "ratio": "PRICE_RATIO", "tol": "TOLERANCE",
    "eonr_W": "eonr_table.loc['W', 'EONR_average']", "eonr_HT": "eonr_table.loc['HT', 'EONR_average']",
    "eonr_E": "eonr_table.loc['E', 'EONR_average']", "eonr_LO": "eonr_table.loc['LO', 'EONR_average']",
    "ht_min": "eonr_table.loc['HT', ['EONR_linear', 'EONR_RF', 'EONR_GB']].min()",
    "ht_max": "eonr_table.loc['HT', ['EONR_linear', 'EONR_RF', 'EONR_GB']].max()",
    "ht_slope": "round(eonr_table.loc['HT', 'slope_at_0N_kg_per_kg'], 1)",
    "low_slope_min": "round(eonr_table.drop('HT')['slope_at_0N_kg_per_kg'].min(), 1)",
    "low_slope_max": "round(eonr_table.drop('HT')['slope_at_0N_kg_per_kg'].max(), 1)",
    "wide_topo": "{'W': 'west slope', 'HT': 'hilltop', 'E': 'east slope', 'LO': 'low area'}[(eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].max(axis=1) - eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].min(axis=1)).idxmax()]",
    "wide_min": "eonr_table.loc[(eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].max(axis=1) - eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].min(axis=1)).idxmax(), ['EONR_linear', 'EONR_RF', 'EONR_GB']].min()",
    "wide_max": "eonr_table.loc[(eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].max(axis=1) - eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].min(axis=1)).idxmax(), ['EONR_linear', 'EONR_RF', 'EONR_GB']].max()",
    "uni_eonr": "uniform['EONR']", "uni_net": "int(round(uniform_net))", "vr_gain": "int(round(vr_gain))",
    "rec_W": "int(recommend['recommended_N_kg_ha'].iloc[0])", "rec_HT": "int(recommend['recommended_N_kg_ha'].iloc[1])",
    "rec_E": "int(recommend['recommended_N_kg_ha'].iloc[2])", "rec_LO": "int(recommend['recommended_N_kg_ha'].iloc[3])",
    "rec_uni": "int(5 * round(uniform['EONR'] / 5))",
    # exported for the page (Part C explorers); not shown in the notebook
    "eonr_json": "json.dumps({'grid': N_GRID.tolist(), 'topos': TOPOS, 'ratio': PRICE_RATIO, 'tol': TOLERANCE, "
                 "'share': {t: round(float(share[t]), 4) for t in TOPOS}, "
                 "'curves': {m: {t: [round(float(v), 3) for v in curves[(m, t)]] for t in TOPOS} for m in [AVG, GB, RF, LIN]}, "
                 "'eonr': {m: {t: float(eonr(curves[(m, t)], PRICE_RATIO)['EONR']) for t in TOPOS} for m in [AVG, GB, RF, LIN]}})",
    "cv_json": "pd.DataFrame(cv_rows).round(4).to_json(orient='records')",
    "slice_json": "corn[corn['year'] == 2001].sample(500, random_state=0)[['bv', 'yield_q_ha']].round(2).values.tolist()",
}
CHECKS["2"] = [
    "mean_yield.loc['LO', 2001] > mean_yield.loc['HT', 2001] + 30",
    "(mean_yield.idxmin() == 'HT').all() and (mean_yield.idxmax() == 'LO').all()",
    "(topo_range > n_gain.values).all()",
    "all(cv_board.loc[m, ('RMSE_q_ha', 'blocked (6 strip blocks)')] > cv_board.loc[m, ('RMSE_q_ha', 'random 5-fold')] for m in cv_board.index)",
    "cv_board[('RMSE_q_ha', 'blocked (6 strip blocks)')].idxmin() in (RF, GB)",
    "cv_board.loc[LIN, ('RMSE_q_ha', 'blocked (6 strip blocks)')] > cv_board.loc[RF, ('RMSE_q_ha', 'blocked (6 strip blocks)')]",
    "geo_r2['random 5-fold'] > 0.9 and geo_r2['random 5-fold'] - geo_r2['blocked'] > 0.03",
    "max(pd_gain, key=pd_gain.get) == 'HT'",
    "min(pd_gain.values()) > 0",
    "eonr_table['EONR_average'].idxmax() == 'HT'",
    "0 < eonr_table['EONR_average'].min() and eonr_table['EONR_average'].max() < 125",
    "eonr_table.loc['HT', ['EONR_linear', 'EONR_RF', 'EONR_GB']].max() - eonr_table.loc['HT', ['EONR_linear', 'EONR_RF', 'EONR_GB']].min() <= 20",
    "(eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].max(axis=1) - eonr_table[['EONR_linear', 'EONR_RF', 'EONR_GB']].min(axis=1)).max() > 40",
    "eonr_table.loc['HT', 'slope_at_0N_kg_per_kg'] > 2 * PRICE_RATIO",
    "eonr_table.drop('HT')['slope_at_0N_kg_per_kg'].max() < 2 * PRICE_RATIO",
    "all(float(eonr_table.loc[t, 'near_optimal_range'].split('-')[1]) - float(eonr_table.loc[t, 'near_optimal_range'].split('-')[0]) >= 30 for t in TOPOS)",
    "vr_gain >= 0 and vr_gain < 0.5 * variable_net",
    "(mean_yield.max() - mean_yield.min()).min() > 10",
]
