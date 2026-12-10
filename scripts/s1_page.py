"""Session 1 page configuration: theory (Part A), session plan, Part C explorers, references.

Numbers quoted on the page come from results/s1_nb1_keys.json and results/s1_nb2_keys.json, written when the notebooks
are executed (common/nbbuild.py s1). Run the notebooks first, then common/sitebuild.py s1.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

META = {"ho": "s1", "label": "Session 1", "id": "s1", "title": "Ensemble Learning", "short": "Ensemble learning",
        "page": "ensemble.html",
        "lead": "Why many imperfect models beat one, and how to use them for agricultural decisions: bagging, random forests, "
                "boosting (AdaBoost, gradient boosting, XGBoost, LightGBM), voting and stacking, honest validation of field data, "
                "interpretation, and confidence-based decision rules, with seed grading from grain images and an N recommendation "
                "for maize as worked examples."}


def _keys(n):
    f = ROOT / "results" / f"s1_nb{n}_keys.json"
    return json.loads(f.read_text()) if f.exists() else {}


K1, K2 = _keys(1), _keys(2)


def k1(name):
    return K1.get(name, "…")


def k2(name):
    return K2.get(name, "…")


def F(name, caption):
    return f'<div class="flow-widget" data-flow="{name}" data-caption="{caption}"></div>'


def method_box(plain, formula, params, when, mistake):
    return (f'<div class="grid2"><div><div class="box key"><div class="box-title">In plain words</div>{plain}</div>'
            f'<div class="box warn"><div class="box-title">Common mistake</div>{mistake}</div></div>'
            f'<div><div class="formula">{formula}</div>'
            f'<div class="box stat"><div class="box-title">Main settings</div>{params}</div>'
            f'<div class="box try"><div class="box-title">Use it when</div>{when}</div></div></div>')


THEORY_TOC = [
    ("t-why", "A1 · Why ensembles work"), ("t-tree", "A2 · The base learner: trees"), ("t-bag", "A3 · Bagging and OOB"),
    ("t-rf", "A4 · Random forest, Extra-Trees"), ("t-ada", "A5 · AdaBoost"), ("t-gbm", "A6 · Gradient boosting"),
    ("t-stack", "A7 · Voting and stacking"), ("t-eval", "A8 · Evaluating ensembles"), ("t-interp", "A9 · Interpreting ensembles"),
    ("t-decide", "A10 · Ensembles for decisions"), ("t-summary", "A11 · Comparison and workflow"),
]

STYLE = '''<style>
.s1 .formula small{display:block;color:#5D6D75;font-size:12.5px;margin-top:3px}
.s1 table.plain td,.s1 table.plain th{vertical-align:top}
.s1 .agex td:first-child{font-weight:600;white-space:nowrap}
.s1 .cmp td:first-child{font-weight:600}
.s1 .price-in{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:14px}
.s1 .price-in input{width:120px}
</style>'''

THEORY = STYLE + f'''
<div class="s1">
<section id="t-why">
<h2>A1 · Why ensembles work: the wisdom of crowds, made precise</h2>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">In plain words</div>An <b>ensemble</b> is a team of models whose answers are combined by a vote or an
average. A team beats its members when two conditions hold: each member is <b>better than guessing</b>, and the members make <b>different
mistakes</b>. In 1907 Francis Galton collected 787 guesses of the weight of an ox at a country fair; the median guess (1,207 lb) was within
1 % of the true weight (1,198 lb). No single guesser was that reliable.</div>
<div class="formula">Condorcet jury theorem (1785): n independent voters, each right with probability p &gt; ½<br>
P(majority right) = Σ<sub>k &gt; n/2</sub> C(n,k) p<sup>k</sup>(1 − p)<sup>n−k</sup> → 1 as n → ∞
<small>p = 0.7: one model 70 %, 11 models 92 %, 51 models 99.8 %. With p &lt; ½ the majority gets <i>worse</i> as n grows.</small></div>
<div class="formula">Expected error = noise + bias² + variance<br>E[(y − f̂(x))²] = σ²<sub>ε</sub> + [E f̂(x) − f(x)]² + Var[f̂(x)]
<small>Noise cannot be removed. Bagging and forests cut <b>variance</b>; boosting cuts <b>bias</b> (and some variance).</small></div>
</div>
<div>
<div class="formula">Ambiguity decomposition (averaging, squared error; Krogh &amp; Vedelsby 1995)<br>
error of the average = average member error − average spread of members around the ensemble
<small>Diversity (spread) is not a side effect: it is exactly what the average gains.</small></div>
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>30 decision trees, each grown on a bootstrap sample of the
same 3,000 bean grains, score {k1("boot_min")}-{k1("boot_max")} % on new grains (mean {k1("boot_mean")} %). Their <b>majority vote</b> scores
<b>{k1("vote30_acc")} %</b>, better than every one of them. Nothing new was learned: averaging cancelled individual mistakes.</div>
<table class="plain agex"><thead><tr><th>Agricultural use</th><th>Typical ensemble</th></tr></thead><tbody>
<tr><td>Yield forecasting</td><td>random forest / gradient boosting on weather, soil and satellite indices; averages of crop-model runs</td></tr>
<tr><td>Disease and pest forewarning</td><td>boosted trees on weather windows (leaf wetness, humidity, temperature); vote share as alert confidence</td></tr>
<tr><td>Crop-type mapping from satellite images</td><td>random forest is the most widely used classifier for Sentinel-2 / Landsat crop maps (Belgiu &amp; Drăguţ 2016)</td></tr>
<tr><td>Seed grading, quality inspection</td><td>forests, boosting and stacking on image features (Notebook 1: Dry Bean, Koklu &amp; Ozkan 2020)</td></tr>
<tr><td>N, irrigation and input recommendations</td><td>response curves from ensembles, turned into an economic optimum (Notebook 2)</td></tr>
</tbody></table>
</div></div>
<p>Try it: the <a href="#c-crowd">C1 crowd explorer</a> lets you change the number of models, their accuracy and how alike they are.</p>
{F("crowd", "Why a crowd of models can beat its best member")}
</section>

<section id="t-tree">
<h2>A2 · The base learner: decision trees, and why a deep tree is unstable</h2>
{method_box("A tree asks yes/no questions about the predictors (&ldquo;is the grain area &le; 44,000 pixels?&rdquo;) and splits the data into ever purer groups; each final group (leaf) predicts its majority class or mean value. Trees need no scaling, handle mixed predictors and interactions, and are easy to read when small.",
            "Gini impurity G = 1 − Σ<sub>k</sub> p<sub>k</sub>² &nbsp;·&nbsp; entropy H = −Σ p<sub>k</sub> log₂ p<sub>k</sub><br>regression: split to minimise Σ<sub>left</sub>(y − ȳ<sub>L</sub>)² + Σ<sub>right</sub>(y − ȳ<sub>R</sub>)²",
            "<b>max_depth</b>, <b>min_samples_leaf</b>, min_samples_split, max_leaf_nodes, ccp_alpha (pruning).",
            "You need transparent rules (a key for extension staff), and as the building block of every ensemble in this session.",
            "Trusting a deep tree: it fits the training data perfectly and changes a lot with a slightly different sample (high variance). A depth-3 tree is stable but crude (high bias).")}
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>A fully grown tree on 3,000 bean grains has {k1("deep_leaves")} leaves, is
{k1("deep_train_acc")} % right on its own training grains and {k1("deep_test_acc")} % right on new grains. A depth-3 tree: {k1("shallow_train_acc")} %
in training, {k1("shallow_test_acc")} % on new grains. The trees of a forest are deep on purpose: averaging removes the variance, not the flexibility.</div>
{F("tree", "How a decision tree grades a grain")}
</section>

<section id="t-bag">
<h2>A3 · Bagging, the bootstrap and the out-of-bag estimate</h2>
{method_box("Bootstrap aggregating (Breiman 1996): draw many bootstrap samples (n rows with replacement), grow one deep tree on each, and let them vote or average. Each tree is noisy in its own way; the average is stable.",
            "P(a row is never drawn) = (1 − 1/n)<sup>n</sup> → e<sup>−1</sup> ≈ 0.368<br>Var(average of B models) = ρσ² + (1 − ρ)σ²/B"
            "<small>σ² = variance of one model, ρ = correlation between two models. More trees shrink only the second term; the floor ρσ² stays.</small>",
            "<b>n_estimators</b> B (100-500), <b>max_samples</b> (bootstrap size), <b>oob_score=True</b> for the free out-of-bag estimate.",
            "The base model is unstable (deep trees, also neural networks). Bagging a stable model (linear regression, k-NN with large k) changes almost nothing.",
            "Expecting bagging to fix bias: averaging many shallow, biased trees gives a stable but still biased model. Bag <b>deep</b> trees.")}
<div class="grid2">
<div class="box stat"><div class="box-title">Out-of-bag (OOB) estimate</div>Each row is missing from about 36.8 % of the bootstrap samples, so about a third of
the trees never saw it. Predict each row with only those trees: a validation score with no data set aside. Notebook 1: OOB {k1("rf_oob")} % vs test
{k1("rf_test")} % for the random forest. Notebook 1 also measured the share of grains left out per bootstrap sample: {k1("oob_pct")} %.</div>
<div class="box try"><div class="box-title">Try it</div>The <a href="#c-variance">C2 explorer</a> plots ρσ² + (1 − ρ)σ²/B for any ρ and B, next to the real
accuracy of the forest as trees are added (from {k1("rf_1")} % with one tree to {k1("rf_200")} % with 200).</div>
</div>
{F("bagging", "Bagging: bootstrap samples, deep trees, one vote")}
</section>

<section id="t-rf">
<h2>A4 · Random forest and Extra-Trees</h2>
{method_box("A random forest (Breiman 2001) is bagging plus one more source of diversity: at every split a tree may consider only a random subset of mtry predictors. A dominant predictor can no longer appear at the top of every tree, so the trees are less correlated (smaller ρ) and the average has lower variance. Extra-Trees (Geurts et al. 2006) also draw the split thresholds at random.",
            "at each split: choose among mtry of the p predictors<br>defaults: mtry = √p (classification), p/3 (regression)"
            "<small>Breiman's and R randomForest's defaults; scikit-learn's RandomForestRegressor uses all p by default (max_features=1.0).</small>",
            "<b>n_estimators</b> (200-500; more never overfits), <b>max_features</b> (mtry), <b>min_samples_leaf</b> (1-5 classification, 5+ regression), class_weight for unbalanced classes.",
            "A strong, low-tuning default for tabular data: crop-type maps, yield and soil-property models, disease risk. Gives OOB error and importances for free.",
            "Asking a forest to extrapolate: a tree can only predict values seen in training, so a forest trained on 1990-2020 weather cannot predict yields under hotter conditions than it has seen. And trusting its impurity importances (A9).")}
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>Bagging {k1("bag_test")} %, random forest {k1("rf_test")} %, Extra-Trees {k1("et_test")} %:
here the forest {k1("rf_vs_bag")} plain bagging, because the 16 shape features are strongly correlated (the four size features at r ≥ {k1("size_r")}).
Exercise 1 varies mtry.</div>
{F("random_forest", "Random forest (and Extra-Trees): extra randomness at every split")}
</section>

<section id="t-ada">
<h2>A5 · Boosting I: AdaBoost</h2>
{method_box("Boosting builds models in sequence, each one correcting its predecessors. AdaBoost (Freund &amp; Schapire 1997) keeps a weight on every training row. After each weak learner (a stump or small tree) the rows it got wrong become heavier, so the next learner concentrates on them; each learner's vote counts according to its accuracy.",
            "ε<sub>m</sub> = Σ w<sub>i</sub>·[y<sub>i</sub> ≠ h<sub>m</sub>(x<sub>i</sub>)] &nbsp;·&nbsp; α<sub>m</sub> = ½ ln((1 − ε<sub>m</sub>)/ε<sub>m</sub>)<br>"
            "w<sub>i</sub> ← w<sub>i</sub> e<sup>−α<sub>m</sub> y<sub>i</sub> h<sub>m</sub>(x<sub>i</sub>)</sup>, renormalise &nbsp;·&nbsp; H(x) = sign Σ<sub>m</sub> α<sub>m</sub> h<sub>m</sub>(x)"
            "<small>Binary labels ±1. Multi-class SAMME (scikit-learn): α = ln((1 − ε)/ε) + ln(K − 1), times the learning rate (Zhu et al. 2009).</small>",
            "<b>n_estimators</b>, <b>learning_rate</b> (shrinks α), the weak learner's <b>max_depth</b> (1-3).",
            "Clean labels and a need for a strong model from very simple learners. Historically the first practical boosting method; today gradient boosting is usually preferred.",
            "Noisy or mislabelled data: AdaBoost minimises exponential loss, so a mislabelled row keeps gaining weight and distorts the model.")}
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>The first tree has weighted error ε = {k1("ada_eps1")} and gets
α = 0.5 × [ln((1 − ε)/ε) + ln 6] = {k1("ada_alpha1")} (learning rate 0.5, K = 7 varieties); the notebook checks this against scikit-learn.
AdaBoost reaches {k1("ada_test")} % on the test grains.</div>
{F("adaboost", "AdaBoost: re-weight the hard cases, weight the learners")}
</section>

<section id="t-gbm">
<h2>A6 · Boosting II: gradient boosting, XGBoost, LightGBM, CatBoost</h2>
{method_box("Gradient boosting (Friedman 2001) starts from a constant and adds small trees one at a time, each fitted to what the current model still gets wrong: the residuals, or more generally the negative gradient of the loss. Each tree is shrunk by a learning rate before it is added, so the model approaches the data in many small, cautious steps.",
            "F<sub>0</sub> = ȳ &nbsp;·&nbsp; r<sub>im</sub> = −∂L(y<sub>i</sub>, F)/∂F |<sub>F = F<sub>m−1</sub>(x<sub>i</sub>)</sub><br>"
            "h<sub>m</sub> = small tree fitted to r<sub>m</sub> &nbsp;·&nbsp; F<sub>m</sub> = F<sub>m−1</sub> + η h<sub>m</sub>"
            "<small>Squared error: r = y − F (the residual). Log-loss: r = observed class (0/1) − predicted probability.</small>",
            "<b>learning_rate</b> η (0.01-0.3), <b>n_estimators</b> with <b>early stopping</b>, <b>max_depth</b> (2-6) or num_leaves, min_samples_leaf, <b>subsample</b> &lt; 1 (stochastic boosting), feature subsampling, L2 penalty.",
            "Tabular data with non-linear effects and interactions, when you can tune with cross-validation: often the most accurate model family for such data.",
            "Running too many rounds or too large a learning rate: unlike a forest, boosting can overfit. Use early stopping or CV for the number of rounds; tune η and the number of rounds together.")}
<div class="grid2">
<div>
<table class="plain"><thead><tr><th>Library</th><th>What it adds</th></tr></thead><tbody>
<tr><td><b>XGBoost</b> (Chen &amp; Guestrin 2016)</td><td>second-order (gradient g and Hessian h) objective with penalties: obj = Σ l(y<sub>i</sub>, ŷ<sub>i</sub>) + Σ<sub>k</sub> [γT<sub>k</sub> + ½λ‖w<sub>k</sub>‖²];
leaf weight w* = −G/(H + λ); sparse-aware splits.</td></tr>
<tr><td><b>LightGBM</b> (Ke et al. 2017)</td><td>histogram binning, <b>leaf-wise</b> growth (split the leaf with the largest gain first), gradient-based row sampling (GOSS),
exclusive feature bundling: very fast on large data.</td></tr>
<tr><td><b>CatBoost</b> (Prokhorenkova et al. 2018)</td><td><b>ordered boosting</b> and ordered target statistics for categorical features (variety, district,
soil series) without target leakage; symmetric trees. Not available in the browser; install it in Colab.</td></tr>
<tr><td>scikit-learn HistGradientBoosting</td><td>the histogram idea inside scikit-learn; built-in early stopping, missing values and categorical support.</td></tr>
</tbody></table>
</div>
<div>
<div class="formula">XGBoost split gain = ½ [G<sub>L</sub>²/(H<sub>L</sub> + λ) + G<sub>R</sub>²/(H<sub>R</sub> + λ) − (G<sub>L</sub> + G<sub>R</sub>)²/(H<sub>L</sub> + H<sub>R</sub> + λ)] − γ</div>
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>HistGB {k1("hgb_test")} %, XGBoost {k1("xgb_test")} %, LightGBM {k1("lgbm_test")} %.
With early stopping HistGB stopped itself after {k1("es_iter")} rounds ({k1("es_test")} %). Run for 200 rounds, its test accuracy peaked at
{k1("hgb_peak")} % after {k1("hgb_peak_round")} rounds and slipped to {k1("hgb_200")} %: boosting can overfit.</div>
<div class="box try"><div class="box-title">Try it</div>The <a href="#c-boost">C3 boosting builder</a> fits stumps one at a time to real yield
data from the Las Rosas trial: watch the residuals shrink.</div>
</div></div>
{F("gradient_boosting", "Gradient boosting: small trees fitted to what is still wrong")}
{F("gbm_family", "XGBoost, LightGBM and CatBoost: what each adds to gradient boosting")}
</section>

<section id="t-stack">
<h2>A7 · Voting, stacking and blending: combining different models</h2>
{method_box("Combine models of <b>different kinds</b> (a forest, a boosted model, a linear model): they tend to make different mistakes. Voting combines them with fixed rules; stacking (Wolpert 1992; Breiman 1996b) learns the combination with a small meta-model.",
            "hard vote: ŷ = mode{{h<sub>1</sub>(x), …, h<sub>M</sub>(x)}} &nbsp;·&nbsp; soft vote: p̂<sub>k</sub>(x) = (1/M) Σ<sub>m</sub> p̂<sub>mk</sub>(x)<br>"
            "stacking: ŷ = g(ĥ<sub>1</sub><sup>(−fold)</sup>(x), …, ĥ<sub>M</sub><sup>(−fold)</sup>(x)), g fitted on out-of-fold predictions",
            "the member list, voting=&ldquo;soft&rdquo; or &ldquo;hard&rdquo;, weights; for stacking the meta-learner (a regularised logistic or ridge regression) and <b>cv</b> (5).",
            "Several good models of similar accuracy that disagree on different cases; competitions and operational systems where a small gain matters.",
            "Training the meta-learner on in-sample predictions (it learns to trust the most over-fitted member); or stacking models that all agree, which only adds cost.")}
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>Members alone: random forest {k1("m_forest")} %, boosting {k1("m_boost")} %,
logistic regression {k1("m_logit")} %. Hard voting {k1("hard_acc")} %, soft voting {k1("soft_acc")} %, stacking {k1("stack_acc")} %
({k1("stack_fit")} s to fit vs {k1("soft_fit")} s for soft voting). <b>Blending</b> is stacking with a single hold-out set instead of K folds: simpler, but it wastes data.</div>
{F("voting", "Voting: combine different models")}
{F("stacking", "Stacking: a meta-learner trained on out-of-fold predictions")}
</section>

<section id="t-eval">
<h2>A8 · Evaluating ensembles properly</h2>
<div class="grid2">
<div>
<table class="plain"><thead><tr><th>Metric</th><th>Formula</th><th>Use</th></tr></thead><tbody>
<tr><td>Accuracy</td><td>correct / all</td><td>balanced classes only</td></tr>
<tr><td>Balanced accuracy</td><td>mean of per-class recall</td><td>unbalanced classes</td></tr>
<tr><td>Macro-F1</td><td>mean over classes of 2·precision·recall/(precision + recall)</td><td>every class counts equally</td></tr>
<tr><td>Cohen's κ</td><td>(p<sub>o</sub> − p<sub>e</sub>)/(1 − p<sub>e</sub>)</td><td>agreement beyond chance (maps, grading)</td></tr>
<tr><td>RMSE</td><td>√mean(ŷ − y)²</td><td>regression error in the unit of y</td></tr>
<tr><td>R²</td><td>1 − Σ(y − ŷ)²/Σ(y − ȳ)²</td><td>share of variance explained</td></tr>
</tbody></table>
<div class="box stat"><div class="box-title">Validation options</div><b>Hold-out test set</b>, scored once. <b>K-fold CV</b> (stratified for classes).
<b>OOB</b> for bagging and forests. <b>Grouped / spatial / temporal CV</b> when rows come in groups. Tune inside the training folds only (nested CV).</div>
</div>
<div>
<div class="box warn"><div class="box-title">Leakage and grouped data</div>Yield-monitor points, plots of one field, repeated measurements of a plant,
pixels of one parcel and days of one season are <b>not</b> independent. Random K-fold puts near-copies in training and test. Notebook 2 (Las Rosas):
blocked CV gives larger errors than random CV for every model; with GPS coordinates as inputs a random forest reaches R² {k2("geo_rand_r2")}
under random CV but {k2("geo_block_r2")} under blocked CV (Roberts et al. 2017). Other leakage: duplicates (Dry Bean has 68 exact duplicate rows),
scaling or feature selection on all data before splitting, future information in time series.</div>
<div class="box key"><div class="box-title">How sure is a difference?</div>With {k1("n_test")} test grains the standard error of an accuracy near
92 % is about {k1("acc_se")} points. Differences of a few tenths between ensembles are within the noise; report CV spread or bootstrap intervals.</div>
</div></div>
{F("evaluation", "Evaluating ensembles honestly")}
<p>The blocked cross-validation of Notebook 2 has its own flowchart: <a href="#flow-blocked_cv">random versus blocked CV for field data</a>.</p>
</section>

<section id="t-interp">
<h2>A9 · Interpreting ensembles</h2>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">Importance: what does the model use?</div><b>Impurity importance</b> (MDI) adds up each feature's purity
gains in the training splits: free, but biased towards features with many distinct values and unreliable with correlated features (Strobl et al.
2007). <b>Permutation importance</b> shuffles one feature in validation data and measures the loss of accuracy: model-agnostic, but correlated
features hide each other.</div>
<div class="formula">permutation importance of x<sub>j</sub> = score(data) − score(data with x<sub>j</sub> shuffled)<br>
partial dependence PD<sub>j</sub>(z) = (1/n) Σ<sub>i</sub> f̂(z, x<sub>i,−j</sub>)</div>
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>Impurity importance ranks <b>{k1("imp_top")}</b> first, permutation
importance <b>{k1("perm_top")}</b>; the two rankings hardly agree (Spearman {k1("imp_rank_r")}), because size and shape features are strongly
correlated.</div>
</div>
<div>
<div class="box key"><div class="box-title">Effects: how does the prediction change?</div><b>Partial dependence</b> (Friedman 2001) averages the
prediction while one feature is set to each value of a grid: Notebook 2 uses it to draw N-response curves per landscape position. <b>ICE</b>
curves show the same for single cases. <b>SHAP</b> values (Lundberg &amp; Lee 2017; fast TreeSHAP for tree ensembles, Lundberg et al. 2020)
split one prediction into additive contributions of the features.</div>
<div class="box warn"><div class="box-title">Common mistakes</div>Reading importance as causation; interpreting a feature alone when it is
correlated with others; partial dependence over impossible combinations (e.g. high N on a plot that never received N). Check every pattern against
agronomy: a surprising top feature is often leakage.</div>
</div></div>
{F("interpretation", "Interpreting an ensemble")}
</section>

<section id="t-decide">
<h2>A10 · Ensembles for decision support</h2>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">Confidence from the crowd</div>An ensemble gives more than a prediction: the <b>vote share</b> (classification)
or the <b>spread</b> of the members (regression) tells how much they agree. Use it for a <b>reject option</b> (Chow 1970): act automatically only when
agreement is high, and refer the rest to an expert.</div>
<div class="box stat"><div class="box-title">Real numbers, Notebook 1</div>Grading every grain: {k1("rf_vote_acc")} % correct. With the rule
&ldquo;grade automatically only if at least {k1("chosen_tau")} of the 200 trees agree&rdquo;, {k1("auto_pct")} % of grains are graded automatically with
{k1("auto_acc")} % accuracy and {k1("manual_pct")} % go to a seed analyst (target {k1("target_acc")} %, an assumption the lab must set).</div>
<div class="box try"><div class="box-title">Costs decide, not the model</div>The threshold depends on what a manual check costs and what an error
costs (Exercise 3 of Notebook 1). In Notebook 2 the price ratio of N to grain turns a response curve into an economic N rate; the
<a href="#c-eonr">C4 explorer</a> lets you change it.</div>
</div>
<div>
<div class="box warn"><div class="box-title">Pitfalls</div><ul>
<li><b>Vote share is not a calibrated probability.</b> Check it with a reliability plot; calibrate if needed (CalibratedClassifierCV).</li>
<li><b>Unknown classes:</b> a classifier trained on 7 varieties names every grain as one of the 7. Off-types need anomaly detection (Session 2).</li>
<li><b>Extrapolation and drift:</b> new seasons, sensors, varieties or regions; tree ensembles cannot extrapolate.</li>
<li><b>Unbalanced classes:</b> high accuracy can hide a failing minority class; look at per-class recall.</li>
<li><b>Leakage</b> (A8) and <b>over-reading small differences</b> between models.</li></ul></div>
<div class="box stat"><div class="box-title">Model card</div>A one-page record that travels with the model (Mitchell et al. 2019): intended use,
data and period, validation design, metrics overall and per class or region, the decision rule (τ, prices), limitations, owner and date.</div>
</div></div>
{F("decision_support", "From an ensemble to a decision")}
<p>The reject option of Notebook 1 has its own flowchart: <a href="#flow-reject_option">vote share and the reject option</a>; the N recommendation
of Notebook 2: <a href="#flow-eonr">from response curve to EONR</a>.</p>
</section>

<section id="t-summary">
<h2>A11 · Bagging, boosting and stacking at a glance, and the whole workflow</h2>
<table class="plain wide cmp"><thead><tr><th>Method</th><th>Combines</th><th>Mainly reduces</th><th>Built</th><th>Overfitting risk</th><th>Key settings</th><th>Good first choice when</th></tr></thead><tbody>
<tr><td>Bagging</td><td>deep trees on bootstrap samples</td><td>variance</td><td>parallel</td><td>low (more trees never hurt)</td><td>n_estimators, max_samples</td><td>one unstable model is good but noisy</td></tr>
<tr><td>Random forest</td><td>bagging + random feature subsets</td><td>variance (lower ρ)</td><td>parallel</td><td>low</td><td>n_estimators, max_features (mtry), min_samples_leaf</td><td>a robust default with little tuning; OOB error for free</td></tr>
<tr><td>Extra-Trees</td><td>random thresholds, all rows</td><td>variance</td><td>parallel</td><td>low</td><td>as random forest</td><td>speed, very noisy data</td></tr>
<tr><td>AdaBoost</td><td>weak learners on re-weighted rows</td><td>bias</td><td>sequential</td><td>medium; high with label noise</td><td>n_estimators, learning_rate, depth</td><td>clean labels, simple learners</td></tr>
<tr><td>Gradient boosting (XGBoost, LightGBM, CatBoost)</td><td>small trees on residuals / gradients</td><td>bias (and variance with shrinkage, subsampling)</td><td>sequential</td><td>medium to high without early stopping</td><td>learning_rate, rounds + early stopping, depth / leaves, subsample</td><td>maximum accuracy on tabular data, with CV tuning</td></tr>
<tr><td>Voting</td><td>different models, fixed rule</td><td>variance; errors of single models</td><td>parallel</td><td>low</td><td>members, soft/hard, weights</td><td>several good, different models</td></tr>
<tr><td>Stacking / blending</td><td>different models, learned meta-model</td><td>bias and variance</td><td>two levels</td><td>medium (needs out-of-fold predictions)</td><td>members, meta-learner, cv</td><td>a last few tenths of accuracy matter</td></tr>
</tbody></table>
<div class="grid2">
<div class="box key"><div class="box-title">Rule of thumb</div>Start with a single tree and a linear model as baselines, then a random forest. Try gradient boosting with
early stopping. If they are within the validation noise of each other, deploy the <b>simpler</b> one. Notebook 1: every ensemble beat one deep tree by
{k1("gain_min")}-{k1("gain_max")} points, but a well-specified logistic regression ({k1("logit_acc")} %) was as good as the best: always keep a simple benchmark.</div>
<div class="box teach"><div class="box-title">🎓 For the trainer</div>Ask the room which method they would choose for (1) a crop-type map from Sentinel-2,
(2) a yield model from 300 farms over 5 years, (3) disease forewarning from 20 years of daily weather. Make them name the <b>validation design</b> first
(spatial blocks; leave-farm-out or leave-year-out; leave-year-out).</div>
</div>
{F("workflow", "The ensemble-learning workflow for an agricultural decision: click a box or press Play")}
</section>
</div>
'''

PLAN = '''
<div class="grid2">
<table class="plain plan"><thead><tr><th>Minutes</th><th>Activity</th></tr></thead><tbody>
<tr><td colspan="2"><b>Hour 1 · Theory (Part A)</b></td></tr>
<tr><td>8</td><td>A1 why ensembles: Galton, Condorcet, bias-variance, diversity; Part C · C1 crowd explorer</td></tr>
<tr><td>5</td><td>A2 the base learner: one tree, and why a deep tree is unstable</td></tr>
<tr><td>9</td><td>A3 bagging, bootstrap, OOB, ρσ² + (1 − ρ)σ²/B; C2 variance explorer</td></tr>
<tr><td>6</td><td>A4 random forest and Extra-Trees</td></tr>
<tr><td>6</td><td>A5 AdaBoost</td></tr>
<tr><td>10</td><td>A6 gradient boosting, XGBoost, LightGBM, CatBoost; C3 boosting builder</td></tr>
<tr><td>5</td><td>A7 voting and stacking</td></tr>
<tr><td>7</td><td>A8 evaluation (metrics, grouped CV, leakage) and A9 interpretation</td></tr>
<tr><td>4</td><td>A10 decision support and A11 comparison table + workflow (Play)</td></tr>
<tr><td colspan="2"><b>Hour 2 · Practical (Part B)</b></td></tr>
<tr><td>40</td><td><b>Notebook 1</b> Dry Bean seed grading: one tree vs bagging, forest, Extra-Trees, AdaBoost, gradient boosting, XGBoost, LightGBM;
scoreboard; number of trees; voting and stacking; confusion matrix; importance; reject option and recommendation (Exercises 1-3)</td></tr>
<tr><td>17</td><td><b>Notebook 2</b> Las Rosas maize: blocked vs random CV, partial-dependence N response, EONR for a stated price ratio; C4 EONR explorer (Exercises 4-5)</td></tr>
<tr><td>3</td><td>Take-home messages; quiz</td></tr>
</tbody></table>
<div>
<div class="box key"><div class="box-title">Learning outcomes</div><ol class="outcomes">
<li>Explain why combining models works (Condorcet, bias-variance-noise, diversity) and when it does not.</li>
<li>Describe bagging, random forests, Extra-Trees, AdaBoost, gradient boosting (XGBoost, LightGBM, CatBoost), voting and stacking: what each does, its key formula and settings.</li>
<li>Fit and compare these ensembles in Python with accuracy, balanced accuracy, macro-F1, Cohen's κ, RMSE and R².</li>
<li>Validate honestly: OOB, stratified and grouped/spatial cross-validation; recognise leakage.</li>
<li>Interpret ensembles with permutation importance and partial dependence, knowing their limits.</li>
<li>Turn an ensemble into a decision: vote share and a reject option; an economically optimal N rate from response curves and a stated price ratio.</li></ol></div>
<div class="box teach"><div class="box-title">🎓 How to run this session</div>
Project the page. In the theory hour, press <b>Play</b> on each method's flowchart while you explain it, and use the three Part C explorers at the
points marked in the plan (they need no Python). Before the practical, ask participants to press <b>Start Python now</b> (the first start takes up
to a minute), or to open the notebook in Colab. Run Notebook 1 together, cell by cell; pause at the scoreboard and ask the room to guess the winner.
If time is short, skip sections 10-11 of Notebook 1 and the variable-rate cell of Notebook 2. End with the C4 EONR explorer and the quiz.</div>
</div></div>
'''


# ------------------------------------------------------------------------------------------- Part C
def _stump_reference(points, eta=0.3):
    """Training RMSE of scikit-learn's stump boosting on the exported slice: the C3 explorer must reproduce it."""
    import numpy as np
    from sklearn.ensemble import GradientBoostingRegressor
    xy = np.array(points, dtype=float)
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=1, learning_rate=eta, subsample=1.0, random_state=0)
    gb.fit(xy[:, :1], xy[:, 1])
    rmse = {m + 1: float(np.sqrt(np.mean((xy[:, 1] - p) ** 2))) for m, p in enumerate(gb.staged_predict(xy[:, :1]))}
    return {"eta": eta, "rmse": {m: round(rmse[m], 4) for m in (1, 5, 10, 50, 100)}}


def _results():
    if not K1 or not K2:
        return "{}"
    scalars = lambda k: {a: b for a, b in k.items() if not a.endswith("_json")}   # noqa: E731
    out = {"k1": scalars(K1), "k2": scalars(K2), "trees": json.loads(K1["trees_json"]), "boot": json.loads(K1["boot_json"]),
           "reject": json.loads(K1["reject_json"]), "board": json.loads(K1["board_json"]), "eonr": json.loads(K2["eonr_json"]),
           "cv": json.loads(K2["cv_json"]), "slice": K2["slice_json"], "stump_ref": _stump_reference(K2["slice_json"])}
    return json.dumps(out, ensure_ascii=False).replace("</", "<\\/")


EXTRA_TITLE = "Interactive explorers"
EXTRA_TOC = [("c-crowd", "C1 · Wisdom of crowds"), ("c-variance", "C2 · Bagging variance"), ("c-boost", "C3 · Boosting builder"),
             ("c-eonr", "C4 · EONR explorer")]
EXTRA = f'''
<section class="part s1" id="explorer"><div class="part-head"><span class="tag">Part C</span><h1>Interactive explorers</h1></div>
<p class="part-sub">These run in your browser without Python. The real-data panels use numbers exported from the executed notebooks.</p>
<script>window.S1_RESULTS = {_results()};</script>

<h2 id="c-crowd">C1 · Wisdom of crowds: when does a majority vote help?</h2>
<p>Each model is right with probability p on a case. Models that are alike (similarity ρ) tend to be wrong on the same cases. The orange curve is
simulated (4,000 random cases, a shared-plus-individual error model); the dotted curve is the exact Condorcet result for independent models.</p>
<div class="controls"><label class="grow">models n <input id="c1-n" type="range" min="1" max="51" step="2" value="15"> <span id="c1-n-val">15</span></label>
<label class="grow">accuracy of each p <input id="c1-p" type="range" min="0.40" max="0.95" step="0.01" value="0.70"> <span id="c1-p-val">70 %</span></label>
<label class="grow">similarity ρ <input id="c1-rho" type="range" min="0" max="0.95" step="0.05" value="0.30"> <span id="c1-rho-val">0.30</span></label></div>
<div class="grid2"><div id="c1" class="plot"></div><div id="c1b" class="plot"></div></div><p class="stats" id="c1-stats"></p>

<h2 id="c-variance">C2 · Bagging: the variance of an average of correlated models</h2>
<p>Left: Var(average of B models) = ρσ² + (1 − ρ)σ²/B, as a share of one model's variance σ². Right: what actually happened on the Dry Bean
test grains as trees were added (Notebook 1).</p>
<div class="controls"><label class="grow">correlation between trees ρ <input id="c2-rho" type="range" min="0" max="1" step="0.05" value="0.30"> <span id="c2-rho-val">0.30</span></label>
<label class="grow">number of trees B <input id="c2-b" type="range" min="1" max="200" step="1" value="50"> <span id="c2-b-val">50</span></label></div>
<div class="grid2"><div id="c2" class="plot"></div><div id="c2b" class="plot"></div></div><p class="stats" id="c2-stats"></p>

<h2 id="c-boost">C3 · Gradient-boosting builder: one stump at a time, on real yield data</h2>
<p>500 yield-monitor points of the 2001 Las Rosas season (Notebook 2): yield against soil brightness, a soil-organic-matter proxy. Each step fits a
<b>stump</b> (a one-split tree) to the current residuals and adds η times it to the model. The explorer's result is checked against scikit-learn's
GradientBoostingRegressor on the same points.</p>
<div class="controls"><label>learning rate η <select id="c3-eta"><option>0.1</option><option selected>0.3</option><option>1</option></select></label>
<label class="grow">stumps <input id="c3-m" type="range" min="0" max="100" value="0"> <span id="c3-m-val">0</span></label>
<button class="btn ghost" id="c3-next" type="button">Add one stump ▶</button><button class="btn" id="c3-play" type="button">⏵ Play</button></div>
<div class="grid2"><div id="c3" class="plot"></div><div id="c3b" class="plot"></div></div>
<div id="c3c" class="plot short" style="height:260px"></div><p class="stats" id="c3-stats"></p>

<h2 id="c-eonr">C4 · Economically optimal N rate: move the price ratio</h2>
<p>The N-response curves of each landscape position from Notebook 2 (partial dependence of the fitted models), smoothed by a quadratic. The
<b>price ratio</b> r = price of 1 kg N ÷ price of 1 kg grain is an <b>assumption</b>: the notebook used r = {k2("ratio")}. Type your own prices or move
the slider.</p>
<div class="controls"><label>model <select id="c4-model"><option>Average of 3 models</option><option>Gradient boosting</option><option>Random forest</option><option>Linear model</option></select></label>
<label class="grow">price ratio r (kg grain per kg N) <input id="c4-r" type="range" min="0" max="20" step="0.5" value="6"> <span id="c4-r-val">6.0</span></label></div>
<div class="price-in">or from prices: N costs <input id="c4-pn" type="number" min="0" step="0.1" placeholder="per kg N"> and grain sells at
<input id="c4-pg" type="number" min="0" step="0.1" placeholder="per kg grain"> (same currency) <span id="c4-calc"></span></div>
<div class="grid2"><div id="c4" class="plot"></div><div id="c4b" class="plot"></div></div>
<div id="c4-table"></div><p class="stats" id="c4-stats"></p>
<div class="box warn"><div class="box-title">Read with care</div>Two seasons on one farm in Argentina; model-based curves; no confidence interval.
Use the explorer to understand how prices move the optimum, not as a fertiliser prescription for your fields.</div>
</section>
'''

DATA_FILES = ["dry_bean.csv", "lasrosas_corn.csv"]
PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "xgboost", "lightgbm"]
MICROPIP = []
SCRIPTS = ["s1_flows.js", "s1_explorer.js"]
GA = ("GA_Session1_Ensemble_Learning.png", "Graphical abstract of Session 1: why ensembles work, the dry-bean grading leaderboard and reject option, and the Las Rosas N recommendation. Click to open the full-size PNG (4800 × 2700).")   # graphical abstract (scripts/graphics/), shown near the top of the page
FILES_TABLE = [
    ("dry_bean.csv", "Dry Bean dataset (Koklu &amp; Ozkan 2020; UCI, CC BY 4.0): 13,611 grains × 16 shape features (Area, Perimeter, "
                     "MajorAxisLength, MinorAxisLength, AspectRation, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, roundness, "
                     "Compactness, ShapeFactor1-4) + Class (7 varieties). 68 exact duplicate rows."),
    ("lasrosas_corn.csv", "Las Rosas maize N trial, Córdoba, Argentina, 1999 and 2001 (Anselin et al. 2004; R package agridat): 3,443 "
                          "yield-monitor points: year, lat, long, yield_q_ha, n_kg_ha, topo (W, HT, E, LO), bv, rep, n_level."),
]
REFERENCES = '''
<li>Galton F. (1907) Vox populi. <em>Nature</em> 75: 450-451. Condorcet, Marquis de (1785) <em>Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix</em>. Paris.</li>
<li>Hastie T., Tibshirani R., Friedman J. (2009) <em>The Elements of Statistical Learning</em>, 2nd ed. Springer (bias-variance, bagging, random forests, boosting).</li>
<li>Krogh A., Vedelsby J. (1995) Neural network ensembles, cross validation, and active learning. <em>Advances in Neural Information Processing Systems</em> 7: 231-238.</li>
<li>Dietterich T.G. (2000) Ensemble methods in machine learning. In: <em>Multiple Classifier Systems</em>, LNCS 1857: 1-15. Springer.</li>
<li>Efron B. (1979) Bootstrap methods: another look at the jackknife. <em>Ann Stat</em> 7: 1-26.</li>
<li>Breiman L. (1996) Bagging predictors. <em>Machine Learning</em> 24: 123-140. Breiman L. (1996b) Stacked regressions. <em>Machine Learning</em> 24: 49-64.</li>
<li>Breiman L. (2001) Random forests. <em>Machine Learning</em> 45: 5-32.</li>
<li>Geurts P., Ernst D., Wehenkel L. (2006) Extremely randomized trees. <em>Machine Learning</em> 63: 3-42.</li>
<li>Freund Y., Schapire R.E. (1997) A decision-theoretic generalization of on-line learning and an application to boosting. <em>J Comput Syst Sci</em> 55: 119-139.</li>
<li>Zhu J., Zou H., Rosset S., Hastie T. (2009) Multi-class AdaBoost. <em>Statistics and Its Interface</em> 2: 349-360.</li>
<li>Friedman J.H. (2001) Greedy function approximation: a gradient boosting machine. <em>Ann Stat</em> 29: 1189-1232.</li>
<li>Chen T., Guestrin C. (2016) XGBoost: a scalable tree boosting system. <em>Proc. KDD 2016</em>, 785-794. Ke G. et al. (2017) LightGBM: a highly efficient gradient boosting decision tree. <em>NeurIPS</em> 30.
Prokhorenkova L. et al. (2018) CatBoost: unbiased boosting with categorical features. <em>NeurIPS</em> 31.</li>
<li>Wolpert D.H. (1992) Stacked generalization. <em>Neural Networks</em> 5: 241-259.</li>
<li>Cohen J. (1960) A coefficient of agreement for nominal scales. <em>Educ Psychol Meas</em> 20: 37-46.</li>
<li>Roberts D.R. et al. (2017) Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. <em>Ecography</em> 40: 913-929.</li>
<li>Strobl C., Boulesteix A.-L., Zeileis A., Hothorn T. (2007) Bias in random forest variable importance measures. <em>BMC Bioinformatics</em> 8: 25.</li>
<li>Lundberg S.M., Lee S.-I. (2017) A unified approach to interpreting model predictions. <em>NeurIPS</em> 30. Lundberg S.M. et al. (2020) From local explanations to global understanding with explainable AI for trees. <em>Nat Mach Intell</em> 2: 56-67.</li>
<li>Chow C.K. (1970) On optimum recognition error and reject tradeoff. <em>IEEE Trans Inf Theory</em> 16: 41-46.</li>
<li>Mitchell M. et al. (2019) Model cards for model reporting. <em>Proc. FAT* 2019</em>, 220-229.</li>
<li>Belgiu M., Drăguţ L. (2016) Random forest in remote sensing: a review of applications and future directions. <em>ISPRS J Photogramm Remote Sens</em> 114: 24-31.</li>
<li>Koklu M., Ozkan I.A. (2020) Multiclass classification of dry beans using computer vision and machine learning techniques. <em>Comput Electron Agric</em> 174: 105507. Data: UCI Machine Learning Repository, CC BY 4.0.</li>
<li>Anselin L., Bongiovanni R., Lowenberg-DeBoer J. (2004) A spatial econometric approach to the economics of site-specific nitrogen management in corn production. <em>Am J Agric Econ</em> 86: 675-687. Data: Wright K., R package <em>agridat</em> (lasrosas.corn).</li>
<li>Pedregosa F. et al. (2011) Scikit-learn: machine learning in Python. <em>J Mach Learn Res</em> 12: 2825-2830. Open-source tools: scikit-learn, XGBoost, LightGBM, pandas, matplotlib; Pyodide (in-browser Python); Plotly.js.</li>
'''


def glance(keys):
    a, b = keys.get("1", {}), keys.get("2", {})
    if not a:
        return ""
    return f'''<div class="glance">
 <div class="stat-tile"><div class="num">{a["deep_test_acc"]} → {a["best_acc"]} %</div><div class="lbl">Dry Bean test accuracy: one deep tree → best ensemble ({a["best_name"]})</div></div>
 <div class="stat-tile"><div class="num">{a["boot_mean"]} → {a["vote30_acc"]} %</div><div class="lbl">30 bootstrap trees: average single tree → their majority vote</div></div>
 <div class="stat-tile"><div class="num">{a["auto_pct"]} % at {a["auto_acc"]} %</div><div class="lbl">grains graded automatically, and their accuracy, when at least {round(100 * float(a['chosen_tau']))} % of the forest's trees agree; the rest go to an analyst</div></div>
 <div class="stat-tile"><div class="num">R² {b.get("geo_rand_r2", "")} vs {b.get("geo_block_r2", "")}</div><div class="lbl">maize yield model with coordinates: random vs blocked cross-validation (optimism)</div></div>
 <div class="stat-tile"><div class="num">{b.get("rec_HT", "")} kg N/ha</div><div class="lbl">EONR on the hilltop at an assumed price ratio of {b.get("ratio", "")} (other positions {min(b.get(k, 0) for k in ("rec_W", "rec_E", "rec_LO"))}-{max(b.get(k, 0) for k in ("rec_W", "rec_E", "rec_LO"))})</div></div>
 <div class="stat-tile"><div class="num">17 flowcharts</div><div class="lbl">one per method and workflow step: click a box, or press Play</div></div>
</div>'''
