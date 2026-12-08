/* Session 1 · Ensemble learning: interactive flowcharts (one per method, the workflow, and the notebook steps). */
(function () {
  const N = (id, x, y, label, kind, detail, sub, w, h) => ({ id, x, y, label, kind, detail, sub, w, h });
  const E = (from, to, label, extra) => Object.assign({ from, to, label }, extra || {});
  const S = (on, text) => ({ on, text });
  // numbers from the executed notebooks (written into the page by scripts/s1_page.py as window.S1_RESULTS)
  const K = (nb, name) => { const r = (window.S1_RESULTS || {})["k" + nb] || {}; return name in r ? r[name] : "…"; };
  const F = {};

  // ------------------------------------------------------------------ A1 why ensembles
  F.crowd = {
    title: "Why a crowd of models can beat its best member", w: 960, h: 330,
    nodes: [
      N("case", 90, 165, "A new case", "data", "One grain, one field or one pixel that needs a label (variety, disease yes/no, crop type).", "grain · field · pixel", 140),
      N("m1", 290, 65, "Model 1", "model", "An imperfect model: right, say, 70 % of the time.", "right 70 % of the time"),
      N("m2", 290, 165, "Model 2", "model", "Another imperfect model of similar quality, built differently (other data sample, other features, other algorithm).", "right 70 % of the time"),
      N("m3", 290, 265, "Model 3 … n", "model", "More members. Each must be better than guessing; otherwise adding it hurts.", "right 70 % of the time"),
      N("vote", 480, 165, "Majority vote", "process", "Each model votes; the label with most votes wins (or average the probabilities / predicted values).", "or average"),
      N("indep", 670, 165, "Errors independent?", "decision", "Do the models make their mistakes on <b>different</b> cases? This, not the number of models, decides how much the vote gains.", "", 170, 74),
      N("win", 870, 65, "Big gain", "output", "Condorcet (1785): with independent voters each right with probability p &gt; 0.5, the majority is right with a probability that rises towards 1 as n grows. 51 independent models at 70 % give a majority right about 99.8 % of the time.", "Condorcet: accuracy → 1", 140),
      N("lose", 870, 265, "Little gain", "warn", "If all models make the same mistakes (correlated errors), the vote repeats them: 51 identical models are no better than one.", "correlated errors", 140),
      N("div", 670, 295, "Create diversity", "process", "Ensemble methods are recipes for diversity: different bootstrap samples (bagging), random feature subsets (random forest), re-weighted data (boosting), different algorithms (voting, stacking).", "bootstrap · features · algorithms", 170),
    ],
    edges: [E("case", "m1"), E("case", "m2"), E("case", "m3"), E("m1", "vote"), E("m2", "vote"), E("m3", "vote"), E("vote", "indep"),
      E("indep", "win", "yes"), E("indep", "lose", "no"), E("lose", "div", "fix", { dashed: true })],
    steps: [S(["case"], "A new case arrives: a grain to grade, a field to forecast, a pixel to map."),
      S(["case", "m1", "m2", "m3"], "Several imperfect models each give an answer; each alone is right, say, 70 % of the time."),
      S(["m1", "m2", "m3", "vote"], "They <b>vote</b> (classification) or are <b>averaged</b> (regression, probabilities)."),
      S(["vote", "indep"], "How much the vote helps depends on one question: do the models make <b>different</b> mistakes?"),
      S(["indep", "win"], "If errors are independent, the majority is right far more often than any member (Condorcet jury theorem)."),
      S(["indep", "lose"], "If errors are correlated, the crowd repeats the same mistakes: little or no gain."),
      S(["lose", "div"], "So every ensemble method is a recipe for <b>diversity</b>: bootstrap samples, random features, re-weighting, different algorithms.")],
  };

  // ------------------------------------------------------------------ A2 decision tree
  F.tree = {
    title: "How a decision tree grades a grain", w: 960, h: 320,
    nodes: [
      N("root", 110, 160, "All training grains", "data", "The root node holds every training grain, all varieties mixed. Its impurity is high.", "7 varieties mixed", 150),
      N("q1", 320, 160, "Best yes/no question", "decision", "Try every feature and every threshold; keep the split that makes the two groups purest (largest drop in Gini impurity G = 1 − Σ p<sub>k</sub>², or in entropy). For regression: largest drop in squared error.", "", 170, 78),
      N("left", 530, 75, "Group 'yes'", "process", "Grains that answer yes, e.g. small area. Purer than the root.", "purer mix"),
      N("right", 530, 245, "Group 'no'", "process", "Grains that answer no. Also purer than the root.", "purer mix"),
      N("again", 720, 160, "Repeat in each group", "process", "The same search runs inside each group, again and again (recursive partitioning), until the leaves are pure or a limit stops it (max_depth, min_samples_leaf).", "until pure or a limit"),
      N("leaf", 880, 75, "Leaf = majority variety", "output", "Each final group (leaf) predicts its majority variety (or the mean, for regression). Its class shares are the tree's 'probabilities'.", "", 140),
      N("warn", 880, 245, "Deep tree: high variance", "warn", `A fully grown tree fits its training grains perfectly; a slightly different sample gives a different tree. Notebook 1: ${K(1, "deep_leaves")} leaves, ${K(1, "deep_train_acc")} % right in training, ${K(1, "deep_test_acc")} % on new grains.`, "", 140, 62),
    ],
    edges: [E("root", "q1"), E("q1", "left", "yes"), E("q1", "right", "no"), E("left", "again"), E("right", "again"), E("again", "leaf"), E("again", "warn", "", { dashed: true })],
    steps: [S(["root"], "Start with all training grains in one group (the root)."),
      S(["root", "q1"], "Search all features and thresholds for the yes/no question that best separates the varieties."),
      S(["q1", "left", "right"], "The question splits the grains into two purer groups."),
      S(["left", "right", "again"], "Repeat the search inside each group: the tree grows."),
      S(["again", "leaf"], "Stop when a group is pure or a limit is reached; the leaf predicts its majority variety."),
      S(["again", "warn"], "Grown to full depth, the tree memorises noise: <b>low bias, high variance</b>. Ensembles fix exactly this.")],
  };

  // ------------------------------------------------------------------ A3 bagging
  F.bagging = {
    title: "Bagging: bootstrap samples, deep trees, one vote", w: 960, h: 330,
    nodes: [
      N("data", 90, 165, "Training data", "data", "n rows (grains, fields, plots).", "n rows", 140),
      N("b1", 275, 65, "Bootstrap sample 1", "process", "Draw n rows <b>with replacement</b>: some rows appear twice or more, about 36.8 % not at all, because (1 − 1/n)<sup>n</sup> → e<sup>−1</sup>.", "n rows, with replacement", 160),
      N("b2", 275, 165, "Bootstrap sample 2", "process", "A second, different random sample of the same size.", "different random draw", 160),
      N("bB", 275, 265, "Bootstrap sample B", "process", "Typically B = 100 to 500 samples.", "B = 100-500", 160),
      N("t1", 470, 65, "Deep tree 1", "model", "A fully grown tree: low bias, high variance."),
      N("t2", 470, 165, "Deep tree 2", "model", "Different sample, so a somewhat different tree."),
      N("tB", 470, 265, "Deep tree B", "model", "Trees can be grown in parallel: they do not depend on each other."),
      N("agg", 665, 165, "Vote / average", "process", "Classification: majority vote (or average of class probabilities). Regression: mean of the predictions. Averaging B models with variance σ² and pairwise correlation ρ gives variance ρσ² + (1 − ρ)σ²/B.", "ρσ² + (1 − ρ)σ²/B"),
      N("pred", 865, 165, "Bagged prediction", "output", "More stable and usually more accurate than any single tree. Bias is about that of one deep tree; variance is much lower.", "", 140),
      N("oob", 665, 285, "Out-of-bag rows", "data", "For every row, about a third of the trees never saw it. Scoring each row with only those trees gives a free validation estimate.", "≈ 36.8 % per tree"),
      N("oobacc", 865, 285, "OOB estimate", "output", `OOB accuracy or error. Notebook 1: random forest OOB ${K(1, "rf_oob")} % vs test ${K(1, "rf_test")} %.`, "free validation", 140),
    ],
    edges: [E("data", "b1"), E("data", "b2"), E("data", "bB"), E("b1", "t1"), E("b2", "t2"), E("bB", "tB"), E("t1", "agg"), E("t2", "agg"), E("tB", "agg"),
      E("agg", "pred"), E("tB", "oob", "", { dashed: true }), E("oob", "oobacc")],
    steps: [S(["data"], "Start from the training data (n rows)."),
      S(["data", "b1", "b2", "bB"], "Draw B <b>bootstrap samples</b>: n rows each, drawn with replacement."),
      S(["b1", "b2", "bB", "t1", "t2", "tB"], "Grow one <b>deep</b> tree on each sample. Each tree alone is unstable."),
      S(["t1", "t2", "tB", "agg"], "Combine: majority vote or average. The variance falls towards ρσ² as B grows."),
      S(["agg", "pred"], "The bagged prediction is far more stable than one tree."),
      S(["tB", "oob", "oobacc"], "Bonus: each tree's left-out rows (≈ 36.8 %) give a free <b>out-of-bag</b> estimate of accuracy.")],
  };

  // ------------------------------------------------------------------ A4 random forest
  F.random_forest = {
    title: "Random forest (and Extra-Trees): extra randomness at every split", w: 960, h: 320,
    nodes: [
      N("boot", 90, 95, "Bootstrap sample", "data", "As in bagging: n rows drawn with replacement for each tree.", "one per tree", 140),
      N("node", 270, 95, "At each split", "process", "Every time the tree must choose a question…", "every node of every tree"),
      N("pick", 450, 95, "Pick mtry features at random", "process", "…it may look only at a random subset of mtry features (scikit-learn: max_features). Common defaults: √p for classification, p/3 for regression (Breiman; R randomForest). scikit-learn's regressor uses all features by default.", "√p class · p/3 regression", 165, 66),
      N("best", 640, 95, "Best split among them", "process", "The best threshold among the mtry candidate features. A dominant feature cannot be chosen at every split, so trees differ more (lower ρ).", "lower tree correlation"),
      N("grow", 830, 95, "Grow a deep tree", "model", "Usually to full depth (or min_samples_leaf of 1-5).", "", 140),
      N("more", 830, 245, "B trees grown?", "decision", "Repeat for B trees (n_estimators, often 200-500). More trees never cause overfitting; they only cost time.", "", 150, 70),
      N("vote", 640, 245, "Vote / average", "process", "Majority vote or average, exactly as in bagging. OOB estimate and importances come for free."),
      N("out", 450, 245, "Forest prediction", "output", "Robust default for tabular data: little tuning, handles mixed predictors, no scaling needed. Cannot extrapolate beyond the training range.", "+ OOB · importances"),
      N("et", 250, 245, "Extra-Trees variant", "ai", "Extremely randomised trees (Geurts et al. 2006): thresholds are also drawn at random, and by default no bootstrap. Faster, even more diverse trees.", "random thresholds too", 160),
    ],
    edges: [E("boot", "node"), E("node", "pick"), E("pick", "best"), E("best", "grow"), E("grow", "node", "next split", { dashed: true, via: [[830, 30], [270, 30]] }),
      E("grow", "more"), E("more", "vote", "yes"), E("vote", "out"), E("out", "et", "variant", { dashed: true })],
    steps: [S(["boot"], "Each tree gets its own bootstrap sample, as in bagging."),
      S(["boot", "node", "pick"], "At <b>every split</b>, only a random subset of mtry features may be considered."),
      S(["pick", "best"], "The tree takes the best split among those few features: strong predictors cannot dominate every tree."),
      S(["best", "grow", "node"], "Split after split, a deep tree grows; each split draws a new feature subset."),
      S(["grow", "more", "vote"], "Grow B such trees and combine them by vote or average."),
      S(["vote", "out"], "Result: lower correlation between trees, so lower variance than plain bagging; plus OOB error and importances."),
      S(["out", "et"], "<b>Extra-Trees</b> also randomise the thresholds: faster and even more diverse.")],
  };

  // ------------------------------------------------------------------ A5 AdaBoost
  F.adaboost = {
    title: "AdaBoost: re-weight the hard cases, weight the learners", w: 960, h: 320,
    nodes: [
      N("w0", 90, 95, "Equal weights", "data", "Every training row starts with weight w<sub>i</sub> = 1/n.", "w_i = 1/n", 140),
      N("fit", 270, 95, "Fit a weak learner", "model", "A stump (one split) or a small tree, fitted to the <b>weighted</b> data.", "stump or small tree"),
      N("err", 450, 95, "Weighted error ε", "process", "ε = sum of the weights of the rows it gets wrong (weights sum to 1).", "ε = Σ w_i · wrong_i"),
      N("alpha", 630, 95, "Learner's say α", "process", "Binary AdaBoost: α = ½ ln((1 − ε)/ε): large when ε is small, zero at ε = 0.5. Multi-class SAMME (scikit-learn): α = ln((1 − ε)/ε) + ln(K − 1), times the learning rate.", "α = ½ ln((1 − ε)/ε)"),
      N("rew", 810, 95, "Re-weight the rows", "process", "Misclassified rows: w<sub>i</sub> ← w<sub>i</sub>·e<sup>α</sup>; then renormalise. The next learner focuses on the hard cases.", "mistakes up, correct down"),
      N("more", 810, 245, "M learners yet?", "decision", "Repeat for M rounds (n_estimators) or stop when ε ≥ 0.5 (no better than chance).", "", 150, 70),
      N("final", 560, 245, "Weighted vote", "output", "H(x) = sign(Σ<sub>m</sub> α<sub>m</sub> h<sub>m</sub>(x)): good learners count more. Freund &amp; Schapire (1997).", "Σ α_m h_m(x)", 160),
      N("noise", 290, 245, "Watch out: noisy labels", "warn", "Mislabelled rows keep getting heavier and pull the model off course. AdaBoost minimises exponential loss, which punishes confident mistakes hard. Use a learning rate &lt; 1 and check the labels.", "", 160),
    ],
    edges: [E("w0", "fit"), E("fit", "err"), E("err", "alpha"), E("alpha", "rew"), E("rew", "more"),
      E("more", "fit", "next learner", { dashed: true, via: [[925, 245], [925, 30], [270, 30]] }), E("more", "final", "yes"), E("final", "noise", "", { dashed: true })],
    steps: [S(["w0"], "Start with equal weights on all training rows."),
      S(["w0", "fit"], "Fit a <b>weak learner</b> (a stump or small tree) to the weighted rows."),
      S(["fit", "err"], "Compute its <b>weighted error</b> ε."),
      S(["err", "alpha"], "Give it a say α = ½ ln((1 − ε)/ε): accurate learners get a big say."),
      S(["alpha", "rew"], "<b>Up-weight the mistakes</b>, down-weight the correct rows, renormalise."),
      S(["rew", "more", "fit"], "Fit the next learner on the new weights; repeat M times."),
      S(["more", "final"], "Predict with the α-weighted vote of all learners."),
      S(["final", "noise"], "Beware: mislabelled rows get ever larger weights. Clean labels and a learning rate &lt; 1 help.")],
  };

  // ------------------------------------------------------------------ A6 gradient boosting
  F.gradient_boosting = {
    title: "Gradient boosting: small trees fitted to what is still wrong", w: 960, h: 320,
    nodes: [
      N("f0", 90, 95, "Start: F₀ = mean", "data", "A constant first guess: the mean yield (regression) or the log-odds of each class (classification).", "or class log-odds", 140),
      N("res", 270, 95, "Residuals", "process", "Pseudo-residuals = the negative gradient of the loss at the current model. Squared error: r<sub>i</sub> = y<sub>i</sub> − F(x<sub>i</sub>). Log-loss: observed minus predicted probability.", "r = −∂L/∂F"),
      N("tree", 450, 95, "Fit a small tree to r", "model", "A shallow tree (depth 2-6, or a leaf limit) learns the pattern left in the residuals.", "depth 2-6"),
      N("add", 630, 95, "Add η × tree", "process", "F<sub>m</sub>(x) = F<sub>m−1</sub>(x) + η·h<sub>m</sub>(x). The learning rate η (0.01-0.3) shrinks each step: smaller η needs more trees but generalises better.", "F_m = F_m−1 + η h_m"),
      N("val", 825, 95, "Validation loss still falling?", "decision", "Track the loss on validation data (or CV) after each round.", "", 170, 78),
      N("stop", 825, 250, "Early stopping", "output", `Stop when the validation loss has not improved for k rounds (e.g. 10). Notebook 1: HistGB stopped itself after ${K(1, "es_iter")} rounds.`, "patience k rounds", 150),
      N("final", 600, 250, "Final model F_M", "output", "A sum of M small trees. Usually among the most accurate models for tabular data, once tuned.", "", 160),
      N("set", 370, 250, "Key settings", "ai", "n_estimators (with early stopping), learning_rate, max_depth or num_leaves, min_samples_leaf, subsample (stochastic boosting), feature subsampling, L2 penalty.", "η · depth · rounds · subsample", 170),
      N("over", 150, 250, "Can overfit", "warn", "Unlike a forest, boosting keeps reducing training error and eventually fits noise. Always validate the number of rounds.", "", 140),
    ],
    edges: [E("f0", "res"), E("res", "tree"), E("tree", "add"), E("add", "val"), E("val", "res", "yes: next round", { dashed: true, via: [[825, 25], [270, 25]] }),
      E("val", "stop", "no"), E("stop", "final"), E("final", "set", "", { dashed: true }), E("set", "over", "", { dashed: true })],
    steps: [S(["f0"], "Start from a constant: the mean (or class log-odds)."),
      S(["f0", "res"], "Compute the <b>residuals</b>: what the current model still gets wrong (the negative gradient of the loss)."),
      S(["res", "tree"], "Fit a <b>small tree</b> to the residuals."),
      S(["tree", "add"], "Add it with a small weight η (the <b>learning rate</b>): a cautious step."),
      S(["add", "val", "res"], "If the validation loss still falls, compute new residuals and repeat."),
      S(["val", "stop"], "When it stops falling for k rounds: <b>early stopping</b>."),
      S(["stop", "final", "set"], "The final model is a sum of small trees; tune η, depth and rounds together."),
      S(["set", "over"], "Boosting can overfit if it runs too long: validate the number of rounds.")],
  };

  F.gbm_family = {
    title: "XGBoost, LightGBM and CatBoost: what each adds to gradient boosting", w: 960, h: 340,
    nodes: [
      N("core", 105, 170, "Gradient boosting core", "model", "Friedman (2001): add small trees fitted to the negative gradient. The three libraries below keep this idea and make it faster and more regularised.", "Friedman 2001", 150),
      N("xgb", 355, 70, "XGBoost", "process", "Chen &amp; Guestrin (2016). Uses the gradient g and the second derivative h of the loss; leaf weight w* = −G/(H + λ); split gain = ½[G<sub>L</sub>²/(H<sub>L</sub>+λ) + G<sub>R</sub>²/(H<sub>R</sub>+λ) − G²/(H+λ)] − γ.", "2nd order · L1/L2 penalties", 170, 62),
      N("lgb", 355, 170, "LightGBM", "process", "Ke et al. (2017). Bins features into histograms, grows trees leaf-wise (the leaf with the largest gain first), samples rows by gradient size (GOSS) and bundles sparse features (EFB).", "histograms · leaf-wise growth", 170, 62),
      N("cat", 355, 270, "CatBoost", "process", "Prokhorenkova et al. (2018). Ordered boosting and ordered target statistics avoid target leakage when encoding categorical features; symmetric (oblivious) trees. Not available in the browser here: pip install catboost in Colab.", "ordered boosting · categories", 170, 62),
      N("gain", 615, 70, "Regularised splits", "output", "Penalties λ (L2), α (L1) and γ (minimum gain) on the leaves make XGBoost robust out of the box.", "λ · α · γ"),
      N("speed", 615, 170, "Speed on big data", "output", "Histogram splitting is much faster than sorting every feature; scikit-learn's HistGradientBoosting uses the same idea.", "millions of rows"),
      N("cats", 615, 270, "Categorical features", "output", "Variety names, districts, soil series: CatBoost handles them natively without one-hot encoding.", "varieties · districts"),
      N("choose", 845, 170, "Which one?", "decision", "On most tabular data they give similar accuracy (Notebook 1: within a few tenths of a point). Choose by cross-validation, speed and convenience, not by reputation.", "", 150, 74),
    ],
    edges: [E("core", "xgb"), E("core", "lgb"), E("core", "cat"), E("xgb", "gain"), E("lgb", "speed"), E("cat", "cats"),
      E("gain", "choose"), E("speed", "choose"), E("cats", "choose")],
    steps: [S(["core"], "All three are gradient boosting: small trees fitted to the negative gradient."),
      S(["core", "xgb", "gain"], "<b>XGBoost</b> adds second-order information and penalties on the leaves: regularised splits."),
      S(["core", "lgb", "speed"], "<b>LightGBM</b> bins features into histograms and grows the most promising leaf first: very fast."),
      S(["core", "cat", "cats"], "<b>CatBoost</b> uses ordered boosting and handles categorical features without leakage."),
      S(["gain", "speed", "cats", "choose"], "Accuracy is usually similar: choose by cross-validation, speed and data type.")],
  };

  // ------------------------------------------------------------------ A7 voting and stacking
  F.voting = {
    title: "Voting: combine different models", w: 960, h: 310,
    nodes: [
      N("x", 90, 155, "New case", "data", "The same input goes to every member.", "", 130),
      N("a", 290, 60, "Random forest", "model", "Member 1: a bagging-type ensemble."),
      N("b", 290, 155, "Gradient boosting", "model", "Member 2: a boosting-type ensemble."),
      N("c", 290, 250, "Logistic regression", "model", "Member 3: a linear model. Different kinds of model make different mistakes."),
      N("hard", 540, 80, "Hard vote", "process", "Count the predicted labels; the majority wins (ties need a rule).", "count labels", 160),
      N("soft", 540, 230, "Soft vote", "process", "Average the predicted class probabilities (optionally weighted); take the largest. Usually better than hard voting when probabilities are sensible.", "average probabilities", 160),
      N("final", 790, 155, "Final label + probability", "output", `Notebook 1: soft voting ${K(1, "soft_acc")} %, hard voting ${K(1, "hard_acc")} %; members alone ${K(1, "m_forest")}, ${K(1, "m_boost")} and ${K(1, "m_logit")} %.`, "", 170),
      N("tip", 790, 270, "Needs diverse, good members", "warn", "A weak member can drag the vote down; members that agree everywhere add nothing.", "", 170),
    ],
    edges: [E("x", "a"), E("x", "b"), E("x", "c"), E("a", "hard"), E("b", "hard"), E("c", "hard"), E("a", "soft"), E("b", "soft"), E("c", "soft"),
      E("hard", "final"), E("soft", "final"), E("final", "tip", "", { dashed: true })],
    steps: [S(["x"], "A new case goes to every member model."),
      S(["x", "a", "b", "c"], "Members are deliberately <b>different</b>: a forest, a boosted model, a linear model."),
      S(["a", "b", "c", "hard"], "<b>Hard voting</b>: count the predicted labels."),
      S(["a", "b", "c", "soft"], "<b>Soft voting</b>: average the predicted probabilities."),
      S(["hard", "soft", "final"], "The combined prediction is usually at least as good as the best member."),
      S(["final", "tip"], "It helps only if the members are good <b>and</b> make different mistakes.")],
  };

  F.stacking = {
    title: "Stacking: a meta-learner trained on out-of-fold predictions", w: 960, h: 320,
    nodes: [
      N("train", 90, 85, "Training data", "data", "All labelled rows.", "", 130),
      N("folds", 255, 85, "Split into K folds", "process", "For example K = 5.", "K = 5"),
      N("fitk", 435, 85, "Fit members on K − 1 folds", "model", "Each base model is trained without the held-out fold.", "", 160),
      N("oof", 625, 85, "Predict the held-out fold", "process", "Predictions for rows the model has <b>not</b> seen: out-of-fold (OOF). Repeat for all K folds.", "out-of-fold"),
      N("matrix", 835, 85, "OOF prediction table", "data", "One column per member (per class for probabilities), one row per training row.", "one column per member", 150),
      N("meta", 835, 240, "Train the meta-learner", "model", "A simple model (logistic or ridge regression) learns how much to trust each member, from the OOF table.", "e.g. logistic regression", 150),
      N("refit", 625, 240, "Refit members on all data", "process", "For new cases the members are retrained on all training rows.", "", 160),
      N("final", 415, 240, "New case → members → meta", "output", `Members predict, the meta-learner combines. Notebook 1: stacking ${K(1, "stack_acc")} %; members alone ${K(1, "m_forest")}, ${K(1, "m_boost")} and ${K(1, "m_logit")} %.`, "", 170),
      N("warn", 190, 240, "Never in-sample", "warn", "Training the meta-learner on predictions for rows the members were fitted on rewards overfitting. Blending: a single hold-out set instead of K folds (simpler, wastes data).", "OOF or hold-out only", 150),
    ],
    edges: [E("train", "folds"), E("folds", "fitk"), E("fitk", "oof"), E("oof", "matrix"), E("matrix", "meta"), E("meta", "refit"), E("refit", "final"), E("final", "warn", "", { dashed: true })],
    steps: [S(["train", "folds"], "Split the training data into K folds."),
      S(["folds", "fitk", "oof"], "For each fold: fit every member on the other K − 1 folds and predict the held-out fold."),
      S(["oof", "matrix"], "Collect the <b>out-of-fold</b> predictions: a table with one column per member."),
      S(["matrix", "meta"], "Train a simple <b>meta-learner</b> on that table: it learns how to weigh the members."),
      S(["meta", "refit", "final"], "Refit the members on all data; for a new case the members predict and the meta-learner combines."),
      S(["final", "warn"], "Never train the meta-learner on in-sample predictions. Blending uses a single hold-out set instead.")],
  };

  // ------------------------------------------------------------------ A8 evaluation
  F.evaluation = {
    title: "Evaluating ensembles honestly", w: 960, h: 320,
    nodes: [
      N("data", 95, 85, "Data with structure", "data", "Plots, fields, farms, villages, years, image tiles: rows within a group are alike.", "fields · farms · years", 160, 62),
      N("q", 275, 85, "Rows grouped?", "decision", "Will the model be used on new groups (a new field, a new year, a new district)? Then validation must leave out whole groups.", "", 150, 70),
      N("blocked", 470, 85, "Grouped / spatial / time CV", "process", "GroupKFold, LeaveOneGroupOut, spatial blocks, or train on past years and test on later years.", "leave whole groups out", 170),
      N("inner", 675, 85, "Tune inside training folds", "process", "Hyperparameters are chosen inside each training part (nested CV, or OOB for forests); the outer fold stays untouched.", "nested CV · OOB", 160),
      N("metric", 870, 85, "Metrics", "output", "Classes: accuracy, balanced accuracy, macro-F1, Cohen's κ, confusion matrix. Regression: RMSE, MAE, R², bias.", "κ · macro-F1 · RMSE · R²", 130),
      N("kfold", 275, 245, "Stratified K-fold", "process", "Independent rows (e.g. single grains from a well-mixed lot): random folds with the class proportions kept.", "independent rows"),
      N("warn", 470, 245, "Random CV on grouped rows", "warn", `Neighbours land in both training and test: optimistic scores. Notebook 2: random forest with coordinates, R² ${K(2, "geo_rand_r2")} (random) vs ${K(2, "geo_block_r2")} (blocked).`, "optimistic", 170),
      N("test", 870, 245, "Test once", "warn", "A final, untouched test set or group, scored once. Report the uncertainty, not only the mean.", "", 130),
    ],
    edges: [E("data", "q"), E("q", "blocked", "yes"), E("q", "kfold", "no"), E("blocked", "inner"), E("kfold", "inner"), E("inner", "metric"), E("metric", "test"),
      E("kfold", "warn", "", { dashed: true })],
    steps: [S(["data"], "Agricultural data are rarely independent rows: plots, fields, farms and years form groups."),
      S(["data", "q"], "Ask: will the model meet <b>new groups</b> in practice?"),
      S(["q", "blocked"], "If yes, validate by leaving out <b>whole groups</b> (spatial blocks, fields, years)."),
      S(["q", "kfold"], "If rows are truly independent, stratified K-fold is fine."),
      S(["kfold", "warn"], "Random folds on grouped rows put neighbours in training and test: <b>optimistic</b> scores."),
      S(["blocked", "kfold", "inner"], "Tune inside the training folds only (nested CV, or OOB for forests)."),
      S(["inner", "metric", "test"], "Report suitable metrics (κ, macro-F1 for unbalanced classes; RMSE, R²) and test once.")],
  };

  // ------------------------------------------------------------------ A9 interpretation
  F.interpretation = {
    title: "Interpreting an ensemble", w: 960, h: 310,
    nodes: [
      N("model", 90, 155, "Fitted ensemble", "model", "Hundreds of trees: no single equation to read. We need summaries.", "", 140),
      N("mdi", 300, 60, "Impurity importance", "process", "Mean decrease in impurity (MDI): total purity gain from each feature's splits, on the training data.", "MDI, from training splits", 160),
      N("perm", 300, 155, "Permutation importance", "process", "Shuffle one feature in validation data and measure the drop in score. Model-agnostic.", "shuffle on test data", 160),
      N("pdp", 300, 250, "Partial dependence", "process", "Average prediction as one feature is varied over a grid, others kept as observed: PD(x) = (1/n) Σ f(x, x<sub>i,−j</sub>). ICE curves show each case.", "average over the data", 160),
      N("bias", 525, 60, "Biased, splits credit", "warn", "MDI favours features with many distinct values and spreads credit among correlated features (Strobl et al. 2007).", "correlated · many values", 160),
      N("rank", 525, 155, "What the model uses", "output", "Correlated features share or hide importance: shuffle groups of related features together.", "", 160),
      N("curve", 525, 250, "How the prediction changes", "output", "Response curves, e.g. yield vs N rate per landscape position (Notebook 2).", "", 160),
      N("shap", 730, 250, "SHAP values", "ai", "Per-case contributions that add up to the prediction (Lundberg &amp; Lee 2017); fast exact TreeSHAP for tree ensembles.", "per-case contributions", 150),
      N("check", 870, 155, "Agronomic sense?", "decision", "Does the pattern agree with agronomy? A surprising importance is a reason to check the data for leakage, not a discovery.", "", 140, 70),
    ],
    edges: [E("model", "mdi"), E("model", "perm"), E("model", "pdp"), E("mdi", "bias"), E("perm", "rank"), E("pdp", "curve"), E("curve", "shap"),
      E("rank", "check"), E("shap", "check")],
    steps: [S(["model"], "An ensemble has no single equation: summarise it."),
      S(["model", "mdi", "bias"], "<b>Impurity importance</b> is free but biased towards many-valued and correlated features."),
      S(["model", "perm", "rank"], "<b>Permutation importance</b>: the score drop when a feature is shuffled in test data."),
      S(["model", "pdp", "curve"], "<b>Partial dependence</b> shows how the average prediction changes with one feature."),
      S(["curve", "shap"], "<b>SHAP</b> explains single predictions: each feature's contribution for this case."),
      S(["rank", "shap", "check"], "Always ask whether the pattern makes agronomic sense; surprises often reveal leakage.")],
  };

  // ------------------------------------------------------------------ A10 decision support
  F.decision_support = {
    title: "From an ensemble to a decision", w: 960, h: 320,
    nodes: [
      N("case", 90, 90, "New case", "data", "A grain, a field, a farm, a district.", "grain · field · farm", 140),
      N("ens", 270, 90, "Ensemble", "model", "Many members, one prediction plus their agreement.", ""),
      N("share", 450, 90, "Vote share / spread", "process", "Classification: share of members voting for the winner. Regression: spread (SD or quantiles) of the members' predictions.", "agreement of members"),
      N("thr", 640, 90, "Share ≥ τ?", "decision", "A reject option (Chow 1970): act automatically only when the ensemble is confident enough.", "", 150, 70),
      N("auto", 850, 90, "Automatic action", "output", "Grade, advise, map. Accuracy on these cases is higher than overall.", "", 140),
      N("expert", 640, 245, "Refer to an expert", "process", "Uncertain cases go to a seed analyst, a field visit or a lab test.", "seed analyst · field visit"),
      N("cost", 850, 245, "Set τ from costs", "ai", "τ balances the cost of a check against the cost of a wrong decision; the user, not the modeller, sets these costs.", "check vs error cost", 140),
      N("card", 420, 245, "Model card", "output", "Mitchell et al. (2019): intended use, data, metrics by group, limitations, owner, date.", "use · data · limits"),
      N("mon", 200, 245, "Monitor and retrain", "process", "New seasons, varieties, sensors: track accuracy and the referral rate; retrain when they drift.", "drift"),
    ],
    edges: [E("case", "ens"), E("ens", "share"), E("share", "thr"), E("thr", "auto", "yes"), E("thr", "expert", "no"), E("cost", "thr", "", { dashed: true }),
      E("expert", "card"), E("card", "mon"), E("mon", "case", "new data", { dashed: true, via: [[90, 245]] })],
    steps: [S(["case", "ens"], "A new case goes through the ensemble."),
      S(["ens", "share"], "Besides the prediction, read the members' <b>agreement</b>: vote share or spread."),
      S(["share", "thr"], "Compare it with a threshold τ: is the ensemble confident enough?"),
      S(["thr", "auto"], "If yes, act automatically: these cases are graded with high accuracy."),
      S(["thr", "expert"], "If not, <b>refer</b> the case to an expert: the reject option."),
      S(["cost", "thr"], "Choose τ from the costs of a check and of an error: a decision for the user."),
      S(["expert", "card", "mon"], "Document the system in a <b>model card</b> and monitor it; retrain when conditions change.")],
  };

  // ------------------------------------------------------------------ A11 workflow
  F.workflow = {
    title: "The ensemble-learning workflow for an agricultural decision", w: 960, h: 300,
    nodes: [
      N("q", 85, 70, "Decision question", "output", "What decision will the prediction support, and what does an error cost? Example: grade seed lots; set N rates per zone.", "decision · cost of errors", 150, 62),
      N("data", 245, 70, "Field / lab data", "data", "Check quality, duplicates, class balance and the group structure (fields, years, plots).", "duplicates · balance"),
      N("split", 405, 70, "Honest split", "decision", "Hold out a test set; if rows are grouped, split by group (field, block, year).", "", 150, 62),
      N("base", 565, 70, "Simple baseline", "process", "A single tree and a linear or logistic model: the bar every ensemble must clear.", "tree · linear"),
      N("ens", 725, 70, "Train ensembles", "model", "Random forest (robust default), gradient boosting (often most accurate), voting/stacking if members differ.", "RF · boosting · stacking"),
      N("tune", 885, 70, "Tune with CV / OOB", "process", "Learning rate and rounds (early stopping), depth, mtry; inside the training data only.", "", 130),
      N("test", 885, 220, "Test once", "warn", "Score the chosen model once on the held-out data, with suitable metrics.", "", 130),
      N("interp", 725, 220, "Interpret", "process", "Permutation importance, partial dependence, SHAP; check against agronomy.", "importance · PD"),
      N("conf", 560, 220, "Confidence per case", "output", "Vote share or spread: how sure is the ensemble about this case?", "vote share · spread"),
      N("rule", 395, 220, "Decision rule", "decision", "Reject option (refer uncertain cases), economic optimum (EONR), thresholds set from costs.", "", 150, 62),
      N("card", 230, 220, "Model card", "output", "Intended use, data, accuracy, limitations, owner.", ""),
      N("mon", 75, 220, "Monitor & retrain", "process", "Seasons, varieties and sensors change: track performance and retrain.", "", 130),
    ],
    edges: [E("q", "data"), E("data", "split"), E("split", "base"), E("base", "ens"), E("ens", "tune"), E("tune", "test"), E("test", "interp"),
      E("interp", "conf"), E("conf", "rule"), E("rule", "card"), E("card", "mon"), E("mon", "data", "new data", { dashed: true, via: [[75, 145], [245, 145]] })],
    steps: [S(["q"], "Start from the <b>decision</b> and the cost of errors, not from the algorithm."),
      S(["q", "data"], "Check the data: duplicates, class balance, group structure."),
      S(["data", "split"], "Split honestly: by field, block or year when rows are grouped."),
      S(["split", "base"], "Fit simple baselines first: one tree and a linear model."),
      S(["base", "ens"], "Train ensembles: forest, boosting, voting or stacking."),
      S(["ens", "tune"], "Tune with cross-validation or OOB, inside the training data."),
      S(["tune", "test"], "Test the chosen model <b>once</b>."),
      S(["test", "interp"], "Interpret: what does it use, and does that make agronomic sense?"),
      S(["interp", "conf", "rule"], "Turn predictions plus their confidence into a <b>decision rule</b>."),
      S(["rule", "card", "mon", "data"], "Document it in a model card, monitor, and retrain with new data.")],
  };

  // ------------------------------------------------------------------ Notebook 1
  F.seed_grading = {
    title: "Automated seed grading with an ensemble", w: 960, h: 320,
    nodes: [
      N("lot", 90, 75, "Seed lot sample", "data", "A sample of grains from a lot to be certified or sorted.", "", 140),
      N("cam", 270, 75, "Camera image", "process", "Grains photographed on a uniform background (Koklu &amp; Ozkan used a computer-vision system).", "uniform light"),
      N("seg", 450, 75, "Segment each grain", "process", "Image processing separates the grains and measures each one.", "one outline per grain"),
      N("feat", 640, 75, "16 shape features", "data", "Area, perimeter, length, width, convex area, roundness, compactness, four shape factors…", "size · shape", 160),
      N("ens", 845, 75, "Ensemble classifier", "model", "Trained on labelled grains of the 7 varieties.", "forest · boosting · stacking", 160, 64),
      N("out", 845, 200, "Variety + vote share", "output", "The predicted variety and how many of the trees agree.", "", 150),
      N("thr", 640, 200, "Vote share ≥ τ?", "decision", "The reject option: confident grains are graded automatically.", "", 150, 66),
      N("auto", 420, 140, "Grade automatically", "output", "Most grains, with high accuracy.", ""),
      N("man", 420, 270, "Seed analyst checks", "process", "The uncertain grains: often look-alike varieties such as SIRA and DERMASON.", ""),
      N("log", 190, 200, "Lot report", "output", "Share of each variety and of off-types in the lot; certify, sort or reject the lot.", "certify · sort · reject"),
    ],
    edges: [E("lot", "cam"), E("cam", "seg"), E("seg", "feat"), E("feat", "ens"), E("ens", "out"), E("out", "thr"), E("thr", "auto", "yes"), E("thr", "man", "no"),
      E("auto", "log"), E("man", "log")],
    steps: [S(["lot", "cam"], "A sample of the seed lot is photographed."),
      S(["cam", "seg", "feat"], "Each grain is segmented and measured: 16 size and shape features."),
      S(["feat", "ens", "out"], "The ensemble predicts the variety and reports how many trees agree."),
      S(["out", "thr", "auto"], "Confident grains are graded automatically."),
      S(["thr", "man"], "Uncertain grains go to a seed analyst."),
      S(["auto", "man", "log"], "Together they give the lot report: certify, sort or reject.")],
  };

  F.reject_option = {
    title: "Vote share and the reject option", w: 960, h: 300,
    nodes: [
      N("trees", 90, 150, "200 trees vote", "model", "Each tree of the forest names one variety for the grain.", "", 140),
      N("share", 280, 150, "Vote share", "process", "Share of the trees backing the winning variety, e.g. 170 of 200 = 0.85.", "e.g. 170/200 = 0.85"),
      N("thr", 470, 150, "Share ≥ τ?", "decision", "τ is a policy choice, not a model setting.", "", 150, 70),
      N("auto", 680, 70, "Grade automatically", "output", "High vote shares are rarely wrong.", "high accuracy", 160),
      N("manual", 680, 230, "Send to the analyst", "process", "Low vote shares: look-alike varieties, damaged or unusual grains.", "costs time", 160),
      N("trade", 880, 150, "Choose τ", "ai", `Raise τ: fewer errors, more manual work. Choose it for a target accuracy (Notebook 1: ${K(1, "target_acc")} % gives τ = ${K(1, "chosen_tau")}) or for the lowest total cost (Exercise 3).`, "target accuracy or cost", 130),
    ],
    edges: [E("trees", "share"), E("share", "thr"), E("thr", "auto", "yes"), E("thr", "manual", "no"), E("auto", "trade"), E("manual", "trade")],
    steps: [S(["trees"], "Every tree of the forest votes for a variety."),
      S(["trees", "share"], "The <b>vote share</b> of the winner measures the forest's confidence."),
      S(["share", "thr"], "Compare it with the threshold τ."),
      S(["thr", "auto"], "Above τ: grade automatically."),
      S(["thr", "manual"], "Below τ: refer the grain to a seed analyst."),
      S(["auto", "manual", "trade"], "A higher τ means fewer errors but more manual checks: choose it from the target or the costs.")],
  };

  // ------------------------------------------------------------------ Notebook 2
  F.blocked_cv = {
    title: "Random versus blocked cross-validation for field data", w: 960, h: 320,
    nodes: [
      N("field", 90, 160, "Yield-monitor points", "data", "3,443 points in strips; points a few metres apart share soil and management.", "neighbours are alike", 150),
      N("rand", 300, 70, "Random 5-fold", "process", "Each point goes to a random fold: its neighbours are almost always in the training folds.", "neighbours on both sides", 160),
      N("opt", 520, 70, "Optimistic score", "warn", "The model is tested on near-copies of what it saw. Worst when it can learn location (coordinates).", "", 150),
      N("block", 300, 250, "Blocked CV", "process", "6 blocks = 3 replicate blocks of strips × 2 years; each contains every N rate and landscape position.", "6 strip blocks", 160),
      N("fit", 520, 250, "Train on 5 blocks", "model", "Fit the model without the held-out block.", "", 150),
      N("pred", 715, 250, "Predict the held-out block", "process", "Errors come from an area the model has not seen.", "", 160),
      N("pool", 880, 250, "Repeat × 6, pool errors", "process", "Every point is predicted once, by a model that never saw its block.", "", 130, 62),
      N("honest", 880, 90, "Honest error", "output", "Closer to the error on a new area of the field. Notebook 2: random CV was optimistic for every model.", "RMSE · R²", 130),
    ],
    edges: [E("field", "rand"), E("field", "block"), E("rand", "opt"), E("block", "fit"), E("fit", "pred"), E("pred", "pool"), E("pool", "honest")],
    steps: [S(["field"], "Yield-monitor points are spatially autocorrelated: neighbours are alike."),
      S(["field", "rand", "opt"], "Random folds put each point's neighbours in training: the score is <b>optimistic</b>."),
      S(["field", "block"], "Instead, hold out a whole <b>block</b> of strips at a time."),
      S(["block", "fit", "pred"], "Train on the other 5 blocks, predict the held-out block."),
      S(["pred", "pool", "honest"], "Repeat for all 6 blocks and pool the errors: an <b>honest</b> estimate.")],
  };

  F.eonr = {
    title: "From an ensemble's response curve to an N recommendation", w: 960, h: 320,
    nodes: [
      N("model", 90, 90, "Fitted models", "model", "Linear model, random forest and gradient boosting, fitted on all points.", "linear · RF · GB", 140),
      N("pd", 275, 90, "Response curve per landscape", "process", "Partial dependence: average predicted yield of all points of one landscape position, had each received N rate n.", "partial dependence", 160),
      N("avg", 465, 90, "Average the curves", "process", "Model averaging: the mean of the three curves is less sensitive to one model's quirks.", "model averaging", 150),
      N("quad", 650, 90, "Quadratic smooth", "process", "Y = a₀ + a₁N + a₂N², fitted to the curve.", "Y = a₀ + a₁N + a₂N²", 150),
      N("price", 865, 90, "Price ratio r", "ai", "kg of grain that pay for 1 kg of N = price of N ÷ price of grain. An assumption: use your own prices.", "assumption", 140),
      N("eonr", 865, 240, "Slope = r → EONR", "output", "The N rate where one more kg of N returns exactly r kg of grain; the maximum of net return 100·(Y(N) − Y(0)) − r·N.", "max net return", 140),
      N("flat", 650, 240, "Near-optimal range", "output", `N rates whose net return is within ${K(2, "tol")} kg grain/ha of the best: the payoff curve is flat near the optimum.`, "flat payoff", 150),
      N("rec", 440, 240, "Recommendation", "decision", "A rate per landscape position (or one uniform rate), with its range.", "", 160, 70),
      N("cav", 210, 240, "Caveats", "warn", "Two seasons on one farm, model-based curves, assumed prices, no confidence interval yet.", "2 seasons · 1 farm", 150),
    ],
    edges: [E("model", "pd"), E("pd", "avg"), E("avg", "quad"), E("quad", "eonr"), E("price", "eonr"), E("eonr", "flat"), E("flat", "rec"), E("rec", "cav", "", { dashed: true })],
    steps: [S(["model", "pd"], "Ask each fitted model for the N-response curve of each landscape position (partial dependence)."),
      S(["pd", "avg"], "Average the three models' curves: model averaging is itself an ensemble."),
      S(["avg", "quad"], "Smooth each curve with a quadratic."),
      S(["quad", "price", "eonr"], "With the price ratio r, the <b>EONR</b> is where the slope equals r (maximum net return)."),
      S(["eonr", "flat"], "Read the <b>near-optimal range</b>: the payoff is flat around the optimum."),
      S(["flat", "rec", "cav"], "Give a recommendation per landscape position, with its range and caveats.")],
  };

  window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS || {}, F);
})();
