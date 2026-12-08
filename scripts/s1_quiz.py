"""Write results/s1_quiz.json: 20 multiple-choice questions for Session 1 (14 concept, 6 practical).

Practical questions take their numbers from results/s1_nb1_keys.json and results/s1_nb2_keys.json (run the notebooks first:
python common/nbbuild.py s1), so they always match the executed notebooks.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K1 = json.loads((ROOT / "results" / "s1_nb1_keys.json").read_text())
K2 = json.loads((ROOT / "results" / "s1_nb2_keys.json").read_text())


def Q(q, options, answer, explain, level="concept"):
    assert len(options) == 4 and len(set(options)) == 4 and 0 <= answer < 4, q
    return {"q": q, "options": options, "answer": answer, "explain": explain, "level": level}


def f1(x):
    return f"{float(x):.1f}"


concept = [
    Q("Two conditions must hold for a majority vote of many models to beat a single model. Which pair?",
      ["Each model is better than guessing, and the models make different mistakes",
       "The models are all of the same type, and each has many parameters",
       "The models are trained on the same data, and their errors are correlated",
       "Each model is perfect on the training data, and the data are large"], 0,
      "The Condorcet jury theorem needs p &gt; ½ for every voter and independent (or at least not fully correlated) errors."),
    Q("In a bootstrap sample of n rows drawn with replacement from n rows (large n), about what share of the rows is <b>never</b> drawn?",
      ["About 10 %", "About 25 %", "About 36.8 %", "About 50 %"], 2,
      "(1 − 1/n)<sup>n</sup> → e<sup>−1</sup> ≈ 0.368. These out-of-bag rows give the free OOB estimate."),
    Q("B models each have variance σ² and pairwise correlation ρ. What is the variance of their average?",
      ["σ²/B", "ρσ² + (1 − ρ)σ²/B", "(1 − ρ)σ² + ρσ²/B", "ρσ²/B"], 1,
      "Only the second term shrinks with B; the shared part ρσ² remains, which is why random forests decorrelate their trees."),
    Q("Which ensemble mainly reduces <b>variance</b> and cannot overfit by adding more members?",
      ["AdaBoost", "Gradient boosting", "Random forest", "Stacking with a deep meta-learner"], 2,
      "Adding trees to a forest only averages more; accuracy levels off. Boosting keeps fitting the training data and can overfit."),
    Q("What does a random forest add to plain bagging of trees?",
      ["It prunes every tree to depth 3",
       "At each split it considers only a random subset of the predictors (mtry)",
       "It re-weights the misclassified rows after each tree",
       "It fits each tree to the residuals of the previous trees"], 1,
      "Random feature subsets make the trees less alike (smaller ρ), so averaging removes more variance."),
    Q("In binary AdaBoost a learner with weighted error ε receives the weight α = ½ ln((1 − ε)/ε). What is α when ε = 0.5?",
      ["0", "0.5", "1", "It is infinite"], 0,
      "A learner no better than chance gets no say: ln(1) = 0. Small ε gives a large α."),
    Q("In gradient boosting with squared-error loss, each new tree is fitted to…",
      ["the original target y",
       "the residuals y − F(x) of the current model",
       "a bootstrap sample of the rows",
       "the predictions of a meta-learner"], 1,
      "For squared error the negative gradient is the residual; for other losses the tree fits the negative gradient."),
    Q("Why is a small learning rate η (e.g. 0.05) used in gradient boosting?",
      ["It makes each tree deeper",
       "It removes the need for validation",
       "Smaller, cautious steps usually generalise better, at the cost of more trees",
       "It turns boosting into bagging"], 2,
      "Shrinkage trades training time for stability; choose the number of rounds with early stopping."),
    Q("Which statement about LightGBM and CatBoost is correct?",
      ["LightGBM grows trees leaf-wise on histogram bins; CatBoost uses ordered boosting for categorical features",
       "LightGBM uses bootstrap samples and voting; CatBoost uses AdaBoost weights",
       "Both are random-forest libraries",
       "LightGBM needs scaled features; CatBoost cannot handle categories"], 0,
      "LightGBM: histograms and leaf-wise growth (fast). CatBoost: ordered boosting and ordered target statistics (no target leakage)."),
    Q("In stacking, the meta-learner must be trained on…",
      ["the members' predictions for the rows they were trained on",
       "out-of-fold predictions of the members",
       "the test set",
       "the raw features only"], 1,
      "In-sample predictions reward over-fitted members. Out-of-fold (or hold-out, in blending) predictions are honest."),
    Q("For seven seed varieties with very unequal class sizes, which metric gives every variety equal weight?",
      ["Overall accuracy", "Macro-F1", "Training accuracy", "R²"], 1,
      "Macro-F1 (and balanced accuracy) average over classes, so a failing small class cannot hide behind a large one."),
    Q("Yield-monitor points from one field are split into folds at random for cross-validation. What is the main risk?",
      ["The scores are pessimistic",
       "Neighbouring, near-identical points end up in training and test, so the scores are optimistic",
       "The model cannot be trained",
       "There is no risk if the data set is large"], 1,
      "Spatially autocorrelated rows need grouped or blocked CV (leave whole blocks, fields or years out)."),
    Q("Why can impurity (MDI) importance mislead?",
      ["It is computed on the test set",
       "It favours features with many distinct values and spreads credit among correlated features",
       "It only works for linear models",
       "It is always identical to permutation importance"], 1,
      "Strobl et al. (2007). Permutation importance on held-out data is a useful check, but correlated features hide each other there."),
    Q("What is a <b>reject option</b> in decision support?",
      ["Deleting rows the model gets wrong from the training data",
       "Refusing to deploy any model",
       "Acting automatically only when the ensemble agrees strongly (e.g. vote share ≥ τ) and referring the rest to an expert",
       "Removing the least important features"], 2,
      "Chow (1970). The threshold τ is set from the costs of a check and of an error: a decision for the user."),
]

pair = sorted([K1["pair_a"], K1["pair_b"]])
practical = [
    Q(f"Notebook 1: one fully grown tree was {f1(K1['deep_train_acc'])} % right on its training grains. How accurate was it on the test grains?",
      [f"{f1(K1['deep_test_acc'])} %", f"{f1(K1['deep_train_acc'])} %", f"{f1(K1['shallow_test_acc'])} %", f"{f1(K1['best_acc'])} %"], 0,
      f"It scored {f1(K1['deep_test_acc'])} %: it had memorised noise (high variance). The best ensemble reached {f1(K1['best_acc'])} %.", "practical"),
    Q(f"Notebook 1: 30 bootstrap trees scored between {f1(K1['boot_min'])} and {f1(K1['boot_max'])} % each. Their majority vote scored…",
      [f"{f1(K1['boot_mean'])} %, the average of the trees", f"{f1(K1['boot_min'])} %, like the worst tree",
       f"{f1(K1['vote30_acc'])} %, better than every single tree", "exactly 100 %"], 2,
      f"The vote reached {f1(K1['vote30_acc'])} %: averaging cancelled the trees' individual mistakes. That is bagging.", "practical"),
    Q("Notebook 1: which two varieties were most often confused with each other?",
      [f"{pair[0]} and {pair[1]}", "BOMBAY and CALI", "BARBUNYA and HOROZ", "SEKER and BOMBAY"], 0,
      f"{K1['pair_n']} test grains: similar-sized, similar-shaped varieties. BOMBAY, the largest bean, was almost never wrong.", "practical"),
    Q(f"Notebook 1: grading only grains on which at least {round(100 * float(K1['chosen_tau']))} % of the forest's trees agreed "
      f"gave {f1(K1['auto_acc'])} % accuracy. What share of grains was graded automatically?",
      [f"{f1(K1['auto_pct'])} %", "100 %", f"{f1(K1['manual_pct'])} %", f"{f1(K1['cover_at_90'] / 2)} %"], 0,
      f"{f1(K1['auto_pct'])} % automatically, {f1(K1['manual_pct'])} % to the seed analyst: fewer errors in exchange for manual work.", "practical"),
    Q(f"Notebook 2: a random forest that could also use the GPS coordinates had R² = {K2['geo_rand_r2']} under random 5-fold CV. "
      "Under blocked CV (whole strip blocks held out) its R² was…",
      [f"{K2['geo_block_r2']}, lower: random CV was optimistic", "0.99, higher", f"{K2['geo_rand_r2']}, unchanged", "below zero"], 0,
      f"{K2['geo_block_r2']}: with random folds the model copied the yield of near neighbours. Validate by leaving whole groups out.", "practical"),
    Q(f"Notebook 2: at an assumed price ratio of {K2['ratio']} kg grain per kg N, which landscape position had the highest economically optimal N rate?",
      [f"The hilltop (about {K2['rec_HT']} kg N/ha)", "The low area", "The east slope", "All positions had the same EONR"], 0,
      f"The hilltop yields least but responds most to N (the first kg of N returns about {K2['ht_slope']} kg of grain), so extra N pays there.", "practical"),
]

# vary the position of the correct answer: rotate options so answers are spread over 0-3
quiz = concept + practical
for i, q in enumerate(quiz):
    shift = (i * 3 + 1) % 4
    correct = q["options"][q["answer"]]
    q["options"] = q["options"][-shift:] + q["options"][:-shift] if shift else q["options"]
    q["answer"] = q["options"].index(correct)
assert len(quiz) == 20
(ROOT / "results" / "s1_quiz.json").write_text(json.dumps(quiz, indent=1, ensure_ascii=False))
print("results/s1_quiz.json:", len(quiz), "questions; answer positions", [q["answer"] for q in quiz])
