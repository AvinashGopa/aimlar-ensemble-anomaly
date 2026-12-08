window.QUIZ = {
 "sets": {
  "s1": {
   "title": "Session 1 · Ensemble learning",
   "page": "ensemble.html",
   "questions": [
    {
     "q": "Two conditions must hold for a majority vote of many models to beat a single model. Which pair?",
     "options": [
      "Each model is perfect on the training data, and the data are large",
      "Each model is better than guessing, and the models make different mistakes",
      "The models are all of the same type, and each has many parameters",
      "The models are trained on the same data, and their errors are correlated"
     ],
     "answer": 1,
     "explain": "The Condorcet jury theorem needs p &gt; ½ for every voter and independent (or at least not fully correlated) errors.",
     "level": "concept"
    },
    {
     "q": "In a bootstrap sample of n rows drawn with replacement from n rows (large n), about what share of the rows is <b>never</b> drawn?",
     "options": [
      "About 10 %",
      "About 25 %",
      "About 36.8 %",
      "About 50 %"
     ],
     "answer": 2,
     "explain": "(1 − 1/n)<sup>n</sup> → e<sup>−1</sup> ≈ 0.368. These out-of-bag rows give the free OOB estimate.",
     "level": "concept"
    },
    {
     "q": "B models each have variance σ² and pairwise correlation ρ. What is the variance of their average?",
     "options": [
      "ρσ² + (1 − ρ)σ²/B",
      "(1 − ρ)σ² + ρσ²/B",
      "ρσ²/B",
      "σ²/B"
     ],
     "answer": 0,
     "explain": "Only the second term shrinks with B; the shared part ρσ² remains, which is why random forests decorrelate their trees.",
     "level": "concept"
    },
    {
     "q": "Which ensemble mainly reduces <b>variance</b> and cannot overfit by adding more members?",
     "options": [
      "Random forest",
      "Stacking with a deep meta-learner",
      "AdaBoost",
      "Gradient boosting"
     ],
     "answer": 0,
     "explain": "Adding trees to a forest only averages more; accuracy levels off. Boosting keeps fitting the training data and can overfit.",
     "level": "concept"
    },
    {
     "q": "What does a random forest add to plain bagging of trees?",
     "options": [
      "It fits each tree to the residuals of the previous trees",
      "It prunes every tree to depth 3",
      "At each split it considers only a random subset of the predictors (mtry)",
      "It re-weights the misclassified rows after each tree"
     ],
     "answer": 2,
     "explain": "Random feature subsets make the trees less alike (smaller ρ), so averaging removes more variance.",
     "level": "concept"
    },
    {
     "q": "In binary AdaBoost a learner with weighted error ε receives the weight α = ½ ln((1 − ε)/ε). What is α when ε = 0.5?",
     "options": [
      "0",
      "0.5",
      "1",
      "It is infinite"
     ],
     "answer": 0,
     "explain": "A learner no better than chance gets no say: ln(1) = 0. Small ε gives a large α.",
     "level": "concept"
    },
    {
     "q": "In gradient boosting with squared-error loss, each new tree is fitted to…",
     "options": [
      "the residuals y − F(x) of the current model",
      "a bootstrap sample of the rows",
      "the predictions of a meta-learner",
      "the original target y"
     ],
     "answer": 0,
     "explain": "For squared error the negative gradient is the residual; for other losses the tree fits the negative gradient.",
     "level": "concept"
    },
    {
     "q": "Why is a small learning rate η (e.g. 0.05) used in gradient boosting?",
     "options": [
      "Smaller, cautious steps usually generalise better, at the cost of more trees",
      "It turns boosting into bagging",
      "It makes each tree deeper",
      "It removes the need for validation"
     ],
     "answer": 0,
     "explain": "Shrinkage trades training time for stability; choose the number of rounds with early stopping.",
     "level": "concept"
    },
    {
     "q": "Which statement about LightGBM and CatBoost is correct?",
     "options": [
      "LightGBM needs scaled features; CatBoost cannot handle categories",
      "LightGBM grows trees leaf-wise on histogram bins; CatBoost uses ordered boosting for categorical features",
      "LightGBM uses bootstrap samples and voting; CatBoost uses AdaBoost weights",
      "Both are random-forest libraries"
     ],
     "answer": 1,
     "explain": "LightGBM: histograms and leaf-wise growth (fast). CatBoost: ordered boosting and ordered target statistics (no target leakage).",
     "level": "concept"
    },
    {
     "q": "In stacking, the meta-learner must be trained on…",
     "options": [
      "the members' predictions for the rows they were trained on",
      "out-of-fold predictions of the members",
      "the test set",
      "the raw features only"
     ],
     "answer": 1,
     "explain": "In-sample predictions reward over-fitted members. Out-of-fold (or hold-out, in blending) predictions are honest.",
     "level": "concept"
    },
    {
     "q": "For seven seed varieties with very unequal class sizes, which metric gives every variety equal weight?",
     "options": [
      "Macro-F1",
      "Training accuracy",
      "R²",
      "Overall accuracy"
     ],
     "answer": 0,
     "explain": "Macro-F1 (and balanced accuracy) average over classes, so a failing small class cannot hide behind a large one.",
     "level": "concept"
    },
    {
     "q": "Yield-monitor points from one field are split into folds at random for cross-validation. What is the main risk?",
     "options": [
      "The model cannot be trained",
      "There is no risk if the data set is large",
      "The scores are pessimistic",
      "Neighbouring, near-identical points end up in training and test, so the scores are optimistic"
     ],
     "answer": 3,
     "explain": "Spatially autocorrelated rows need grouped or blocked CV (leave whole blocks, fields or years out).",
     "level": "concept"
    },
    {
     "q": "Why can impurity (MDI) importance mislead?",
     "options": [
      "It is always identical to permutation importance",
      "It is computed on the test set",
      "It favours features with many distinct values and spreads credit among correlated features",
      "It only works for linear models"
     ],
     "answer": 2,
     "explain": "Strobl et al. (2007). Permutation importance on held-out data is a useful check, but correlated features hide each other there.",
     "level": "concept"
    },
    {
     "q": "What is a <b>reject option</b> in decision support?",
     "options": [
      "Deleting rows the model gets wrong from the training data",
      "Refusing to deploy any model",
      "Acting automatically only when the ensemble agrees strongly (e.g. vote share ≥ τ) and referring the rest to an expert",
      "Removing the least important features"
     ],
     "answer": 2,
     "explain": "Chow (1970). The threshold τ is set from the costs of a check and of an error: a decision for the user.",
     "level": "concept"
    },
    {
     "q": "Notebook 1: one fully grown tree was 100.0 % right on its training grains. How accurate was it on the test grains?",
     "options": [
      "100.0 %",
      "81.5 %",
      "92.5 %",
      "88.0 %"
     ],
     "answer": 3,
     "explain": "It scored 88.0 %: it had memorised noise (high variance). The best ensemble reached 92.5 %.",
     "level": "practical"
    },
    {
     "q": "Notebook 1: 30 bootstrap trees scored between 87.1 and 88.8 % each. Their majority vote scored…",
     "options": [
      "91.4 %, better than every single tree",
      "exactly 100 %",
      "88.0 %, the average of the trees",
      "87.1 %, like the worst tree"
     ],
     "answer": 0,
     "explain": "The vote reached 91.4 %: averaging cancelled the trees' individual mistakes. That is bagging.",
     "level": "practical"
    },
    {
     "q": "Notebook 1: which two varieties were most often confused with each other?",
     "options": [
      "SEKER and BOMBAY",
      "DERMASON and SIRA",
      "BOMBAY and CALI",
      "BARBUNYA and HOROZ"
     ],
     "answer": 1,
     "explain": "363 test grains: similar-sized, similar-shaped varieties. BOMBAY, the largest bean, was almost never wrong.",
     "level": "practical"
    },
    {
     "q": "Notebook 1: grading only grains on which at least 81 % of the forest's trees agreed gave 98.0 % accuracy. What share of grains was graded automatically?",
     "options": [
      "80.2 %",
      "100 %",
      "19.8 %",
      "36.4 %"
     ],
     "answer": 0,
     "explain": "80.2 % automatically, 19.8 % to the seed analyst: fewer errors in exchange for manual work.",
     "level": "practical"
    },
    {
     "q": "Notebook 2: a random forest that could also use the GPS coordinates had R² = 0.95 under random 5-fold CV. Under blocked CV (whole strip blocks held out) its R² was…",
     "options": [
      "0.99, higher",
      "0.95, unchanged",
      "below zero",
      "0.89, lower: random CV was optimistic"
     ],
     "answer": 3,
     "explain": "0.89: with random folds the model copied the yield of near neighbours. Validate by leaving whole groups out.",
     "level": "practical"
    },
    {
     "q": "Notebook 2: at an assumed price ratio of 6.0 kg grain per kg N, which landscape position had the highest economically optimal N rate?",
     "options": [
      "The east slope",
      "All positions had the same EONR",
      "The hilltop (about 65 kg N/ha)",
      "The low area"
     ],
     "answer": 2,
     "explain": "The hilltop yields least but responds most to N (the first kg of N returns about 15.4 kg of grain), so extra N pays there.",
     "level": "practical"
    }
   ]
  },
  "s2": {
   "title": "Session 2 · Anomaly detection",
   "page": "anomaly.html",
   "questions": [
    {
     "q": "At GKVK a maximum temperature of 34 °C is ordinary in April but very unusual in August. What kind of anomaly is 34 °C in August?",
     "options": [
      "A point (global) anomaly",
      "A collective anomaly",
      "A contextual anomaly",
      "Random noise"
     ],
     "answer": 2,
     "explain": "The value is normal in general but unusual <b>for its context</b> (the time of year), which is the definition of a contextual anomaly.",
     "level": "concept"
    },
    {
     "q": "The modified (robust) z-score of Iglewicz and Hoaglin is M = 0.6745 (x − median) / MAD. Which cut-off do they recommend?",
     "options": [
      "|M| > 3.5",
      "|M| > 1.96",
      "|M| > 2.5",
      "|M| > 6"
     ],
     "answer": 0,
     "explain": "Iglewicz and Hoaglin (1993) suggest flagging |M| &gt; 3.5. The constant 0.6745 makes MAD comparable to the SD for normal data.",
     "level": "concept"
    },
    {
     "q": "Why is the median absolute deviation (MAD) multiplied by 1.4826 before it is used as a 'robust SD'?",
     "options": [
      "To convert °C to °F",
      "So that, for normally distributed data, it estimates the standard deviation",
      "To make it larger than the SD on purpose",
      "Because 1.4826 is the 97.5 % normal quantile"
     ],
     "answer": 1,
     "explain": "For normal data MAD ≈ 0.6745 σ, so 1.4826 × MAD (= MAD / 0.6745) estimates σ while staying robust to outliers.",
     "level": "concept"
    },
    {
     "q": "A station file contains a few −99 codes. The global z-score then fails to flag several other clear errors. What is this effect called?",
     "options": [
      "Swamping",
      "Overfitting",
      "Leakage",
      "Masking"
     ],
     "answer": 3,
     "explain": "Gross outliers inflate the mean and SD so that other outliers no longer look extreme: <b>masking</b>. Swamping is the opposite: good values wrongly flagged.",
     "level": "concept"
    },
    {
     "q": "A seed lab trains a detector only on grains of varieties it knows, and wants alarms for grains of any new variety. Which setting is this?",
     "options": [
      "Semi-supervised novelty detection",
      "Supervised classification",
      "Unsupervised clustering",
      "Reinforcement learning"
     ],
     "answer": 0,
     "explain": "Training on normal examples only and flagging anything new is novelty detection (semi-supervised).",
     "level": "concept"
    },
    {
     "q": "In an isolation forest, an anomaly typically has…",
     "options": [
      "a long average path length and a score near 0",
      "a short average path length and a score s(x) near 1",
      "a score of exactly 0.5",
      "the largest number of neighbours"
     ],
     "answer": 1,
     "explain": "Anomalies are isolated by few random cuts, so E[h(x)] is short and s(x) = 2<sup>−E[h(x)]/c(n)</sup> approaches 1.",
     "level": "concept"
    },
    {
     "q": "In the isolation-forest score s(x) = 2<sup>−E[h(x)]/c(n)</sup>, what is c(n) = 2H(n−1) − 2(n−1)/n?",
     "options": [
      "The number of trees",
      "The contamination share",
      "The average path length of an unsuccessful search in a binary search tree of n points, used to normalise h(x)",
      "The depth of the deepest tree"
     ],
     "answer": 2,
     "explain": "c(n) normalises path lengths so that scores are comparable for any subsample size; H(i) ≈ ln i + 0.5772.",
     "level": "concept"
    },
    {
     "q": "A grain has a local outlier factor (LOF) of 3. What does that mean?",
     "options": [
      "Its local density is about one third of the density around its neighbours",
      "It is three standard deviations from the mean",
      "It has three neighbours",
      "It belongs to cluster number 3"
     ],
     "answer": 0,
     "explain": "LOF = average local density of the neighbours / local density of the point. Values ≫ 1 mean the point sits in a much sparser region than its neighbours.",
     "level": "concept"
    },
    {
     "q": "Why is the Minimum Covariance Determinant (MCD) used instead of the ordinary covariance when computing Mahalanobis distances for outlier detection?",
     "options": [
      "It is faster to compute",
      "It removes the need for a cut-off",
      "It works only for one variable",
      "The ordinary mean and covariance are pulled by the outliers themselves; MCD estimates them from the most concentrated subset"
     ],
     "answer": 3,
     "explain": "MCD gives a robust centre and covariance; d² can then be compared with a χ²<sub>p</sub> quantile.",
     "level": "concept"
    },
    {
     "q": "The CUSUM of annual mean temperatures looks like a 'V'. What does that usually indicate?",
     "options": [
      "A single typing error",
      "A shift in level, with the change near the bottom of the V",
      "Perfectly random data",
      "A stuck sensor"
     ],
     "answer": 1,
     "explain": "Deviations below the mean pull the cumulative sum down, deviations above push it up: a level shift turns the CUSUM into a V (or Λ).",
     "level": "concept"
    },
    {
     "q": "Only 2 % of the records are faulty. Why is accuracy a poor way to compare detectors?",
     "options": [
      "Accuracy cannot be computed for rare classes",
      "Accuracy always favours the isolation forest",
      "A detector that flags nothing is already 98 % accurate; precision, recall and PR-AUC show what matters",
      "Accuracy ignores true negatives"
     ],
     "answer": 2,
     "explain": "With rare anomalies the trivial 'all normal' rule is highly accurate and useless. PR-AUC's baseline equals the anomaly share, so it separates good from useless detectors.",
     "level": "concept"
    },
    {
     "q": "A humidity sensor repeats exactly the same value for eight days; each value is normal for the season. Which test catches it?",
     "options": [
      "A run-length (stuck-sensor) test for collective anomalies",
      "A global z-score",
      "A seasonal z-score",
      "Tukey's IQR fences"
     ],
     "answer": 0,
     "explain": "Each value is ordinary; only the run is unusual, so a collective test (run length compared with trusted data) is needed.",
     "level": "concept"
    },
    {
     "q": "Before averaging the scores of an isolation forest, LOF and a one-class SVM in an ensemble, you should…",
     "options": [
      "average the raw scores directly",
      "keep only the highest raw score",
      "put them on a common scale (ranks or robust z-scores)",
      "multiply them"
     ],
     "answer": 2,
     "explain": "The detectors' scores have different units and ranges; normalise them (ranks, robust z) before combining.",
     "level": "concept"
    },
    {
     "q": "A detector flags a day with 126 mm of rain, full cloud and 97 % RH. The other variables agree that it was a real storm. What should the QC officer do?",
     "options": [
      "Delete it: it is an outlier",
      "Replace it with the monthly mean",
      "Keep the value with its flag and note that it was reviewed and confirmed as a real extreme",
      "Delete the whole year"
     ],
     "answer": 2,
     "explain": "<b>Flag ≠ delete.</b> Real extremes are exactly the records that pest models, insurance schemes and advisories need.",
     "level": "concept"
    },
    {
     "q": "In Notebook 1 the physical range and consistency rules flagged 59 values. What did the answer key show?",
     "options": [
      "All 59 were real faults, but the rules missed every spike, RH dip and stuck sensor",
      "About half were false alarms",
      "They found every injected fault",
      "They found only the stuck sensors"
     ],
     "answer": 0,
     "explain": "Rule precision was 100 %, but 108 of the 167 faulty values passed every rule: they need statistics and context.",
     "level": "practical"
    },
    {
     "q": "The global z-score (|z| > 3) found 0 of the 30 injected Tmax spikes. Why?",
     "options": [
      "The spikes were too large",
      "The −99 codes and °F values inflated the SD of Tmax to 5.9 °C (it is 3.0 °C after the rules), and the spikes lie inside the whole-year range",
      "The z-score only works for rainfall",
      "The threshold of 3 is too low"
     ],
     "answer": 1,
     "explain": "Masking by gross errors plus a whole-year threshold: a seasonal spike stays inside the annual range.",
     "level": "practical"
    },
    {
     "q": "Judging Tmax against its own season (climatology z) changed the PR-AUC for Tmax faults from 0.46 (global z) to…",
     "options": [
      "0.41",
      "0.46",
      "1.00",
      "0.78"
     ],
     "answer": 3,
     "explain": "The contextual z-score found 18 of 30 spikes; its remaining false alarms were genuinely unusual days, to be reviewed, not deleted.",
     "level": "practical"
    },
    {
     "q": "Which single detector ranked the single-day faults of Notebook 1 best (highest PR-AUC), and which worst?",
     "options": [
      "Best: Isolation forest; worst: LOF (k=35)",
      "Best: LOF (k=35) (0.88); worst: Isolation forest (0.31)",
      "All detectors were equal",
      "Best: the one-class SVM; worst: LOF"
     ],
     "answer": 1,
     "explain": "The four-detector ensemble (average robust z) reached 0.83: close to the best without knowing in advance which detector suits the station.",
     "level": "practical"
    },
    {
     "q": "The CUSUM of GKVK annual mean Tmax (ERA5) turned at 2015. What was found?",
     "options": [
      "Annual mean Tmax rose from 28.12 to 28.96 °C (Pettitt p = 0.002): a real shift, not an error to delete",
      "A stuck sensor in 2015",
      "No change at all",
      "A drop of 0.85 °C caused by the injected faults"
     ],
     "answer": 0,
     "explain": "The shift is in the original ERA5 record (no injected faults). In a station record it would prompt a check of the station history and homogenisation.",
     "level": "practical"
    },
    {
     "q": "In Notebook 2, LOF (k=35, novelty) was trained only on six known bean varieties. At a 1 % false-alarm rate it caught what share of the unseen BARBUNYA grains?",
     "options": [
      "11 %",
      "100 %",
      "60 %",
      "1 %"
     ],
     "answer": 2,
     "explain": "60 % at 1 % false alarms (79 % at 5 %). The detector should prioritise grains for an analyst's check, not reject lots on its own.",
     "level": "practical"
    }
   ]
  }
 }
};
