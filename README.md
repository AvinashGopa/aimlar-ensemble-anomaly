<a href="https://www.aviqlabs.com"><img src="docs/assets/avyagraha_logo_blue.png" width="150" align="right" alt="Avyagraha"></a>

# Ensemble Learning and Anomaly Detection for Agricultural Research and Decision Support

**ICAR Winter School "Applications of Artificial Intelligence & Machine Learning in Agricultural Research" (AIMLAR)**
Department of Agricultural Statistics, Applied Mathematics & Computer Science, College of Agriculture, UAS, GKVK, Bengaluru · December 2026

**Resource person:** Dr. Avinash Gopa, Founder, CEO & Research Scientist, Avyagraha Research and Analytics LLP · [www.aviqlabs.com](https://www.aviqlabs.com)

## 👉 Course page: https://avinashgopa.github.io/aimlar-ensemble-anomaly/

| Hour | Part | Page |
|---|---|---|
| 1 | Ensemble learning: theory (bagging, random forest, Extra-Trees, AdaBoost, gradient boosting, XGBoost, LightGBM, voting, stacking, evaluation, interpretation, decision support) | [ensemble.html](https://avinashgopa.github.io/aimlar-ensemble-anomaly/ensemble.html) |
| 2 | Ensemble learning: practical, with dry-bean seed grading and a reject option, plus maize yield prediction and an economically optimal N rate | [ensemble.html](https://avinashgopa.github.io/aimlar-ensemble-anomaly/ensemble.html#nbs1-1) |
| 3 | Anomaly detection: theory (point, contextual and collective anomalies; z, robust MAD, IQR, Mahalanobis/MCD, climatology, CUSUM, LOF, Isolation Forest, One-Class SVM, evaluation, detector ensembles) | [anomaly.html](https://avinashgopa.github.io/aimlar-ensemble-anomaly/anomaly.html) |
| 4 | Anomaly detection: practical, with weather-station quality control and seed-lot novelty detection | [anomaly.html](https://avinashgopa.github.io/aimlar-ensemble-anomaly/anomaly.html#nbs2-1) |
| Close | 40-question quiz with instant feedback | [quiz.html](https://avinashgopa.github.io/aimlar-ensemble-anomaly/quiz.html) |

Every method has an interactive flowchart, and each session ends with interactive explorers (JavaScript). Every code cell runs in the browser through Pyodide, with nothing to install, or in Google Colab:

| Notebook | Colab |
|---|---|
| S1 · NB1 · Ensembles for automated seed grading (Dry Bean) | [participant](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S1_NB1_Ensemble_Seed_Grading_STUDENT.ipynb) · [with solutions](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S1_NB1_Ensemble_Seed_Grading_INSTRUCTOR.ipynb) |
| S1 · NB2 · Yield prediction and an N recommendation (Las Rosas maize) | [participant](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S1_NB2_Ensemble_Yield_N_Recommendation_STUDENT.ipynb) · [with solutions](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S1_NB2_Ensemble_Yield_N_Recommendation_INSTRUCTOR.ipynb) |
| S2 · NB1 · Quality control of a weather-station feed (GKVK) | [participant](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S2_NB1_Weather_Station_QC_STUDENT.ipynb) · [with solutions](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S2_NB1_Weather_Station_QC_INSTRUCTOR.ipynb) |
| S2 · NB2 · Novelty detection for seed-lot purity (Dry Bean) | [participant](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S2_NB2_Seed_Lot_Novelty_STUDENT.ipynb) · [with solutions](https://colab.research.google.com/github/AvinashGopa/aimlar-ensemble-anomaly/blob/main/notebooks/S2_NB2_Seed_Lot_Novelty_INSTRUCTOR.ipynb) |

## Graphical abstracts (`docs/assets/ga/`)

Three 16:9 PNGs (4800 × 2700 px, slide- and print-ready) with the Avyagraha logo: a **course roadmap** (`Ensemble_Anomaly_Roadmap.png`: which ensemble or anomaly detector to use, how to validate, how to decide, pitfalls) and one **graphical abstract per session** (`GA_Session1_Ensemble_Learning.png`, `GA_Session2_Anomaly_Detection.png`). They appear on the course home page (#ga) and near the top of each session page. Every number in them is read from `results/*_keys.json` (and the plots from `data/`), never typed by hand. Made by `scripts/graphics/` (HTML/CSS + matplotlib, rendered with Playwright/Chrome).

## Data (`data/`)

- `dry_bean.csv`: 13,611 grains of 7 dry-bean varieties, with 16 shape features measured from images. Koklu, M. & Ozkan, I. A. (2020), *Computers and Electronics in Agriculture* 174: 105507. UCI Machine Learning Repository, CC BY 4.0. The file has 68 exact duplicate rows, which the notebooks remove.
- `lasrosas_corn.csv`: on-farm maize nitrogen trial, Las Rosas, Córdoba, Argentina, 1999 and 2001; 3,443 yield-monitor points. Anselin, Bongiovanni & Lowenberg-DeBoer (2004), *Am. J. Agric. Econ.* 86: 675–687. Distributed in the R package agridat.
- `gkvk_weather_1991_2025.csv`: GKVK Bengaluru daily weather from ECMWF ERA5 reanalysis via Open-Meteo, CC BY 4.0. This is reanalysis, not observatory records.
- `s2_aws_feed.csv`, `s2_fault_key.csv`: the GKVK series for 2016–2025 with **synthetic**, documented sensor faults and their answer key. Made by `s2_make_data.py` (fixed seed).

## How the numbers are checked

Numbers quoted in the text are never typed by hand. Each notebook is executed during the build, and every number in the text comes from its results. Checks assert that the wording (better/worse, best model) matches the numbers. `common/test_page.py` runs every cell of each page in headless Chrome, steps every flowchart and renders every chart.

## Rebuilding

```bash
PY=python   # needs scikit-learn, xgboost, lightgbm, pandas, matplotlib, nbconvert, mistune, pygments, playwright
$PY scripts/s2_make_data.py
$PY common/nbbuild.py s1 && $PY common/nbbuild.py s2      # notebooks (executed, numbers checked)
$PY common/sitebuild.py s1 s2 hub quiz                     # docs/*.html
$PY common/test_page.py ensemble.html && $PY common/test_page.py anomaly.html
$PY scripts/graphics/make_all.py                           # graphical abstracts (after the notebooks; warns on overflow)
```

---
Prepared by **Dr. Avinash Gopa**, Avyagraha Research and Analytics LLP · [www.aviqlabs.com](https://www.aviqlabs.com) · avinashstat@aviqlabs.com
