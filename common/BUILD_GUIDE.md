# Build guide: AIMLAR "Ensemble Learning and Anomaly Detection for Agricultural Research and Decision Support"

Project: `~/Desktop/AIMLAR/Ensemble_Anomaly_Avinash`. Public repo (later): `AvinashGopa/aimlar-ensemble-anomaly`; pages at `https://avinashgopa.github.io/aimlar-ensemble-anomaly/<page>`.
Presenter: **Dr. Avinash Gopa** (Avyagraha Research and Analytics LLP). ICAR Winter School AIMLAR, UAS Bangalore, December 2026. 4 hours in total:

| Session | Page | Hour 1 | Hour 2 |
|---|---|---|---|
| s1 · Session 1 | `ensemble.html` | Ensemble learning: theory (Part A) | Ensemble learning: practical (Part B notebook) |
| s2 · Session 2 | `anomaly.html` | Anomaly detection: theory (Part A) | Anomaly detection: practical (Part B notebook) |

Python: `~/Desktop/Agromet_AI_CBP_2026/.venv/bin/python` (scikit-learn 1.7.2, xgboost 3.4, lightgbm 4.7, pandas 2.3, numpy 2.3). Notebooks execute on the Jupyter kernel `agromet-venv`.
The browser runs Pyodide 0.29.3: scikit-learn 1.7.0, xgboost 2.1.4, lightgbm 4.6.0, pandas 2.3.3, numpy 2.2.5, scipy 1.14.1, matplotlib 3.8.4, statsmodels 0.14.4. Write code that works on **both** version sets (no APIs newer than sklearn 1.7.0 / xgboost 2.1; for example `XGBClassifier(...)` with plain integer labels, no `device=` arg).

## Files each session owns (N = 1 or 2). Do not edit anything else.
- `scripts/sN_content.py`: `META`, `NOTEBOOKS`, `KEYS`, `CHECKS`. Import the cell helpers from `shared` (see `common/shared.py`): `M C COLAB I TEACH FLOW X SETUP()`. (Do not use `ASK` or `LLM_SETUP`: this course uses no LLM.)
- `scripts/sN_page.py`: `META`, `THEORY`, `THEORY_TOC`, `PLAN`, `EXTRA`, `EXTRA_TITLE`, `EXTRA_TOC`, `DATA_FILES`, `PACKAGES`, `MICROPIP`, `SCRIPTS`, `FILES_TABLE`, `REFERENCES`, `glance(keys)`.
- `docs/assets/sN_*.js`: flowchart definitions (`window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS||{}, {...})`) and the page's interactive explorers.
- `scripts/sN_*.py` helpers (e.g. a data-prep script), `results/sN_*`, and new data files named `data/sN_*`.
- `results/sN_quiz.json`: quiz questions (see "Quiz" below).
- **Never edit** `common/*`, `docs/assets/runner.js`, `flowchart.js`, `site.css`, shared data files (`data/dry_bean.csv`, `data/lasrosas_corn.csv`, `data/gkvk_weather_1991_2025.csv`) or the other session's files. Put extra CSS in a `<style>` block inside your `THEORY` or `EXTRA` HTML. If the framework truly blocks you, work around it in your own files and describe the problem in your final report.
- Study the reference implementation before writing: `~/Desktop/Agromet_HandsOn234_Avyagraha/scripts/ho3_content.py`, `ho3_page.py`, `docs/assets/ho3_flows.js`, `docs/assets/ho3_explorer.js` (same framework; there "Hands-on 3" ≈ our "Session N"). Read `common/sitebuild.py` and `common/nbbuild.py` to see exactly how your dicts are used, and `docs/assets/flowchart.js` + `runner.js` for the widget/runner APIs.

## Commands
```
cd ~/Desktop/AIMLAR/Ensemble_Anomaly_Avinash
PY=~/Desktop/Agromet_AI_CBP_2026/.venv/bin/python
$PY common/nbbuild.py sN [1 2]                 # STUDENT + executed INSTRUCTOR notebooks; fills and checks {{keys}}
$PY common/sitebuild.py sN                     # docs/<page> (also syncs data/ and notebooks/ into docs/)
$PY common/test_page.py <page> --port 880N --shots   # headless Chrome: flowcharts, charts, all cells run in-browser
```
Use port 8801 for s1 and 8802 for s2 (both builders run at the same time).

## META fields
- content `META = {"ho": "sN", "label": "Session N", "title": ..., "page": ..., "data_note": ...}` (`label` and `title` appear in the notebook header as "Session N · Notebook k of n: …").
- page `META = {"ho": "sN", "label": "Session N", "id": "sN", "title": ..., "short": ..., "page": ..., "lead": ...}`.
- Notebook `file` names: `S{N}_NB{k}_<Topic>` (e.g. `S1_NB1_Ensemble_Practical`). One practical notebook per session is the default (≈ 60 minutes of class time); a second short notebook is fine if it really helps.

## Content rules
- **Audience:** agricultural scientists, PG students and faculty (agronomy, statistics, economics, extension), many new to ML. Plain language first, then the formula. Every method gets: what it does in plain words, the key formula, main settings, when to use it, a common mistake.
- **Theory (Part A, 60 min of lecture).** Sections A1…An with `THEORY_TOC`. Rich, well-structured HTML (tables, `box` classes: key, stat, try, warn, teach, interp, bio; `grid2`/`grid3` layouts; `formula` divs). Agricultural examples throughout. One **interactive flowchart for every method** and for the overall workflow (≥ 4 steps each, each step a teaching sentence, every node with a `detail`). Node kinds: `data`, `process`, `model`, `decision`, `output`, `ai`, `warn`; viewBox `w` ≈ 900–1000, node `w` ≈ 130–170.
- **Practical (Part B, 60 min).** A short plain-language markdown before every code cell; `I(...)` interpretation after key outputs; `TEACH(...)` trainer notes (what to show/ask/common mistakes); 3–5 exercises `X(...)` with a blank-ish student version and a full solution. Decision-support framing: end with a concrete recommendation/decision a scientist or extension officer could act on, plus its limitations.
- **Part C interactive explorers** (`EXTRA`, `EXTRA_TOC`): 2–4 JavaScript/Plotly widgets that let participants play with the core idea (sliders, step-through). They must work without Python. Charts use `<div class="plot" ...>` and Plotly (`assets/plotly.min.js` is loaded). Any data an explorer needs: compute it in your build (Python) and write it to `docs/assets/sN_*.js` or `.json`, so every number is real.
- **PLAN**: a timetable for the 2 hours of this session (theory hour + practical hour, in minutes, no clock times), learning outcomes, and a "how to run this session" box for the presenter.
- **glance(keys)**: 3–6 stat tiles of the headline results (`<div class="glance"><div class="stat-tile"><div class="num">…</div><div class="lbl">…</div></div>…</div>`).
- **Real numbers only.** Every number quoted in markdown, interpretation and theory text that comes from the data must come from `{{key}}` placeholders (`KEYS` = expressions evaluated at the end of the notebook) and `CHECKS` must assert the wording (higher/lower, best model, significant or not). In `THEORY`/`PLAN`/`glance` (page side) read numbers from `results/sN_nb1_keys.json` (as `ho3_page.py` does). Use **unique variable names** for anything a key reads (an exercise that reuses a name must not overwrite it).
- **Browser limits (Pyodide):** no `torch`, no `!pip`, no internet reads (use files in `data/`). Run-all of each notebook in the browser must stay under ~90 s: keep models light (`n_estimators` ≤ 200, subsample big data with a fixed `random_state` and say so, `n_jobs=1` is fine). Use `COLAB(...)` only for Colab-only cells.
- **Reproducibility:** fixed `random_state` everywhere; results identical in Jupyter and the browser up to small library-version differences (the page shows saved outputs; live runs may differ in the last decimal; say so where relevant).
- **Branding** is automatic (Avyagraha header and footer in notebooks; hero with Avyagraha + ICAR + UAS logos and footer on the page). Do not add other people's names. Presenter text: "Dr. Avinash Gopa".
- **Honesty:** state data sources and limitations (ERA5 is reanalysis, not observatory data; synthetic faults are synthetic; Dry Bean has 68 exact duplicate rows). Never invent citations: give only references you are sure of (author, year, title, venue; DOI if sure).

## Data (shared, read-only)
- `data/dry_bean.csv`: UCI Dry Bean dataset (Koklu & Ozkan 2020, *Computers and Electronics in Agriculture* 174: 105507; CC BY 4.0). 13,611 grains × 16 shape features from images + `Class` (7 registered Turkish dry-bean varieties: DERMASON 3546, SIRA 2636, SEKER 2027, HOROZ 1928, CALI 1630, BARBUNYA 1322, BOMBAY 522). Columns: Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation (sic), Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, roundness, Compactness, ShapeFactor1–4, Class. 68 exact duplicate rows. No missing values.
- `data/lasrosas_corn.csv`: on-farm N trial in maize, Las Rosas farm, Córdoba, Argentina, 1999 and 2001 (Anselin, Bongiovanni & Lowenberg-DeBoer 2004, *Am. J. Agric. Econ.* 86: 675–687; distributed in R package agridat as `lasrosas.corn`). 3,443 yield-monitor points: point_id, year, lat, long, yield_q_ha, n_kg_ha (6 rates), topo (W, HT, LO, E), bv (brightness value, a soil proxy), rep (R1–R3), n_level (N0–N5).
- `data/gkvk_weather_1991_2025.csv`: GKVK Bengaluru daily weather 1991-01-01 … 2025-12-31 from ECMWF ERA5 reanalysis via Open-Meteo. Columns: Date, Rainfall_mm, Tmax_C, Tmin_C, RH_pct, WindSpeed_kmph, Sunshine_hr, ET0_mm. Reanalysis, not observatory records: say so.

## Quiz
Write `results/sN_quiz.json`: a list of **20** multiple-choice questions for this session:
`[{"q": "...", "options": ["...","...","...","..."], "answer": 0, "explain": "...", "level": "concept"|"practical"}, ...]`
- ~14 concept questions (from Part A) and ~6 practical questions about the notebook's real results (numbers taken from the keys json **after** the build, not typed from memory; generate the file with a small script `scripts/sN_quiz.py` that reads `results/sN_nb1_keys.json`).
- Exactly one correct option; plausible distractors; the correct position varies; `explain` says why (1–2 sentences). HTML allowed in text (`<b>`, `<sub>`).

## Verify before you finish
1. `nbbuild.py sN` → 0 errors, all CHECKS true.
2. `sitebuild.py sN` → page written.
3. `test_page.py <page> --port 880N --shots` prints `PAGE OK` (flowcharts render and step, every chart renders, every cell runs live in the browser without error, no JS errors). Check the notebook's browser run-all time.
4. Read the PNG screenshots in `results/screenshots/<page>/` and fix overlap, overflow or clipped flowchart labels.
5. Final report: files written, keys/headline results, browser timing, anything you could not do, and any framework problem.
