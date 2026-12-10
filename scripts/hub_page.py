"""Landing page docs/index.html (built by: python common/sitebuild.py hub)."""
import html
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import shared as S  # noqa: E402
from sitebuild import COLAB, DOCS, PARTNER_LOGOS, ga_figure, page_shell  # noqa: E402

SESSIONS = [
    ("s1", "1", "ensemble.html", "Ensemble Learning",
     "Why many models beat one: bagging, random forests, Extra-Trees, AdaBoost, gradient boosting, XGBoost, LightGBM, "
     "voting and stacking. Practical: automated seed grading of 13,611 dry-bean grains with a reject option for uncertain "
     "grains, and a yield model of an on-farm maize nitrogen trial that turns into an economically optimal N rate."),
    ("s2", "2", "anomaly.html", "Anomaly Detection",
     "Point, contextual and collective anomalies: z-scores, robust MAD, IQR fences, climatology anomalies, stuck-sensor runs, "
     "CUSUM, Mahalanobis distance, LOF, Isolation Forest, One-Class SVM and detector ensembles. Practical: quality control of "
     "a weather-station feed built on 35 years of GKVK weather, and novelty detection for seed-lot purity."),
]

HOURS = [
    ("Hour 1", "Session 1 · Part A", "Ensemble learning: theory", "ensemble.html#theory",
     "Wisdom of crowds, bias and variance, bagging, random forest, boosting, stacking, evaluation, interpretation, decision support"),
    ("Hour 2", "Session 1 · Part B", "Ensemble learning: practical", "ensemble.html#nbs1-1",
     "Dry-bean seed grading with 10+ ensemble models; maize yield and nitrogen recommendation"),
    ("Hour 3", "Session 2 · Part A", "Anomaly detection: theory", "anomaly.html#theory",
     "Types of anomalies, statistical, contextual, collective, distance, density and isolation methods, evaluation, detector ensembles"),
    ("Hour 4", "Session 2 · Part B", "Anomaly detection: practical", "anomaly.html#nbs2-1",
     "Weather-station quality control with injected faults; real weather extremes; seed-lot novelty detection"),
    ("Close", "Quiz", "40-question quiz", "quiz.html", "20 questions per session, instant feedback with explanations"),
]


def build():
    cards, rows = [], []
    for name, n, page, title, desc in SESSIONS:
        try:
            nbs = importlib.import_module(f"{name}_content").NOTEBOOKS
        except Exception:
            nbs = {}
        cards.append(f'''<div class="card"><div class="kicker" style="color:#C0632B">Session {n} · 2 hours</div><h3>{html.escape(title)}</h3>
<p>{desc}</p><p style="flex:0"><a class="btn" href="{page}">Open Session {n} →</a></p>
<p style="flex:0;font-size:13px">1 h theory with interactive flowcharts · 1 h practical ({len(nbs)} notebook{"s" if len(nbs) != 1 else ""}) · runs in your browser</p></div>''')
        for k, s in nbs.items():
            rows.append(f'<tr><td>Session {n}</td><td>Notebook {k}: {html.escape(s["title"])}</td>'
                        f'<td><a href="{COLAB}{s["file"]}_STUDENT.ipynb" target="_blank" rel="noopener">participant</a> · '
                        f'<a href="{COLAB}{s["file"]}_INSTRUCTOR.ipynb" target="_blank" rel="noopener">with solutions</a></td></tr>')
    cards.append('''<div class="card"><div class="kicker" style="color:#C0632B">Close · 15 minutes</div><h3>Quiz</h3>
<p>40 multiple-choice questions, 20 per session: concepts from the theory and results from the practicals.
Each answer is marked at once and explained.</p><p style="flex:0"><a class="btn" href="quiz.html">Take the quiz →</a></p>
<p style="flex:0;font-size:13px">works offline once loaded · nothing is sent anywhere</p></div>''')
    plan = "".join(f'<tr><td style="white-space:nowrap"><b>{h}</b></td><td>{p}</td><td><a href="{link}">{html.escape(t)}</a></td><td>{d}</td></tr>'
                   for h, p, t, link, d in HOURS)
    side = (f'<nav id="side"><a class="brand" href="index.html"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha">'
            f'<b>Ensembles &amp; Anomalies<br><span>AIMLAR · 4 hours</span></b></a>'
            '<a class="nbh" href="#top">Overview</a><a href="#plan">The 4-hour plan</a><a href="#sessions">Sessions and quiz</a><a href="#ga">Graphical abstracts</a>'
            '<a href="#colab">All notebooks in Colab</a><a href="#how">How the pages work</a><a href="#data">About the data</a>'
            '<a href="#about">About Avyagraha</a><div class="grp">Sessions</div>'
            '<a href="ensemble.html">Session 1 · Ensemble learning</a><a href="anomaly.html">Session 2 · Anomaly detection</a>'
            '<a href="quiz.html">📝 Quiz</a>'
            f'<div class="grp">More</div><a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></nav>')
    body = f'''<header class="hero" id="top"><div class="wrap">
 <div class="hero-top"><a href="{S.SITE}" target="_blank" rel="noopener"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha" class="hero-logo"></a>
 <div><div class="kicker">{S.PROGRAMME}</div>
 <h1>{html.escape(S.TOPIC)}</h1></div>{PARTNER_LOGOS}</div>
 <p class="lead">Four hours in two sessions: one hour of theory and one hour of practical for <b>ensemble learning</b>, then the same for
 <b>anomaly detection</b>, closing with a quiz. Every method is explained in plain words with an interactive flowchart, and every
 result is computed on real agricultural data. All code runs directly in your browser, or in Google Colab.</p>
 <div class="person">{S.AUTHOR}<small>{S.ROLE}, {S.FIRM} · <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></small></div>
 <div class="cta"><a class="btn" href="ensemble.html">Session 1 · Ensemble learning</a><a class="btn" href="anomaly.html">Session 2 · Anomaly detection</a>
 <a class="btn ghost" href="#ga">Graphical abstracts</a><a class="btn ghost" href="quiz.html">📝 Quiz</a></div>
</div></header>
<div class="wrap">
<section class="part" id="plan"><div class="part-head"><span class="tag">Plan</span><h1>The 4-hour plan</h1></div>
<table class="plain wide"><thead><tr><th>When</th><th>Part</th><th>Topic</th><th>Contents</th></tr></thead><tbody>{plan}</tbody></table>
<div class="box key"><div class="box-title">The thread that joins the two sessions</div>
Ensembles answer <b>"what will happen?"</b> more reliably by combining many models; anomaly detection answers <b>"is this normal?"</b>,
so that wrong data and unusual events are caught before they reach a decision. Both end the same way: a recommendation a scientist or
extension officer can act on, with its uncertainty and its limits stated. The two meet at the end of Session 2, where several anomaly
detectors are combined into an ensemble.</div></section>
<section class="part" id="sessions"><div class="part-head"><span class="tag">Sessions</span><h1>Sessions and quiz</h1></div>
<div class="cards">{"".join(cards)}</div></section>
<section class="part" id="ga"><div class="part-head"><span class="tag">Graphics</span><h1>Graphical abstracts</h1></div>
<p>The whole course on one page, and one graphical abstract per session. Every number in them is computed in the practicals. Click an image to open
the full-size PNG (4800 × 2700, 16:9, ready for slides or print).</p>
{ga_figure("Ensemble_Anomaly_Roadmap.png", "Course roadmap: which ensemble or anomaly detector to use, how to validate it, how to turn it into a decision, and the pitfalls, with the results of the practicals.")}
<div class="ga-grid">{ga_figure("GA_Session1_Ensemble_Learning.png", "Session 1 · Ensemble learning: dry-bean seed grading with a reject option, and a maize N recommendation.", "ga-s")}
{ga_figure("GA_Session2_Anomaly_Detection.png", "Session 2 · Anomaly detection: weather-station quality control with injected faults, and seed-lot novelty detection.", "ga-s")}</div></section>
<section class="part" id="colab"><div class="part-head"><span class="tag">Colab</span><h1>All notebooks in Google Colab</h1></div>
<table class="plain wide"><thead><tr><th>Session</th><th>Notebook</th><th>Open in Colab</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p>The participant copy has the exercises blank; the copy with solutions has them filled in and all outputs saved. The notebooks read
their data from this course's GitHub repository, so nothing needs uploading.</p></section>
<section class="part" id="how"><div class="part-head"><span class="tag">Guide</span><h1>How the pages work</h1></div>
<div class="grid3">
<div class="box key"><div class="box-title">Theory with flowcharts</div>Each method is explained in plain words with an interactive flowchart: click a box to read about it, or press Next ▶ / Play to walk through the algorithm step by step.</div>
<div class="box stat"><div class="box-title">Run code in the browser</div>Press ▶ on any code cell: Python (pandas, scikit-learn, XGBoost, LightGBM) runs inside your browser through Pyodide. Edit the code and run it again. Nothing to install; the first start takes up to a minute.</div>
<div class="box try"><div class="box-title">Or use Google Colab</div>Every notebook opens in Colab with one click: the participant copy with exercises, or the copy with solutions.</div>
</div></section>
<section class="part" id="data"><div class="part-head"><span class="tag">Data</span><h1>About the data</h1></div>
<table class="plain wide"><thead><tr><th>Data</th><th>What it is</th><th>Used in</th></tr></thead><tbody>
<tr><td><b>Dry Bean</b></td><td>13,611 grains of 7 registered dry-bean varieties; 16 size and shape features measured from images. Koklu &amp; Ozkan (2020), <i>Computers and Electronics in Agriculture</i> 174: 105507; UCI Machine Learning Repository, CC BY 4.0.</td><td>Session 1 (classification), Session 2 (novelty detection)</td></tr>
<tr><td><b>Las Rosas maize N trial</b></td><td>3,443 yield-monitor points from an on-farm nitrogen trial (6 N rates, 4 landscape positions, 1999 and 2001), Córdoba, Argentina. Anselin, Bongiovanni &amp; Lowenberg-DeBoer (2004), <i>Am. J. Agric. Econ.</i> 86: 675–687; R package agridat.</td><td>Session 1 (regression, N recommendation)</td></tr>
<tr><td><b>GKVK daily weather</b></td><td>Bengaluru, 1991–2025: rainfall, Tmax, Tmin, RH, wind, sunshine, ET<sub>0</sub>. ECMWF ERA5 reanalysis via Open-Meteo, CC BY 4.0. Reanalysis, not observatory records; the sensor faults used to test the detectors are synthetic and documented.</td><td>Session 2 (quality control, real extremes)</td></tr>
</tbody></table></section>
<section class="part" id="about"><div class="part-head"><span class="tag">Avyagraha</span><h1>About Avyagraha</h1></div>
<div class="grid2"><div>
<p><strong>{S.FIRM}</strong> builds data-driven solutions for agriculture and research: AI/ML models, statistical analysis,
dashboards, decision-support systems and AI assistants, and runs hands-on training programmes for universities and research institutes.</p>
<p><a class="btn" href="{S.SITE}" target="_blank" rel="noopener">Visit www.aviqlabs.com</a></p></div>
<div class="box key"><div class="box-title">Contact</div><strong>{S.AUTHOR}</strong><br>{S.ROLE}<br>{S.FIRM}<br>
🌐 <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a><br>✉ avinashstat@aviqlabs.com</div></div>
</section>
</div>'''
    out = page_shell("Ensemble Learning and Anomaly Detection · AIMLAR · Avyagraha",
                     "Ensemble learning and anomaly detection for agricultural research and decision support: theory, interactive flowcharts, in-browser notebooks and a quiz.",
                     side, body)
    (DOCS / "index.html").write_text(out, encoding="utf-8")
    print("docs/index.html written")
