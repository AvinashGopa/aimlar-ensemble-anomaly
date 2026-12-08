/* Session 2 · Anomaly detection: interactive flowcharts for every method and workflow step. */
(function () {
  const N = (id, x, y, label, kind, detail, sub, w, h) => ({ id, x, y, label, kind, detail, sub, w, h });
  const E = (from, to, label, extra) => Object.assign({ from, to, label }, extra || {});
  const S = (on, text) => ({ on, text });
  const F = {};

  // ------------------------------------------------------------------ overall workflow (A1)
  F.ad_workflow = {
    title: "An anomaly-detection project, from question to decision", w: 960, h: 300,
    nodes: [
      N("q", 85, 70, "Decision question", "output", "Which errors or events matter, and what happens when one is found? Example: keep faulty weather values out of a heat advisory.", "what · why · who acts", 140),
      N("data", 245, 70, "Data & context", "data", "The records, plus what defines 'normal': season, site, variety, field, neighbouring stations.", "records + context", 140),
      N("rules", 405, 70, "Physical rules", "process", "Range and consistency checks first: they are cheap, explainable and almost never wrong (RH ≤ 100 %, Tmin ≤ Tmax).", "range · consistency", 140),
      N("setting", 565, 70, "Labels?", "decision", "Many labelled anomalies → supervised. Only normal examples → novelty detection. No labels → unsupervised.", "", 140, 64),
      N("det", 730, 70, "Detectors", "model", "Statistical (robust z, Mahalanobis, climatology z, CUSUM) and ML detectors (LOF, isolation forest, one-class SVM).", "statistics · ML", 150),
      N("val", 885, 70, "Validate", "warn", "Inject known synthetic faults, or ask experts to judge a sample of flags. Measure precision, recall, PR-AUC.", "injected faults", 130),
      N("thr", 885, 220, "Threshold by cost", "decision", "Choose the cut-off from the cost of a missed fault versus the cost of a false alarm, not from habit.", "", 140, 64),
      N("ens", 720, 220, "Combine", "process", "Normalise detector scores and combine them (average rank or robust z) for a safer ranking.", "ensemble"),
      N("act", 555, 220, "Flag → review → act", "output", "Auto-reject impossible values, send unusual ones to a reviewer, accept the rest with flags.", "QC tiers", 150),
      N("log", 385, 220, "Audit log", "data", "Keep the original value, the flag, the reason, who decided and when. Never silently delete.", "original kept", 140),
      N("mon", 210, 220, "Monitor", "process", "Track the alert rate and the share of confirmed errors; retune when the station, sensor or season changes.", "alert rate · drift", 140),
    ],
    edges: [E("q", "data"), E("data", "rules"), E("rules", "setting"), E("setting", "det"), E("det", "val"), E("val", "thr"),
      E("thr", "ens"), E("ens", "act"), E("act", "log"), E("log", "mon"), E("mon", "data", "feedback", { dashed: true, via: [[210, 150], [245, 150]] })],
    steps: [S(["q"], "Start from the <b>decision</b>: which anomalies matter and who acts on them."),
      S(["q", "data"], "Collect the data <b>and its context</b>: an anomaly is only defined against a normal."),
      S(["data", "rules"], "Run <b>physical and consistency rules</b> first: they remove the gross errors that would mask everything else."),
      S(["rules", "setting"], "Ask what labels you have: this decides <b>supervised, semi-supervised (novelty) or unsupervised</b>."),
      S(["setting", "det"], "Apply <b>statistical and ML detectors</b> suited to the anomaly type (point, contextual, collective)."),
      S(["det", "val"], "<b>Validate</b> with injected faults or expert review: precision, recall, PR-AUC."),
      S(["val", "thr"], "Set the <b>threshold from costs</b>: a missed fault versus a wasted review."),
      S(["thr", "ens"], "<b>Combine</b> detectors on a common scale for a ranking that does not depend on one method."),
      S(["ens", "act"], "Turn scores into <b>actions</b>: reject, review or accept with a flag."),
      S(["act", "log", "mon"], "Keep an <b>audit log</b> and <b>monitor</b> the alert rate; feed confirmed errors back into the rules.")],
  };

  // ------------------------------------------------------------------ A1 types
  F.anomaly_types = {
    title: "What kind of anomaly is it?", w: 940, h: 310,
    nodes: [
      N("obs", 80, 160, "Unusual observation", "data", "A value or a pattern that does not fit what we expect. First question: what is it unusual compared with?", "value · pattern", 140),
      N("q1", 255, 160, "Unusual on its own?", "decision", "Is the single value strange whatever the context (Tmax = 86 °C, rain = 999 mm)?", "", 150, 70),
      N("point", 460, 55, "Point anomaly", "output", "One value is far from all others. Examples: −99 code, typing error, a yield-monitor reading of 0 in mid-field.", "global outlier", 150),
      N("q2", 460, 160, "Unusual for its context?", "decision", "Normal in general, but strange for this season, place or crop stage (34 °C in August at GKVK).", "", 160, 74),
      N("ctx", 670, 160, "Contextual anomaly", "output", "Needs a context variable: day of year, location, variety. Examples: a winter heat spike, a sudden NDVI drop in a healthy crop.", "season · place", 150),
      N("coll", 670, 265, "Collective anomaly", "output", "Each value is normal; the group is not. Examples: a stuck sensor repeating one value, a pest outbreak building over weeks, a shift in level.", "runs · shifts", 150),
      N("why", 870, 160, "Error or event?", "warn", "Every type can be a data error (sensor, typing) or a real event (outbreak, extreme weather, fraud). Detection finds it; people decide which.", "", 120, 90),
    ],
    edges: [E("obs", "q1"), E("q1", "point", "yes", { via: [[255, 55]] }), E("q1", "q2", "no"), E("q2", "ctx", "yes"),
      E("q2", "coll", "no: a group", { via: [[460, 265]] }), E("point", "why", "", { via: [[870, 55]] }), E("ctx", "why"), E("coll", "why", "", { via: [[870, 265]] })],
    steps: [S(["obs"], "Something looks wrong. Before choosing a method, decide <b>what kind of unusual</b> it is."),
      S(["obs", "q1"], "Is the value strange <b>on its own</b>, whatever the context?"),
      S(["q1", "point"], "Yes → a <b>point anomaly</b>: simple statistics or rules find it."),
      S(["q1", "q2"], "No → is it strange <b>for its context</b> (season, place, crop stage)?"),
      S(["q2", "ctx"], "Yes → a <b>contextual anomaly</b>: compare with the normal for that context."),
      S(["q2", "coll"], "Only as a group → a <b>collective anomaly</b>: runs, trends, change-points."),
      S(["point", "ctx", "coll", "why"], "Any of them can be an <b>error or a real event</b>: detection flags, people decide.")],
  };

  // ------------------------------------------------------------------ A2 settings
  F.ad_settings = {
    title: "Supervised, semi-supervised or unsupervised?", w: 940, h: 310,
    nodes: [
      N("start", 80, 155, "What labels do you have?", "data", "Labels = records known to be normal or anomalous (confirmed faults, confirmed outbreaks, inspected claims).", "", 140, 62),
      N("q1", 260, 155, "Many labelled anomalies?", "decision", "Dozens to hundreds of confirmed anomalies of the kinds you expect to see again.", "", 160, 74),
      N("sup", 470, 50, "Supervised", "model", "Train a classifier (random forest, boosting) on normal vs anomalous. Use class weights; evaluate with PR-AUC. Only finds anomaly types it has seen.", "classifier", 150),
      N("q2", 470, 155, "Clean normal examples?", "decision", "Can you collect records you trust to be normal (a verified reference period, certified seed of each variety)?", "", 160, 74),
      N("semi", 690, 155, "Semi-supervised (novelty)", "model", "Learn 'normal' only; flag anything new. One-class SVM, LOF(novelty=True), elliptic envelope fitted to clean data.", "train on normal only", 160),
      N("unsup", 690, 265, "Unsupervised", "model", "No labels: assume anomalies are rare and different. Fit on all data; set a contamination share. Most QC work starts here.", "contamination", 160),
      N("val", 875, 155, "Validate anyway", "warn", "Every setting needs a check: injected faults, expert review of the top flags, or a small labelled audit sample.", "", 110, 80),
    ],
    edges: [E("start", "q1"), E("q1", "sup", "yes", { via: [[260, 50]] }), E("q1", "q2", "no"), E("q2", "semi", "yes"),
      E("q2", "unsup", "no", { via: [[470, 265]] }), E("sup", "val", "", { via: [[875, 50]] }), E("semi", "val"), E("unsup", "val", "", { via: [[875, 265]] })],
    steps: [S(["start"], "Start with an inventory of your <b>labels</b>: how many confirmed anomalies, how many trusted normals?"),
      S(["start", "q1"], "Plenty of labelled anomalies of the right kinds?"),
      S(["q1", "sup"], "Then it is a <b>classification</b> problem (rare class): supervised learning."),
      S(["q1", "q2"], "Usually not: anomalies are rare and new kinds keep appearing. Do you have <b>clean normal</b> data?"),
      S(["q2", "semi"], "Yes → <b>novelty detection</b>: learn normal, flag the new (Notebook 2, seed lots)."),
      S(["q2", "unsup"], "No → <b>unsupervised</b> outlier detection on contaminated data (Notebook 1, weather feed)."),
      S(["sup", "semi", "unsup", "val"], "Whatever the setting, <b>validate</b> the detector before trusting its flags.")],
  };

  // ------------------------------------------------------------------ A3 univariate
  F.robust_z = {
    title: "Univariate tests: z-score, robust z-score and IQR fences", w: 950, h: 300,
    nodes: [
      N("x", 80, 150, "One variable", "data", "All values of one variable, e.g. daily Tmax of a station or plot yields of a trial.", "x₁ … xₙ", 130),
      N("c", 250, 60, "Centre", "process", "Mean (z-score) or median (robust z, IQR). The median ignores a few wild values; the mean does not.", "mean or median"),
      N("s", 250, 150, "Spread", "process", "SD, or MAD × 1.4826, or the interquartile range Q3 − Q1. MAD = median |x − median|.", "SD · MAD · IQR"),
      N("mask", 250, 245, "Masking & swamping", "warn", "A few gross errors inflate mean and SD, hiding other outliers (masking); a tight spread flags good values (swamping).", "", 160),
      N("score", 470, 105, "Score each value", "process", "z = (x − x̄)/s; robust M = 0.6745 (x − median)/MAD; IQR: distance outside the quartiles.", "z · M · fences", 160),
      N("cut", 680, 105, "Cut-off", "decision", "|z| > 3, |M| > 3.5 (Iglewicz & Hoaglin), outside Q1 − 1.5 IQR … Q3 + 1.5 IQR (Tukey). Grubbs' test adds a formal p-value for one outlier at a time.", "", 140, 70),
      N("flag", 865, 60, "Flag", "output", "Values beyond the cut-off are flagged for review.", "", 120),
      N("ok", 865, 175, "Pass", "output", "Values inside are accepted for now (later tests may still flag them).", "", 120),
    ],
    edges: [E("x", "c"), E("x", "s"), E("c", "score"), E("s", "score"), E("s", "mask", "", { dashed: true }), E("score", "cut"),
      E("cut", "flag", "beyond", { via: [[680, 60]] }), E("cut", "ok", "inside", { via: [[680, 175]] })],
    steps: [S(["x"], "Take <b>one variable</b> at a time."),
      S(["x", "c", "s"], "Estimate its <b>centre</b> and <b>spread</b>: mean/SD or the robust median/MAD."),
      S(["s", "mask"], "Beware: a few gross errors inflate the SD and <b>mask</b> others. Robust statistics resist this."),
      S(["c", "s", "score"], "Score every value: z, the <b>modified z</b> M = 0.6745 (x − median)/MAD, or distance outside the quartiles."),
      S(["score", "cut"], "Compare with a <b>cut-off</b>: 3, 3.5 or 1.5 IQR."),
      S(["cut", "flag", "ok"], "Flag or pass. One cut-off for the whole year cannot see seasonal (contextual) anomalies.")],
  };

  F.mahalanobis = {
    title: "Multivariate outliers: robust Mahalanobis distance (MCD)", w: 950, h: 300,
    nodes: [
      N("X", 80, 150, "Several variables", "data", "Each record is a point in p dimensions, e.g. Tmax, Tmin, RH anomalies of one day, or 8 shape features of a grain.", "p variables", 130),
      N("mcd", 260, 70, "Robust centre & covariance", "model", "Minimum Covariance Determinant (MCD): find the h records (e.g. 75-90 %) whose covariance has the smallest determinant; use their mean and covariance.", "MCD · support_fraction", 170),
      N("cl", 260, 230, "Classical estimate", "warn", "The ordinary mean and covariance are pulled by the outliers themselves, so outliers look closer than they are.", "masking", 170),
      N("d", 490, 150, "Mahalanobis distance", "process", "d²(x) = (x − μ)ᵀ Σ⁻¹ (x − μ): distance measured in units of the data's own spread and correlation.", "d² = (x−μ)ᵀΣ⁻¹(x−μ)", 170),
      N("chi", 700, 150, "χ² cut-off", "decision", "For roughly normal data d² follows a χ² distribution with p degrees of freedom: flag d² > χ²ₚ(0.975) or (0.999).", "", 150, 74),
      N("flag", 880, 80, "Outlier", "output", "Far from the ellipse of normal records, even if no single variable is extreme.", "", 110),
      N("ok", 880, 220, "Inside the ellipse", "output", "Consistent with the joint pattern of the normal records.", "", 110),
    ],
    edges: [E("X", "mcd"), E("X", "cl", "", { dashed: true }), E("mcd", "d"), E("d", "chi"), E("chi", "flag", "beyond", { via: [[700, 80]] }), E("chi", "ok", "inside", { via: [[700, 220]] })],
    steps: [S(["X"], "Look at <b>several variables together</b>: some faults are only visible in combination."),
      S(["X", "cl"], "The classical mean and covariance are <b>contaminated</b> by the outliers: masking again."),
      S(["X", "mcd"], "<b>MCD</b> uses the most concentrated subset of records: a robust centre and covariance (sklearn EllipticEnvelope)."),
      S(["mcd", "d"], "Measure the <b>Mahalanobis distance</b>: correlation-aware distance from the robust centre."),
      S(["d", "chi"], "Compare d² with a <b>χ² quantile</b> with p degrees of freedom."),
      S(["chi", "flag", "ok"], "Points outside the robust ellipse are flagged, even when every single variable looks ordinary.")],
  };

  // ------------------------------------------------------------------ A4 contextual
  F.contextual = {
    title: "Contextual anomalies: compare with the normal for this time of year", w: 950, h: 300,
    nodes: [
      N("series", 80, 150, "Daily series", "data", "Several years of one variable with a strong seasonal cycle (Tmax, NDVI, prices).", "years × days", 130),
      N("ctx", 250, 70, "Context variable", "process", "Day of year (or week, crop stage, location). Values are compared only within the same context.", "day of year"),
      N("clim", 440, 70, "Robust climatology", "model", "For each day of the year: median and 1.4826 × MAD of all values within ±15 days in all years.", "median · MAD per day", 160),
      N("dec", 440, 230, "Or: decompose", "process", "Alternative: seasonal decomposition (trend + season + residual, e.g. STL) or a rolling window; then test the residual.", "residuals", 160),
      N("z", 640, 150, "Contextual z", "process", "z = (x − seasonal median) / seasonal robust SD. A 32 °C day is z ≈ 0 in April, z > 4 in August.", "z per day", 140),
      N("cut", 800, 150, "|z| > 3.5?", "decision", "Same cut-off logic as before, but now against the right normal.", "", 120, 66),
      N("out", 880, 260, "Flag for review", "output", "Unusual for the season: an error or a real extreme. Check other variables and neighbours.", "", 120),
    ],
    edges: [E("series", "ctx"), E("ctx", "clim"), E("series", "dec", "", { via: [[80, 230]] }), E("clim", "z"), E("dec", "z", "", { dashed: true }), E("z", "cut"), E("cut", "out", "yes", { via: [[880, 150]] })],
    steps: [S(["series"], "Start from a series with a <b>seasonal cycle</b>."),
      S(["series", "ctx"], "Choose the <b>context</b>: here the day of the year."),
      S(["ctx", "clim"], "Build a <b>robust climatology</b>: median and MAD of nearby calendar days in all years."),
      S(["series", "dec"], "An alternative is to <b>decompose</b> the series or use rolling windows, and test the residual."),
      S(["clim", "z"], "Standardise each value against <b>its own season</b>: the contextual z."),
      S(["z", "cut", "out"], "Flag |z| > 3.5. In Notebook 1 this lifts PR-AUC far above any whole-year threshold.")],
  };

  // ------------------------------------------------------------------ A5 collective
  F.cusum = {
    title: "Collective anomalies: stuck runs and change-points (CUSUM)", w: 950, h: 300,
    nodes: [
      N("s", 80, 150, "Ordered series", "data", "Values in time (or space) order: daily readings, annual means, yields along a transect.", "x₁ … xₙ", 130),
      N("run", 270, 60, "Run length", "process", "Count identical consecutive values. Compare with the longest run seen in trusted data.", "stuck sensor test"),
      N("runcut", 470, 60, "Run ≥ limit?", "decision", "At GKVK, Tmax never repeated a value for more than a few days in 25 years: 5 identical days is suspicious.", "", 130, 66),
      N("dev", 270, 230, "Deviations", "process", "Subtract a reference level: the long-term mean or a target value k.", "xᵢ − μ"),
      N("cs", 470, 230, "Cumulative sum", "model", "Sₜ = Σᵢ≤ₜ (xᵢ − μ). A level shift turns the CUSUM into a 'V' (or Λ) with the change at its tip.", "CUSUM", 150),
      N("cp", 680, 230, "Change-point test", "decision", "Locate max |Sₜ|; test it, e.g. Pettitt's test, or monitor with a CUSUM chart and a decision limit h.", "", 150, 74),
      N("stuck", 680, 60, "Stuck sensor", "warn", "Flag the whole run: each value looks normal, the run does not.", "review the run", 150),
      N("why", 870, 150, "Explain the shift", "output", "Sensor change, relocation, new management, real climate change? Homogenise or report; never just delete.", "", 130, 80),
    ],
    edges: [E("s", "run"), E("run", "runcut"), E("runcut", "stuck", "yes"), E("s", "dev"), E("dev", "cs"), E("cs", "cp"), E("cp", "why", "", { via: [[870, 230]] }), E("stuck", "why", "", { dashed: true, via: [[870, 60]] })],
    steps: [S(["s"], "Collective anomalies need <b>ordered</b> data."),
      S(["s", "run"], "<b>Stuck sensor</b>: count runs of identical values."),
      S(["run", "runcut", "stuck"], "A run longer than anything seen in trusted data flags the <b>whole run</b>."),
      S(["s", "dev"], "<b>Level shift</b>: take deviations from a reference mean."),
      S(["dev", "cs"], "Add them up: the <b>CUSUM</b>. A shift shows as a V with the change at its tip."),
      S(["cs", "cp"], "Locate and test the change-point (Pettitt's test; or a CUSUM control chart)."),
      S(["cp", "stuck", "why"], "Then <b>explain</b> it. A shift can be real (climate, management) or an artefact (new sensor).")],
  };

  // ------------------------------------------------------------------ A6 distance & density
  F.lof = {
    title: "Distance and density: k-NN distance and the local outlier factor", w: 950, h: 300,
    nodes: [
      N("X", 80, 150, "Scaled records", "data", "Standardise first: distance mixes all variables, so °C must not dominate %.", "standardised", 130),
      N("knn", 260, 150, "k nearest neighbours", "process", "For each record find its k closest records (Euclidean distance).", "k = 10 … 50"),
      N("kd", 460, 60, "k-NN distance", "model", "Score = distance to the k-th neighbour. Simple and global: far from everyone = outlier.", "global density", 150),
      N("lrd", 460, 230, "Local density", "process", "Local reachability density: 1 / average reachability distance to the k neighbours.", "lrd(x)", 150),
      N("lof", 670, 230, "LOF", "model", "LOF(x) = average lrd of the neighbours / lrd(x). ≈ 1: as dense as its neighbours; ≫ 1: much sparser than its neighbourhood.", "ratio of densities", 150),
      N("why", 870, 262, "Why local?", "warn", "Clusters differ in density (seven bean varieties, seasons). A point in a gap between dense clusters is anomalous locally, even if not far globally.", "", 150, 66),
      N("out", 870, 140, "Rank & flag", "output", "Rank by score; flag the top share or LOF > 1.5-2. sklearn: LocalOutlierFactor(novelty=True) to score new records.", "", 130, 80),
    ],
    edges: [E("X", "knn"), E("knn", "kd"), E("knn", "lrd"), E("lrd", "lof"), E("kd", "out", "", { via: [[870, 60]] }), E("lof", "out"), E("why", "lof", "", { dashed: true })],
    steps: [S(["X"], "<b>Scale</b> the variables: distance-based methods need comparable units."),
      S(["X", "knn"], "Find each record's <b>k nearest neighbours</b>."),
      S(["knn", "kd"], "<b>k-NN distance</b>: far from its neighbours = outlier (a global view)."),
      S(["knn", "lrd"], "LOF first estimates each record's <b>local density</b>."),
      S(["lrd", "lof"], "Then compares it with the density of its neighbours: the <b>local outlier factor</b>."),
      S(["why", "lof"], "Local matters when groups differ in density: in Notebook 2, LOF finds a variety hidden between others."),
      S(["kd", "lof", "out"], "Rank and flag. Choose k with validation (Exercise 2).")],
  };

  // ------------------------------------------------------------------ A7 isolation forest
  F.iforest = {
    title: "Isolation forest: anomalies are few and different, so they are easy to isolate", w: 950, h: 300,
    nodes: [
      N("X", 80, 150, "Records", "data", "Any numeric records; no scaling needed (splits are per variable).", "n × p", 120),
      N("sub", 240, 150, "Subsample ψ", "process", "Each tree sees a random subsample, typically ψ = 256 records.", "max_samples = 256"),
      N("split", 420, 70, "Random split", "process", "Pick a random variable and a random cut between its minimum and maximum in the current node.", "random variable · cut"),
      N("rep", 420, 230, "Repeat until isolated", "process", "Keep splitting until every record sits alone (or a depth limit). h(x) = number of splits needed to isolate x.", "path length h(x)", 160),
      N("trees", 610, 150, "Many trees", "model", "Build t trees (e.g. 100-200) and average: E[h(x)].", "n_estimators", 130),
      N("score", 790, 150, "Score s(x)", "process", "s(x) = 2^(−E[h(x)] / c(ψ)), c(n) = 2H(n−1) − 2(n−1)/n, H(i) ≈ ln i + 0.5772. s → 1: anomaly; s ≈ 0.5: ordinary.", "s = 2^(−E[h]/c)", 150, 70),
      N("flag", 790, 260, "Flag top share", "output", "Flag the records with the highest scores (contamination share, or a validated cut-off).", "", 150),
    ],
    edges: [E("X", "sub"), E("sub", "split", "", { via: [[240, 70]] }), E("split", "rep"), E("rep", "split", "", { dashed: true, via: [[530, 230], [530, 70]] }), E("rep", "trees", "", { via: [[420, 285], [610, 285]] }), E("trees", "score"), E("score", "flag")],
    steps: [S(["X"], "No distances, no densities: the isolation forest just <b>cuts the data at random</b>."),
      S(["X", "sub"], "Each tree takes a small <b>random subsample</b> (256 records)."),
      S(["sub", "split"], "Choose a random variable and a <b>random cut</b>."),
      S(["split", "rep"], "Repeat until each record is alone. An outlier is isolated after <b>few</b> cuts; a normal point needs many."),
      S(["rep", "trees"], "Average the path length over <b>many trees</b>."),
      S(["trees", "score"], "Normalise by c(ψ), the average path length of an unsuccessful search in a binary tree: <b>s(x) = 2^(−E[h]/c)</b>."),
      S(["score", "flag"], "Flag the highest scores. Fast and scalable; weaker when anomalies hide between clusters (Notebooks 1 and 2).")],
  };

  // ------------------------------------------------------------------ A8 one-class SVM and autoencoder
  F.ocsvm = {
    title: "One-class SVM: a boundary around the normal data", w: 950, h: 300,
    nodes: [
      N("X", 80, 150, "Normal records", "data", "Mostly or only normal records (novelty setting), standardised.", "scaled", 130),
      N("k", 260, 150, "RBF kernel", "process", "k(x, x′) = exp(−γ‖x − x′‖²) lets the boundary bend around curved clouds of points.", "gamma γ"),
      N("fit", 450, 150, "Separate from the origin", "model", "In the kernel space, find the boundary that keeps most points inside with the largest margin (Schölkopf et al. 2001).", "support vectors", 160),
      N("nu", 450, 260, "ν (nu)", "decision", "Upper bound on the share of training points left outside, lower bound on the share of support vectors (e.g. 0.01-0.05).", "", 120, 66),
      N("f", 660, 150, "Decision function", "process", "f(x) = Σ αᵢ k(xᵢ, x) − ρ: positive inside the boundary, negative outside.", "f(x)", 150),
      N("out", 860, 90, "Outside → flag", "output", "Records with f(x) < 0 are novel.", "", 130),
      N("warn", 860, 230, "Cost", "warn", "Training time grows roughly with n² (subsample to a few thousand); results depend strongly on γ and scaling.", "", 130, 74),
    ],
    edges: [E("X", "k"), E("k", "fit"), E("nu", "fit"), E("fit", "f"), E("f", "out", "", { via: [[760, 90]] }), E("f", "warn", "", { dashed: true, via: [[760, 230]] })],
    steps: [S(["X"], "Train on <b>normal</b> records only, standardised."),
      S(["X", "k"], "The <b>RBF kernel</b> lets the boundary follow curved shapes."),
      S(["k", "fit", "nu"], "Fit the boundary; <b>ν</b> sets roughly what share of training points may fall outside."),
      S(["fit", "f"], "The <b>decision function</b> is positive inside, negative outside."),
      S(["f", "out", "warn"], "Flag f(x) &lt; 0. Mind the cost: subsample large data and tune γ with validation.")],
  };

  F.autoencoder = {
    title: "Autoencoder: anomalies are hard to reconstruct (explained, not run here)", w: 950, h: 300,
    nodes: [
      N("x", 80, 150, "Input x", "data", "A record, an image patch, a day of sensor curves, a field's NDVI time series.", "many variables", 130),
      N("enc", 260, 150, "Encoder", "model", "A neural network compresses x into a few numbers (the bottleneck).", "x → z"),
      N("z", 430, 150, "Bottleneck z", "process", "Too small to copy x: the network must learn the typical patterns of normal data.", "few units", 130),
      N("dec", 600, 150, "Decoder", "model", "Rebuilds x̂ from z.", "z → x̂"),
      N("err", 780, 150, "Reconstruction error", "process", "e(x) = ‖x − x̂‖². Normal records are rebuilt well; unusual ones badly.", "‖x − x̂‖²", 150),
      N("thr", 780, 265, "Threshold", "decision", "Set from the errors of clean validation data (e.g. their 99th percentile).", "", 150, 62),
      N("note", 430, 260, "When to use", "warn", "Large data with complex structure (images, spectra, long sensor sequences). Needs PyTorch/TensorFlow and much tuning: not for 10 years of one station.", "", 190, 70),
    ],
    edges: [E("x", "enc"), E("enc", "z"), E("z", "dec"), E("dec", "err"), E("x", "err", "compare", { dashed: true, via: [[80, 60], [780, 60]] }), E("err", "thr"), E("z", "note", "", { dashed: true })],
    steps: [S(["x"], "Feed a record into the network."),
      S(["x", "enc", "z"], "The <b>encoder</b> squeezes it through a narrow bottleneck."),
      S(["z", "dec"], "The <b>decoder</b> rebuilds it from the bottleneck."),
      S(["x", "dec", "err"], "Compare input and output: the <b>reconstruction error</b> is the anomaly score."),
      S(["err", "thr"], "Set the <b>threshold</b> on clean validation data."),
      S(["note"], "Powerful for images and long sequences; heavy for small tabular data. Here it is explained, not run.")],
  };

  // ------------------------------------------------------------------ A9 evaluation
  F.ad_evaluation = {
    title: "Evaluating a detector when anomalies are rare", w: 950, h: 310,
    nodes: [
      N("lab", 85, 155, "Where do labels come from?", "decision", "Real confirmed faults are rare and incomplete. Options: injected synthetic faults, expert review of a sample, a labelled audit.", "", 150, 80),
      N("inj", 280, 65, "Injected faults", "process", "Insert known faults (spikes, runs, codes) into good data; the key tells which are wrong.", "synthetic, documented"),
      N("exp", 280, 245, "Expert review", "process", "Experts judge the top-k flags plus a random sample of unflagged records (to estimate misses).", "top-k + random"),
      N("scores", 480, 155, "Scores & ranking", "model", "Run each detector; higher score = more anomalous.", "", 140),
      N("rank", 680, 65, "Ranking metrics", "output", "PR-AUC (average precision; baseline = share of anomalies), ROC-AUC (flattered by many easy normals), precision@k.", "PR-AUC · precision@k", 160, 64),
      N("thr", 680, 245, "At a threshold", "output", "Precision = TP/(TP+FP), recall = TP/(TP+FN), F1. Accuracy is useless: when anomalies are rare, 'everything is normal' is almost always right.", "precision · recall", 160, 64),
      N("cost", 875, 155, "Cost of errors", "warn", "A missed fault (bad advisory, wrong paper) versus a false alarm (staff time, alert fatigue): the costs set the threshold.", "", 120, 90),
    ],
    edges: [E("lab", "inj", "", { via: [[85, 65]] }), E("lab", "exp", "", { via: [[85, 245]] }), E("inj", "scores"), E("exp", "scores"), E("scores", "rank"), E("scores", "thr"), E("rank", "cost"), E("thr", "cost")],
    steps: [S(["lab"], "No evaluation without some kind of <b>label</b>."),
      S(["lab", "inj"], "<b>Inject</b> documented synthetic faults into good data (Notebook 1)."),
      S(["lab", "exp"], "Or let <b>experts</b> review the top flags and a random sample."),
      S(["inj", "exp", "scores"], "Score every record with every detector."),
      S(["scores", "rank"], "Compare <b>rankings</b> with PR-AUC and precision@k, not just ROC-AUC."),
      S(["scores", "thr"], "At a chosen threshold report <b>precision and recall</b>, never accuracy."),
      S(["rank", "thr", "cost"], "Choose the operating point from the <b>costs</b> of misses and false alarms.")],
  };

  // ------------------------------------------------------------------ A10 ensemble and decision support
  F.detector_ensemble = {
    title: "An ensemble of detectors: normalise, then combine", w: 950, h: 300,
    nodes: [
      N("X", 80, 150, "Same records", "data", "All detectors score the same records.", "", 120),
      N("d1", 250, 45, "Isolation forest", "model", "Path-length score.", "", 140),
      N("d2", 250, 115, "LOF", "model", "Density-ratio score.", "", 140),
      N("d3", 250, 185, "Elliptic envelope", "model", "Robust Mahalanobis distance.", "", 140),
      N("d4", 250, 255, "One-class SVM", "model", "Negative decision function.", "", 140),
      N("norm", 470, 150, "Put on one scale", "process", "Scores have different units. Convert each to ranks (0-1) or to a robust z: (s − median)/(1.4826 MAD).", "rank or robust z", 160),
      N("comb", 680, 150, "Combine", "process", "Average (robust, the usual choice), maximum (catches what any one detector sees, but more false alarms) or a weighted average.", "mean · max", 150),
      N("out", 870, 150, "Ensemble score", "output", "Rarely the single best, almost never the worst: safe when you cannot know in advance which detector suits your data.", "", 130, 90),
    ],
    edges: [E("X", "d1", "", { via: [[160, 45]] }), E("X", "d2", "", { via: [[160, 115]] }), E("X", "d3", "", { via: [[160, 185]] }), E("X", "d4", "", { via: [[160, 255]] }),
      E("d1", "norm"), E("d2", "norm"), E("d3", "norm"), E("d4", "norm"), E("norm", "comb"), E("comb", "out")],
    steps: [S(["X"], "Several detectors look at the <b>same records</b>."),
      S(["X", "d1", "d2", "d3", "d4"], "Each produces its own score, on its own scale, with its own blind spots."),
      S(["d1", "d2", "d3", "d4", "norm"], "Put the scores on a <b>common scale</b>: ranks or robust z."),
      S(["norm", "comb"], "Combine them: <b>average</b> (usual) or <b>maximum</b>."),
      S(["comb", "out"], "The ensemble trades a little peak performance for <b>robustness</b>.")],
  };

  F.qc_pipeline = {
    title: "Anomaly detection for decision support: flag → review → action", w: 960, h: 300,
    nodes: [
      N("in", 80, 150, "New record", "data", "A day of station data, a yield-monitor file, a batch of insurance claims, a seed sample.", "", 120),
      N("rule", 240, 150, "Rules", "process", "Physically impossible or contradictory?", "", 120),
      N("rej", 240, 260, "Auto-reject", "warn", "Set to missing; keep the original and the reason in the audit log.", "", 130),
      N("det", 410, 150, "Detectors", "model", "Contextual z, run tests, ML ensemble.", "", 130),
      N("tier", 580, 150, "How unusual?", "decision", "Very unusual or multi-detector agreement → review; mildly unusual → accept with a flag.", "", 140, 70),
      N("rev", 760, 60, "Human review", "output", "A named person checks logbooks, neighbours, field notes, photos. Decides: error, real event, unsure.", "", 140),
      N("acc", 760, 245, "Accept + flag", "output", "Used as is, the flag travels with the value so users can exclude it if they wish.", "", 140),
      N("act", 905, 150, "Action", "output", "Correct, remove, or keep and act (e.g. a pest alert). Count alerts: too many → alert fatigue.", "", 100, 100),
    ],
    edges: [E("in", "rule"), E("rule", "rej", "fails"), E("rule", "det", "passes"), E("det", "tier"), E("tier", "rev", "high", { via: [[580, 60]] }), E("tier", "acc", "medium", { via: [[580, 245]] }), E("rev", "act"), E("acc", "act", "", { dashed: true })],
    steps: [S(["in"], "A new record arrives."),
      S(["in", "rule", "rej"], "Impossible values are <b>auto-rejected</b>: but the original is kept in the log."),
      S(["rule", "det"], "Everything else is scored by the <b>detectors</b>."),
      S(["det", "tier"], "Scores become <b>tiers</b>: review or accept with a flag."),
      S(["tier", "rev"], "High tier → a <b>person</b> decides. A flag is a question, not a verdict: flag ≠ delete."),
      S(["tier", "acc"], "Medium tier → <b>accepted, flag kept</b>."),
      S(["rev", "acc", "act"], "Act and document. Keep the review list short enough to be read: <b>alert fatigue</b> kills QC systems.")],
  };

  // ------------------------------------------------------------------ Notebook flows
  F.fault_injection = {
    title: "Validating a detector with injected (synthetic) faults", w: 950, h: 290,
    nodes: [
      N("good", 85, 145, "Good data", "data", "A record believed to be clean: here ERA5 for GKVK, 2016-2025.", "ERA5 2016-2025", 130),
      N("inj", 270, 145, "Inject faults", "process", "With a fixed random seed: spikes, stuck runs, a °F spell, −99 codes, swapped columns, impossible rain and RH.", "s2_make_data.py", 150),
      N("feed", 460, 60, "Faulty feed", "data", "What the detectors see: s2_aws_feed.csv.", "no labels", 130),
      N("key", 460, 230, "Answer key", "output", "Every injected fault with its original value: s2_fault_key.csv. Hidden from the detectors.", "date · variable · type", 150),
      N("det", 650, 60, "Run detectors", "model", "Rules, robust and contextual z, run test, LOF, isolation forest, MCD, one-class SVM, ensembles.", "", 140),
      N("score", 650, 230, "Score them", "process", "Compare the flags with the key: precision, recall, PR-AUC, precision@k.", "", 140),
      N("lim", 860, 145, "Limitation", "warn", "Detectors are only as well tested as the injected faults are realistic. Mix in real confirmed errors when you have them.", "", 140, 84),
    ],
    edges: [E("good", "inj"), E("inj", "feed", "", { via: [[270, 60]] }), E("inj", "key", "", { via: [[270, 230]] }), E("feed", "det"), E("det", "score"), E("key", "score"), E("score", "lim", "", { via: [[860, 230]] })],
    steps: [S(["good"], "Start from data you trust."),
      S(["good", "inj"], "<b>Inject</b> faults of known type, place and size (fixed seed: reproducible)."),
      S(["inj", "feed", "key"], "Keep two files: the <b>faulty feed</b> and the <b>answer key</b>."),
      S(["feed", "det"], "Detectors see only the feed."),
      S(["det", "key", "score"], "The key turns flags into <b>precision and recall</b>."),
      S(["score", "lim"], "The result is only as good as the realism of the injected faults.")],
  };

  F.climatology_z = {
    title: "A robust day-of-year climatology and the contextual z-score", w: 950, h: 290,
    nodes: [
      N("day", 85, 145, "One day, e.g. 10 Aug 2019", "data", "The value to judge: Tmax on that day.", "x", 140),
      N("win", 270, 60, "Window ±15 days", "process", "All values from 26 July to 25 August in all ten years: about 300 values.", "10 years × 31 days"),
      N("med", 460, 60, "Median", "process", "The typical Tmax for that time of year; unaffected by a few faulty values.", "seasonal centre"),
      N("mad", 460, 230, "1.4826 × MAD", "process", "Median absolute deviation, scaled to match an SD for normal data.", "seasonal spread"),
      N("z", 650, 145, "z = (x − median) / (1.4826 MAD)", "model", "How many robust SDs the value is from the normal for its season.", "contextual z", 170, 64),
      N("cut", 860, 145, "|z| > 3.5?", "decision", "Flag for review if yes. In Notebook 1 the cut-off 3.5 is used; Exercise 1 tries others.", "", 120, 66),
    ],
    edges: [E("day", "win", "", { via: [[85, 60]] }), E("win", "med"), E("win", "mad", "", { via: [[270, 230]] }), E("med", "z"), E("mad", "z"), E("day", "z", "x", { dashed: true }), E("z", "cut")],
    steps: [S(["day"], "Take one day's value."),
      S(["day", "win"], "Collect the <b>same time of year</b> from all years (±15 days)."),
      S(["win", "med", "mad"], "Their <b>median</b> and <b>MAD</b> describe the normal for that season, robustly."),
      S(["med", "mad", "day", "z"], "Standardise the day's value: the <b>contextual z</b>."),
      S(["z", "cut"], "Flag |z| &gt; 3.5 for review.")],
  };

  F.qc_actions = {
    title: "Turning detector flags into QC actions (Notebook 1)", w: 950, h: 310,
    nodes: [
      N("day", 80, 165, "A day in the feed", "data", "All variables of one day plus their flags.", "", 120),
      N("r", 240, 165, "Breaks a rule?", "decision", "Outside the plausible range, or Tmin > Tmax.", "", 130, 66),
      N("rej", 240, 275, "AUTO-REJECT", "warn", "Missing in the clean file; original kept in the log.", "", 140),
      N("s", 420, 165, "Stuck, |z| ≥ 4 or ensemble top 2 %?", "decision", "Any strong signal sends the day to a person.", "", 170, 80),
      N("rev", 420, 48, "REVIEW", "output", "A named reviewer checks it (neighbour station, logbook) within a set time.", "", 140),
      N("w", 620, 165, "3 ≤ |z| < 4?", "decision", "A mild signal: worth noting, not worth a person's time.", "", 130, 66),
      N("note", 620, 275, "ACCEPT, KEEP FLAG", "output", "Used, with the flag attached.", "", 150),
      N("acc", 820, 165, "ACCEPT", "output", "No flag: used as is.", "", 120),
    ],
    edges: [E("day", "r"), E("r", "rej", "yes"), E("r", "s", "no"), E("s", "rev", "yes"), E("s", "w", "no"), E("w", "note", "yes"), E("w", "acc", "no")],
    steps: [S(["day"], "Every day goes through the same chain."),
      S(["day", "r", "rej"], "Rule failures are <b>rejected automatically</b> (100 % precision in Notebook 1)."),
      S(["r", "s", "rev"], "Strong statistical signals go to <b>review</b>."),
      S(["s", "w", "note"], "Mild signals are <b>accepted with a flag</b>."),
      S(["w", "acc"], "The rest is <b>accepted</b>. Count each tier per year: that is the workload.")],
  };

  F.novelty_lab = {
    title: "Novelty detection: train on known varieties, flag the unknown", w: 950, h: 290,
    nodes: [
      N("lib", 85, 145, "Reference grains", "data", "Grains of the six regular varieties (all but the held-out one), measured from images.", "6 known varieties", 140),
      N("split", 265, 145, "Split 60/20/20", "process", "Training (fit), calibration (thresholds), test (honest check). Stratified by variety.", "train · cal · test"),
      N("fit", 450, 60, "Fit detectors", "model", "Isolation forest, LOF (novelty=True), elliptic envelope, one-class SVM: on known grains only.", "normal only", 150),
      N("thr", 450, 230, "Set thresholds", "decision", "From the calibration grains: the 99th or 95th percentile of their scores = 1 % or 5 % false alarms.", "", 150, 74),
      N("lot", 650, 145, "Test lot + 5 % foreign", "data", "Held-out test grains of known varieties plus grains of the unseen variety.", "unseen variety", 150),
      N("eval", 860, 70, "Catch rate", "output", "Share of foreign grains flagged at 1 % and 5 % false alarms; ROC-AUC, PR-AUC.", "", 130),
      N("dec", 860, 225, "Lab decision", "warn", "Flagged grains go to an analyst (visual or DNA check); the detector prioritises, it does not reject lots.", "", 140, 84),
    ],
    edges: [E("lib", "split"), E("split", "fit", "", { via: [[265, 60]] }), E("split", "thr", "", { via: [[265, 230]] }), E("fit", "lot"), E("thr", "lot", "", { via: [[650, 230]] }), E("lot", "eval", "", { via: [[760, 70]] }), E("eval", "dec")],
    steps: [S(["lib"], "Start from the lab's <b>reference grains</b> of known varieties."),
      S(["lib", "split"], "Split them: training, calibration and test."),
      S(["split", "fit"], "Fit detectors on <b>known grains only</b>: no foreign grain is ever seen."),
      S(["split", "thr"], "Set alarm <b>thresholds</b> from the calibration grains (1 % or 5 % false alarms)."),
      S(["fit", "thr", "lot"], "Score a test lot that contains 5 % <b>foreign</b> grains."),
      S(["lot", "eval", "dec"], "Report the <b>catch rate</b> at each false-alarm setting and turn it into a lab decision.")],
  };

  window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS || {}, F);
})();
