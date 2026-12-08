"""Session 2 · build the synthetic 'automatic weather station feed' used in Notebook 1.

    python scripts/s2_make_data.py

Takes the real GKVK daily ERA5 series (data/gkvk_weather_1991_2025.csv), keeps the last ten years (2016-2025)
as the station feed, and injects clearly documented SYNTHETIC faults with a fixed random seed. Writes
  data/s2_aws_feed.csv    the feed as a quality-control officer would receive it (faults included)
  data/s2_fault_key.csv   one row per injected fault: Date, variable, fault_type, original_value, recorded_value, run_id
The original values are NOT changed anywhere else: every fault is listed in the key, so detectors can be scored.

Why synthetic faults? Real weather records almost never come with a list of their errors. Injecting known faults
into otherwise good data is the standard way to measure how many faults a detector finds (recall) and how many of
its alarms are real (precision).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026

FAULT_TYPES = {
    "tmax_spike": "single-day error of 4.5-9 °C in Tmax (value stays inside the normal annual range)",
    "tmin_spike": "single-day error of 3.5-7 °C in Tmin (value stays inside the normal annual range)",
    "rh_dip": "single-day drop of 30-45 points in RH on a humid day (sensor drying / drift)",
    "stuck_tmax": "Tmax sensor stuck: the same value repeated for 7-12 days",
    "stuck_rh": "RH sensor stuck: the same value repeated for 6-10 days",
    "fahrenheit": "logger reprogrammed: Tmax and Tmin recorded in °F for 9 days",
    "dropout_-99": "missing value written as the code -99",
    "swap_tmin_tmax": "Tmin and Tmax written in each other's columns",
    "rain_absurd": "impossible daily rainfall (typing / transmission error)",
    "rh_over_100": "relative humidity above 100 %",
}


def main():
    rng = np.random.default_rng(SEED)
    full = pd.read_csv(ROOT / "data" / "gkvk_weather_1991_2025.csv", parse_dates=["Date"]).set_index("Date")
    feed = full.loc["2016-01-01":"2025-12-31"].copy()
    orig = feed.copy()
    n = len(feed)
    used = {c: set() for c in feed.columns}      # (variable -> day positions already faulty)
    rows = []

    def free(var, pos):
        return pos not in used[var]

    def record(pos, var, ftype, value, run_id=""):
        used[var].add(pos)
        rows.append({"Date": feed.index[pos].date().isoformat(), "variable": var, "fault_type": ftype,
                     "original_value": orig.iloc[pos][var], "recorded_value": value, "run_id": run_id})
        feed.iloc[pos, feed.columns.get_loc(var)] = value

    def pick_days(k, var, block=None):
        """k distinct random days on which every variable in `block` is still fault-free."""
        out = []
        while len(out) < k:
            p = int(rng.integers(1, n - 1))
            if p not in out and all(free(v, p) for v in (block or [var])):
                out.append(p)
        return out

    # 1. collective faults first (they need long free stretches): stuck sensors and the °F spell
    def stuck(var, ftype, lengths, tag):
        for j, L in enumerate(lengths):
            while True:
                s = int(rng.integers(5, n - L - 5))
                if all(free(var, q) for q in range(s - 2, s + L + 2)):
                    break
            val = feed.iloc[s][var]
            used[var].add(s)                      # first day is a genuine value; days 2..L repeat it
            for q in range(s + 1, s + L):
                record(q, var, ftype, val, f"{tag}{j + 1}")

    stuck("Tmax_C", "stuck_tmax", [7, 9, 12], "T")
    stuck("RH_pct", "stuck_rh", [6, 8, 10], "H")
    while True:
        s = int(rng.integers(5, n - 15))
        if all(free(v, q) for v in ("Tmax_C", "Tmin_C") for q in range(s - 2, s + 11)):
            break
    for q in range(s, s + 9):
        for var in ("Tmax_C", "Tmin_C"):
            record(q, var, "fahrenheit", round(orig.iloc[q][var] * 9 / 5 + 32, 1), "F1")

    # 2. point faults
    for p in pick_days(30, "Tmax_C"):
        t, tmin = orig.iloc[p]["Tmax_C"], orig.iloc[p]["Tmin_C"]
        d = rng.uniform(4.5, 9.0) * rng.choice([-1, 1])
        if t + d < tmin + 1.5 or t + d < 18:           # keep it physically possible and inside the annual range
            d = abs(d)
        if t + d > 39:
            d = -abs(d)
        record(p, "Tmax_C", "tmax_spike", round(t + d, 1))
    for p in pick_days(20, "Tmin_C"):
        t, tmax = orig.iloc[p]["Tmin_C"], orig.iloc[p]["Tmax_C"]
        d = rng.uniform(3.5, 7.0) * rng.choice([-1, 1])
        if t + d > tmax - 1.5 or t + d > 24.5:
            d = -abs(d)
        if t + d < 11:
            d = abs(d)
        record(p, "Tmin_C", "tmin_spike", round(t + d, 1))
    humid = [p for p in range(n) if orig.iloc[p]["RH_pct"] >= 75 and free("RH_pct", p)]
    for p in rng.choice(humid, 12, replace=False):
        p = int(p)
        record(p, "RH_pct", "rh_dip", float(orig.iloc[p]["RH_pct"] - int(rng.integers(30, 46))))
    for p in pick_days(8, "swap", block=["Tmax_C", "Tmin_C"]):
        t, tmin = orig.iloc[p]["Tmax_C"], orig.iloc[p]["Tmin_C"]
        record(p, "Tmax_C", "swap_tmin_tmax", tmin)
        record(p, "Tmin_C", "swap_tmin_tmax", t)
    for var, k in [("Tmax_C", 4), ("Tmin_C", 3), ("RH_pct", 3), ("Rainfall_mm", 3)]:
        for p in pick_days(k, var):
            record(p, var, "dropout_-99", -99.0)
    for p, v in zip(pick_days(4, "Rainfall_mm"), [487.0, 999.9, 650.0, 812.5]):
        record(p, "Rainfall_mm", "rain_absurd", v)
    for p in pick_days(8, "RH_pct"):
        record(p, "RH_pct", "rh_over_100", float(int(rng.integers(101, 131))))

    key = pd.DataFrame(rows).sort_values(["Date", "variable"]).reset_index(drop=True)
    assert not key.duplicated(["Date", "variable"]).any()
    feed = feed.reset_index()
    feed["Date"] = feed["Date"].dt.date.astype(str)
    feed.to_csv(ROOT / "data" / "s2_aws_feed.csv", index=False)
    key.to_csv(ROOT / "data" / "s2_fault_key.csv", index=False)
    print(f"feed: {len(feed)} days 2016-2025 | {len(key)} faulty values on {key.Date.nunique()} days")
    print(key.groupby("fault_type").agg(values=("Date", "size"), days=("Date", "nunique")))


if __name__ == "__main__":
    main()
