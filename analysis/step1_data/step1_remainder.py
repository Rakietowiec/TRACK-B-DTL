"""Step 1.5: what is left of each camera's series after the weekly pattern?

The usual order of a forecasting analysis (Hyndman & Athanasopoulos, Forecasting: Principles and
Practice): choose the scale, look for a trend, take out the seasonal pattern, then study what is
left: how long it lasts and how it is spread. The weekly pattern itself is D20; this script looks
at the rest, the departures, because they are all a model can add to the pattern.

Departure = log(value) - log(pattern), where the pattern is the day-type profile (Step 1) built
from every other training day ("leave one day out"). With only 2 or 3 days of each day type, a
pattern that includes the day itself would absorb a third to a half of that day's departure and
hide day-level effects. 2 Oct (holiday, D9) is left out. Speed on the 44 cameras D11 keeps;
volume on all 50, with dropout bins, blind spells and edge bins masked (clean.trusted_tables; log of
vehicles + 1). Second version: the first masked only the dropout, and one blind camera (CAM-184,
6 Oct) and the partial bins next to gaps inflated the city-wide volume figures (HISTORY.md).

  1. Scale: is the log scale right? Spread of departures on the log scale and as an absolute
     difference, by how many vehicles the bin is expected to hold.
  2. Drift: does the level move from week to week? And does a pattern from the more recent week
     forecast the next week better?
  3. Persistence: how fast a departure fades (autocorrelation by lag) for a camera, and for the
     part cameras share (measured between two random halves of the cameras), on all days and on
     ordinary weekdays; and how big the shared part is.
  4. Day level: does a camera's morning departure carry into the afternoon, or into the next
     day? All days, and weekdays only.
  5. Spread: typical size of a departure by hour of the day, and how heavy its tails are.

Training weeks only (D17).

Usage:  python analysis/step1_data/step1_remainder.py data/DTL_phase2_data/track_b [out/step1_remainder.json]
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from clean import trusted_tables
from load import LOCAL_TZ, load_traffic
from tables import camera_tables, daily_profile, leave_one_day_out, usual_pattern

HOLIDAY = date(2026, 10, 2)
LAGS = [1, 3, 6, 12, 24, 36, 48, 72]                     # bins: 5 min to 6 h
WEEKS = {"27 Sep-3 Oct": ("2026-09-27", "2026-10-04"), "4-10 Oct": ("2026-10-04", "2026-10-11"),
         "11-16 Oct": ("2026-10-11", "2026-10-17")}
LOG_OFFSET = {"speed": 0.0, "volume": 1.0}


def in_period(local, a, b):
    return np.asarray((local >= pd.Timestamp(a, tz=LOCAL_TZ)) & (local < pd.Timestamp(b, tz=LOCAL_TZ)))


def median_over_cameras(f, table):
    return float(np.nanmedian([f(table[c]) for c in table.columns]))


def main(track_b_dir, out_path=None):
    # Correlations over cameras with too few days return NaN (and numpy warns); they are skipped.
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    T = camera_tables(load_traffic(track_b_dir))
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    bad, V = C["unusable"], C["volume"]
    tables = {"speed": C["speed"], "volume": V}
    print(f"speed: {tables['speed'].shape[1]} cameras (left out, D11: {', '.join(bad)}); volume: all {V.shape[1]}, "
          "dropout, blind and edge bins masked; pattern for each day from all other days; 2 Oct left out")

    prof = {k: leave_one_day_out(t, L) for k, t in tables.items()}
    dep = {k: np.log(t + LOG_OFFSET[k]) - np.log(prof[k] + LOG_OFFSET[k]) for k, t in tables.items()}
    expected_veh = prof["volume"]                         # vehicles the bin is expected to hold
    res = {}

    # 1. Scale.
    print("\n=== 1. Spread of departures by vehicles expected in the bin (median over bins)")
    bands = [1, 10, 50, 200, 1000, 100_000]
    rows = {}
    for k, t in tables.items():
        e = expected_veh[t.columns]
        band = pd.cut(e.stack(), bands, right=False)
        logdev = dep[k].abs().stack()
        absdev = ((t - prof[k]).abs() / t.median()).stack()  # absolute difference, in camera medians
        idx = logdev.index.intersection(band.dropna().index)
        g = band.loc[idx]
        rows[f"{k}: |log departure|"] = logdev.loc[idx].groupby(g, observed=True).median()
        rows[f"{k}: |difference| / camera median"] = absdev.loc[idx].groupby(g, observed=True).median()
        rows[f"{k}: bins"] = logdev.loc[idx].groupby(g, observed=True).size()
    t1 = pd.DataFrame(rows)
    t1.index = [f"{int(i.left)}-{int(i.right)}" if i.right < 100_000 else f"{int(i.left)}+" for i in t1.index]
    print(t1.round(3).to_string())
    res["scale"] = t1.round(4).to_dict()

    # 2. Drift.
    print("\n=== 2. Drift: mean departure by week, % (median camera, and the city average)")
    rows = {}
    for k, d in dep.items():
        r = {}
        for w, (a, b) in WEEKS.items():
            m = in_period(L, a, b)
            r[f"{w}, median camera"] = (np.exp(d[m].mean().median()) - 1) * 100
            r[f"{w}, city"] = (np.exp(d[m].mean(axis=1).mean()) - 1) * 100
        rows[k] = r
    print(pd.DataFrame(rows).T.round(1).to_string())
    print("    a pattern from one week only, scored on 10-16 Oct (mean absolute error, % of camera median, median camera):")
    scored = in_period(L, "2026-10-10", "2026-10-17")
    drift = {}
    for k, t in tables.items():
        scale = t[in_period(L, "2026-09-27", "2026-10-10")].median()
        fcs = {name: daily_profile(t, L, in_period(L, a, b), smooth_bins=3, exclude_dates=[HOLIDAY])(L)[scored]
               for name, (a, b) in {"first week": ("2026-09-27", "2026-10-04"), "second week": ("2026-10-04", "2026-10-10"),
                                    "both": ("2026-09-27", "2026-10-10")}.items()}
        y = t[scored]
        ok = y.notna()
        for f in fcs.values():
            ok &= f.notna()
        drift[k] = {n: ((f - y).abs() / scale).where(ok).mean().median() * 100 for n, f in fcs.items()}
        print(f"    {k:6s} " + "   ".join(f"{n} {v:.1f}%" for n, v in drift[k].items()))
    res["drift"] = drift

    # 3. Persistence. Second version, after review. The first version's "city-wide" row was the
    #    autocorrelation of the plain average over cameras. That average is mostly the cameras' own,
    #    unshared departures (averaging 44 independent series still leaves a series), and its slow
    #    part came from a few cameras with long-lived level changes. The shared part is now measured
    #    between two random halves of the cameras: what one half's average at time t has in common
    #    with the other half's at t + lag. Whatever is not shared cancels.
    ordinary = np.asarray((L.dayofweek < 5) & (L >= pd.Timestamp("2026-10-05", tz=LOCAL_TZ)))
    periods = {"all days": np.ones(len(L), bool), "Mon-Fri from 5 Oct": ordinary}
    rng = np.random.default_rng(0)
    print("\n=== 3. How fast a departure fades: autocorrelation by lag")
    rows, shared_share = {}, {}
    for k, d in dep.items():
        for pname, m in periods.items():
            x = d.where(pd.Series(m, index=d.index), np.nan, axis=0)
            rows[f"{k}, a camera (median), {pname}"] = {f"{l * 5} min": median_over_cameras(lambda s: s.autocorr(l), x) for l in LAGS}
            cov = {l: [] for l in [0] + LAGS}
            for _ in range(40):
                cols = rng.permutation(x.columns)
                a, b = x[cols[:len(cols) // 2]].mean(axis=1), x[cols[len(cols) // 2:]].mean(axis=1)
                for l in cov:
                    cov[l].append(a.cov(b.shift(-l)))
            rows[f"{k}, the part cameras share, {pname}"] = {f"{l * 5} min": np.mean(cov[l]) / np.mean(cov[0]) for l in LAGS}
            shared_share[(k, pname)] = np.mean(cov[0]) / np.nanmean([x[c].var() for c in x.columns])
    t3 = pd.DataFrame(rows).T
    print(t3.round(2).to_string())
    print("    how big the shared part is: its variance as a share of a camera's own, and the share of a camera's departure")
    print("    explained by the average of the OTHER cameras (R^2, median camera; the first version included the camera itself):")
    for k, d in dep.items():
        for pname, m in periods.items():
            x = d.where(pd.Series(m, index=d.index), np.nan, axis=0)
            total = x.sum(axis=1, min_count=1)
            count = x.notna().sum(axis=1)
            r2 = {}
            for name, n in [("5 min", 1), ("1 h averages", 12)]:
                vals = []
                for c in x.columns:
                    others = (total - x[c].fillna(0)) / (count - x[c].notna())
                    a, b = (x[c], others) if n == 1 else (x[c].groupby(np.arange(len(x)) // n).mean(), others.groupby(np.arange(len(x)) // n).mean())
                    vals.append(a.corr(b) ** 2)
                r2[name] = float(np.nanmedian(vals))
            print(f"    {k:6s} {pname:20s} shared variance {shared_share[(k, pname)]:.1%};  R^2 " + "   ".join(f"{a} {v:.1%}" for a, v in r2.items()))
    res["persistence"] = t3.round(4).to_dict(orient="index")

    # 4. Day level. With 2 or 3 days of a day type, leave-one-day-out departures of the weekend
    #    days mirror each other (two Saturdays: one is +x where the other is -x), which inflates this.
    #    So weekdays are shown separately (found by review).
    print("\n=== 4. Day level: correlation of a camera's mean departure over 7-12 h with ... (median camera)")
    hour = np.asarray(L.hour)
    weekday = np.asarray(L.dayofweek < 5)
    day_rows = {}
    for k, d in dep.items():
        for pname, m in [("all days", np.ones(len(L), bool)), ("Mon-Fri", weekday), ("Mon-Fri from 5 Oct", ordinary)]:
            am_m, pm_m = m & (hour >= 7) & (hour < 12), m & (hour >= 13) & (hour < 18)
            am = d[am_m].groupby(np.asarray(L.date)[am_m]).mean()
            pm = d[pm_m].groupby(np.asarray(L.date)[pm_m]).mean()
            same = median_over_cameras(lambda s: s.corr(pm[s.name]), am)
            nxt = median_over_cameras(lambda s: s.corr(s.shift(-1)), am)
            day_rows[f"{k}, {pname}"] = {"same day 13-18 h": same, "next day 7-12 h": nxt, "days": len(am)}
    t4 = pd.DataFrame(day_rows).T
    print(t4.round(2).to_string())
    res["day_level"] = t4.round(4).to_dict(orient="index")

    # 5. Spread by hour, and tails.
    print("\n=== 5. Typical size of a departure, |log departure| (median over bins, then over cameras), by local hour")
    rows = {}
    for k, d in dep.items():
        by_hour = d.abs().groupby(hour).median().median(axis=1)
        rows[k] = by_hour
    t5 = pd.DataFrame(rows).T
    print(t5.round(2).to_string())
    print("    tails: share of bins whose departure is more than 4 times the camera's median |departure| "
          "(a normal distribution gives 0.7%), median camera:")
    for k, d in dep.items():
        share = median_over_cameras(lambda s: (s.abs() > 4 * s.abs().median()).sum() / s.notna().sum(), d)
        print(f"    {k:6s} {share:.1%}")
    res["by_hour"] = t5.round(4).to_dict(orient="index")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
