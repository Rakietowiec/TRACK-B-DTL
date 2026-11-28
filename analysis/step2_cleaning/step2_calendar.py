"""Step 2.6: how do the day types differ, and does a public holiday look like a Sunday?

First, Saturday and Sunday as ratios of Mon-Fri, by period of the day. Then:

The only holiday in the training weeks is Fri 2 Oct (Gandhi Jayanti). For that day, and for the
two ordinary Fridays in the training weeks as a reference, measure how far the day is from each
day-type profile (Mon-Fri, Sat, Sun). Each profile is built from all other training days, with
the day being tested left out. Error = mean absolute difference as a share of the camera's median,
averaged over cameras, on the camera-bins every profile covers.

Speed leaves out the six cameras whose speed isn't traffic speed (D11). Volume uses every camera,
with dropout bins, blind spells and edge bins masked (clean.trusted_tables).

Fourth version (HISTORY.md; the third is in commit c95ddc5). The third used every camera for speed
and dropped the 20 dropout cameras from volume (a provisional rule); the profiles were also compared
on whatever camera-bins each covered, not on a common set.

Usage:  python analysis/step2_cleaning/step2_calendar.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
from datetime import date

import numpy as np
import pandas as pd

from clean import trusted_tables
from load import load_traffic
from tables import camera_tables, daily_profile, day_type, usual_pattern

HOLIDAY = date(2026, 10, 2)
ORDINARY_FRIDAYS = [date(2026, 10, 9), date(2026, 10, 16)]


def profile_as(table, local, target_day, as_type):
    """Profile of day type `as_type`, from every training day except target_day (and the holiday)."""
    use = np.asarray(local.date != target_day)
    prof = daily_profile(table, local, use, smooth_bins=3, exclude_dates=[HOLIDAY])
    # Look the profile up at times that have the requested day type: shift the target day's clock
    # onto a reference date of that type, keeping the time of day.
    ref = {"weekday": "2026-10-07", "sat": "2026-10-10", "sun": "2026-10-11"}[as_type]
    day_idx = local[local.date == target_day]
    ref_idx = pd.DatetimeIndex([pd.Timestamp(f"{ref} {t:%H:%M}", tz=local.tz) for t in day_idx])
    p = prof(ref_idx)
    p.index = day_idx
    return p


PERIODS = {"night 0-6": (0, 6), "morning 6-10": (6, 10), "midday 10-16": (10, 16),
           "evening 16-21": (16, 21), "late 21-24": (21, 24)}


def day_types_compared(tables, L):
    """Saturday and Sunday relative to Mon-Fri, by period of the day (training days, holiday left out)."""
    dt = day_type(L)
    keep = np.asarray(L.date != HOLIDAY)
    for name, tab in tables.items():
        rel = tab / tab.median()
        rows = {}
        for p, (a, b) in PERIODS.items():
            m = keep & np.asarray((L.hour >= a) & (L.hour < b))
            wk = rel[m & (dt == "weekday")].mean().mean()
            rows[p] = {"Sat / weekday": rel[m & (dt == "sat")].mean().mean() / wk,
                       "Sun / weekday": rel[m & (dt == "sun")].mean().mean() / wk}
        m = keep
        wk = rel[m & (dt == "weekday")].mean().mean()
        rows["whole day"] = {"Sat / weekday": rel[m & (dt == "sat")].mean().mean() / wk,
                             "Sun / weekday": rel[m & (dt == "sun")].mean().mean() / wk}
        print(f"\n=== {name}: Saturday and Sunday as a ratio of Mon-Fri, by period (1.00 = same as a weekday)")
        print(pd.DataFrame(rows).T.round(3).to_string())


def main(track_b_dir):
    T = camera_tables(load_traffic(track_b_dir))
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    bad, Vm = C["unusable"], C["volume"]
    tables = {"speed": C["speed"], "volume": Vm}
    print(f"speed: {tables['speed'].shape[1]} cameras (left out, D11: {', '.join(bad)}); volume: all {Vm.shape[1]}, dropout bins masked")
    day_types_compared(tables, L)
    for name, tab in tables.items():
        scale = tab.median()
        print(f"\n=== {name}: distance from each profile, % of camera median (lower = more alike)")
        rows = {}
        for day in [HOLIDAY] + ORDINARY_FRIDAYS:
            y = tab[L.date == day]
            row = {}
            profiles = {t: profile_as(tab, L, day, t) for t in ("weekday", "sat", "sun")}
            profiles["weekend (Sat+Sun average)"] = (profiles["sat"] + profiles["sun"]) / 2
            ok = y.notna()
            for p in profiles.values():
                ok &= p.notna()                          # score every profile on the same camera-bins
            for as_type, p in profiles.items():
                row[f"vs {as_type}"] = ((y - p).abs() / scale).where(ok).mean().mean() * 100
            row["level vs weekday"] = (y.mean() / profile_as(tab, L, day, "weekday").mean()).median()
            label = f"{day} {'(holiday)' if day == HOLIDAY else '(ordinary Friday)'}"
            rows[label] = row
        print(pd.DataFrame(rows).T.round(2).to_string())

        # Why can the Sat-Sun average beat both? Averaging the two forecasts cancels errors where
        # one is too high and the other too low. Share of camera-bins where they err in opposite
        # directions, and the average size of each error there and elsewhere:
        y = tab[L.date == HOLIDAY]
        es = (profile_as(tab, L, HOLIDAY, "sat") - y) / scale
        eu = (profile_as(tab, L, HOLIDAY, "sun") - y) / scale
        both = es.notna() & eu.notna()
        opp = both & (np.sign(es) != np.sign(eu))
        print(f"  holiday: Saturday and Sunday patterns err in opposite directions in {opp.values.sum() / both.values.sum():.0%} "
              f"of camera-bins; there, |Sat| {es.abs()[opp].stack().mean():.0%}, |Sun| {eu.abs()[opp].stack().mean():.0%}, "
              f"|average| {((es + eu) / 2).abs()[opp].stack().mean():.0%}; elsewhere |Sat| {es.abs()[both & ~opp].stack().mean():.0%}, "
              f"|Sun| {eu.abs()[both & ~opp].stack().mean():.0%}, |average| {((es + eu) / 2).abs()[both & ~opp].stack().mean():.0%}")

        # Where in the day the holiday differs from a weekday.
        for as_type in ("weekday", "sun"):
            p = profile_as(tab, L, HOLIDAY, as_type)
            err = ((y - p).abs() / scale).mean(axis=1)
            by_hour = err.groupby(np.asarray(y.index.hour)).mean() * 100
            print(f"  holiday vs {as_type} profile, by hour:", " ".join(f"{h}:{v:.0f}" for h, v in by_hour.items()))


if __name__ == "__main__":
    main(sys.argv[1])
