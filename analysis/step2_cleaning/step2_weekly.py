"""Step 2: a continuous weekly pattern instead of separate day types?

The weekly pattern of one camera is a curve f over the 2016 five-minute slots of the week
(Mon 00:00 ... Sun 23:55, joined end to start, so Sunday night runs into Monday morning).
It is fitted by minimising

    sum over observations (f[slot] - y)^2
    + lam_t * sum over slots (f[w+1] - 2 f[w] + f[w-1])^2         roughness in time (crosses midnight)
    + lam_d * sum over slots c[w] * (f[w+288] - f[w])^2             difference from the next day, same time

lam_t = 0 and lam_d = 0 gives seven separate days; a huge lam_d gives one pattern for every day.
Everything in between is a continuum. c[w] weighs the day-to-day term:
  "continuous week":           c = 1 everywhere (no knowledge of weekends)
  "continuous, weekend-aware": c = 1 between consecutive weekdays, c = 0.1 for Fri-Sat, Sat-Sun, Sun-Mon
The minimiser solves one sparse linear system per camera (normal equations).

Compared with the discrete patterns already used (3 day types; 7 separate days; one pattern for all
days), on the same split as Step 1.3: fitted on 27 Sep - 9 Oct (2 Oct left out), scored on 10 - 16 Oct.
Values are each camera's value divided by its median, so one lam suits every camera.

Caution: choosing lam on the scored week flatters the continuous versions a little. A real choice
of lam belongs to the Step 3 backtest; this only shows whether the idea is worth carrying.

Speed leaves out the six cameras whose speed isn't traffic speed (D11). Volume uses every camera,
with dropout bins, blind spells and edge bins masked (clean.trusted_tables). Every pattern is scored on
the same camera-bins.

Third version (HISTORY.md; the second is in commit 778a945). The second used every camera for speed,
dropped the 20 dropout cameras from volume (a provisional rule), and scored each pattern on the
camera-bins it happened to cover.

Usage:  python analysis/step2_cleaning/step2_weekly.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
from datetime import date

import numpy as np
import pandas as pd
from scipy.sparse import diags, eye, identity, csr_matrix
from scipy.sparse.linalg import spsolve

from clean import trusted_tables
from load import LOCAL_TZ, load_traffic
from tables import BINS_PER_DAY, camera_tables, daily_profile, slot_of_day, usual_pattern

WEEK = 7 * BINS_PER_DAY
HISTORY = ("2026-09-27", "2026-10-10")
SCORED = ("2026-10-10", "2026-10-17")
HOLIDAY = date(2026, 10, 2)


def week_slot(local):
    return np.asarray(local.dayofweek) * BINS_PER_DAY + slot_of_day(local)


def shift(n, k):
    """Sparse matrix that maps f to f shifted by k slots around the week."""
    return csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + k) % n)), shape=(n, n))


def penalty(lam_t, lam_d, weekend_weight=None):
    I = identity(WEEK, format="csr")
    D2 = shift(WEEK, 1) - 2 * I + shift(WEEK, -1)              # second difference in time
    Dd = shift(WEEK, BINS_PER_DAY) - I                          # next day, same time
    if weekend_weight is None:
        c = np.ones(WEEK)
    else:
        day = np.arange(WEEK) // BINS_PER_DAY                   # 0 = Monday
        c = np.where(day <= 3, 1.0, weekend_weight)             # Mon-Tue ... Thu-Fri: 1; Fri-Sat, Sat-Sun, Sun-Mon: weak
    return lam_t * (D2.T @ D2) + lam_d * (Dd.T @ diags(c) @ Dd)


def fit_continuous(y, ws, P):
    """y: observations of one camera, ws: their week slots. Returns f over the week."""
    ok = ~np.isnan(y)
    n = np.bincount(ws[ok], minlength=WEEK).astype(float)
    s = np.bincount(ws[ok], weights=y[ok], minlength=WEEK)
    return spsolve((diags(n) + P).tocsc(), s)


def score(table, local):
    hist = np.asarray((local >= pd.Timestamp(HISTORY[0], tz=LOCAL_TZ)) & (local < pd.Timestamp(HISTORY[1], tz=LOCAL_TZ))
                      & (local.date != HOLIDAY))
    scored = np.asarray((local >= pd.Timestamp(SCORED[0], tz=LOCAL_TZ)) & (local < pd.Timestamp(SCORED[1], tz=LOCAL_TZ)))
    rel = table / table[hist].median()
    y_true = rel[scored]
    dow = np.asarray(local[scored].dayofweek)

    # Discrete references.
    three = daily_profile(rel, local, hist, smooth_bins=3)(local)[scored]
    # 7 separate days: average by week slot, then the same 3-bin smoothing within the week.
    ws = week_slot(local)
    seven = rel[hist].groupby(ws[hist]).mean().reindex(range(WEEK))
    seven = pd.concat([seven.iloc[-1:], seven, seven.iloc[:1]]).rolling(3, center=True, min_periods=1).mean().iloc[1:-1]
    seven = pd.DataFrame(seven.to_numpy()[ws[scored]], index=y_true.index, columns=rel.columns)
    one = rel[hist].groupby(slot_of_day(local[hist])).mean().reindex(range(BINS_PER_DAY))
    one = pd.DataFrame(one.to_numpy()[slot_of_day(local[scored])], index=y_true.index, columns=rel.columns)

    # Every pattern is scored on the same camera-bins: those where each discrete pattern has a value
    # (a camera never seen on, say, a Saturday has no Saturday pattern; the continuous curve always has one).
    ok = y_true.notna() & three.notna() & seven.notna() & one.notna()
    print(f"  scored camera-bins: {int(ok.values.sum()):,} of {int(y_true.notna().values.sum()):,} observed")

    def err(fc):
        e = (fc - y_true).abs().where(ok)
        overall = e.mean().mean() * 100
        by_day = [e[dow == d].mean().mean() * 100 for d in range(7)]
        return overall, by_day

    results = {"3 day types (current)": err(three), "7 separate days": err(seven),
               "one pattern every day": err(one)}

    # Continuous versions over a small grid.
    for name, ww in [("continuous week", None), ("continuous, weekend-aware", 0.1)]:
        best = None
        for lam_t in (3.0, 30.0, 300.0, 3000.0):
            for lam_d in (0.3, 3.0, 30.0):
                P = penalty(lam_t, lam_d, ww)
                F = np.column_stack([fit_continuous(rel[c].to_numpy()[hist], ws[hist], P) for c in rel.columns])
                fc = pd.DataFrame(F[ws[scored]], index=y_true.index, columns=rel.columns)
                assert not (fc.isna() & ok).any().any(), "continuous curve missing where scored"
                r = err(fc)
                results[f"{name}, lam_t={lam_t:g}, lam_d={lam_d:g}"] = r
                if best is None or r[0] < best[1][0]:
                    best = ((lam_t, lam_d), r)
        print(f"  best {name}: lam_t={best[0][0]:g}, lam_d={best[0][1]:g}")
    return results


def show(results, title):
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    t = pd.DataFrame({k: {"all days": v[0], **dict(zip(days, v[1]))} for k, v in results.items()}).T
    print(f"\n=== {title}: mean absolute error, % of camera median, scored 10-16 Oct (lower is better)")
    print(t.round(2).to_string())


def main(track_b_dir):
    T = camera_tables(load_traffic(track_b_dir))
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    bad, Vm = C["unusable"], C["volume"]
    print(f"Speed ({T['speed'].shape[1] - len(bad)} cameras; left out, D11: {', '.join(bad)}):")
    show(score(C["speed"], L), "Speed")
    print(f"\nVolume (all {Vm.shape[1]} cameras, dropout bins masked):")
    show(score(Vm, L), "Volume")


if __name__ == "__main__":
    main(sys.argv[1])
