"""Step 5: the fill-in command (fill.py) tested by hiding stretches of real readings.

The weights and error percentiles are fitted on the days before 7 Oct (this holds for the weights
and the interval ends; the patterns, leave one day out, and the cleaning use all training days);
on 7-16 Oct stretches of 1, 3, 6, 12 and 24 hours are hidden, starting at every full hour, for
all cameras at once (a camera's estimate uses only its own readings), and estimated by
fill.estimate, the function the command uses. The hidden readings are the truth. Patterns are
leave-one-day-out, so a hidden day is not inside its own pattern.

Compared on the same bins:
  time interpolation   a straight line from the last reading before the gap to the first after it
  pattern              the camera's usual value, nothing else
  before only          pattern x level before the gap (what a forecast can use)
  both sides           pattern x levels before and after (fill.py)

Error: mean absolute error / camera median, %, mean over cameras, for 5-minute bins and for the
means of whole hidden hours. Coverage: share of hidden readings inside fill.py's 80% interval.
Both tables of a variable are over one set of cameras: those with 50 or more scored 5-minute
bins at every length of gap.

Then single hidden bins, the holes the dropout leaves: every third bin is hidden, each of the
three positions in turn, and the hidden bins that hold a clean reading and have a clean reading
in the bin before and in the bin after are scored (clean: not a dropout bin). The cameras with
the dropout have such bins only before it began (5 Oct 18:40), so there are two splits:
  holes on 27 Sep - 4 Oct, weights and interval ends fitted on 7-16 Oct   (all cameras)
  holes on 7-16 Oct, weights and interval ends fitted before 7 Oct        (the other cameras)
each given for the cameras with the dropout and for the others. Compared on the same bins:
  pattern                            the camera's usual value
  hours on each side                 fill.py's estimate for longer gaps: the hour of readings
                                     before and the hour after (with every third bin missing)
  mean of the two neighbours         the readings in the bin before and the bin after
  pattern x mean ratio of the two    their reading / pattern, averaged
  pattern x level within 10 minutes  fill.py's estimate for such a bin: the readings in the two
                                     bins before and the two after over the pattern there
and the coverage of the 80% interval for the two estimates that have one.

Usage:  python analysis/step5_fill_in/step5_gaps.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd

import fill
import model
from load import load_traffic
from tables import camera_tables

FIT_BEFORE = date(2026, 10, 7)
DROPOUT_DAY = date(2026, 10, 5)          # the dropout begins at 18:40 on this day
GAPS = (1, 3, 6, 12, 24)                 # hours
METHODS = ("time interpolation", "pattern", "before only", "both sides")
MARGIN = 12 * (fill.MAX_HOURS + 1)        # rows around a gap that can matter


def latest(block):
    """Per camera: the last reading in `block` and its row in it (NaN where there is none)."""
    out, where = np.full(block.shape[1], np.nan), np.full(block.shape[1], np.nan)
    for i, row in enumerate(block):
        out, where = np.where(np.isnan(row), out, row), np.where(np.isnan(row), where, i)
    return out, where


def hide_and_estimate(Y, P, med, fitted, noisy, g0, g1):
    """Hide rows g0..g1-1 and estimate them. Returns {method: (bins, cameras)}, low, high, nearest side (hours)."""
    a, b = max(0, g0 - MARGIN), min(len(Y), g1 + MARGIN)
    hidden = Y[a:b].copy()
    hidden[g0 - a:g1 - a] = np.nan
    part = slice(g0 - a, g1 - a)
    est, low, high, hb, ha = fill.estimate(hidden, P[a:b], med, *fitted, noisy=noisy[a:b])
    one = fill.estimate(hidden, P[a:b], med, *fitted, one_sided=True)[0]
    before = Y[max(0, g0 - 12):g0]
    yb, ib = latest(before)
    ya, ia = latest(Y[g1:g1 + 12][::-1])
    tb, ta = ib - len(before), (g1 - g0) + (len(Y[g1:g1 + 12]) - 1 - ia)       # rows of the two readings, counted from g0
    k = np.arange(g1 - g0)[:, None]
    step = (k - tb[None, :]) / (ta - tb)[None, :]                              # a straight line in time between the two readings
    line = np.where(np.isfinite(yb) & np.isfinite(ya), yb + step * (ya - yb), np.where(np.isfinite(yb), yb, ya) + 0 * k)
    near = np.where((hb[part] > 0) & (ha[part] > 0), np.minimum(hb[part], ha[part]), np.maximum(hb[part], ha[part]))
    return {"time interpolation": line, "pattern": P[g0:g1], "before only": one[part], "both sides": est[part]}, low[part], high[part], near


def single_holes(Y, P, med, noisy, family, fit_rows, hole_rows):
    """Every third bin of the rows `hole_rows` hidden, each of the three positions in turn, and
    estimated with the weights and interval ends fitted on the rows `fit_rows` (a slice).
    Returns the table: methods x (cameras with the dropout, other cameras)."""
    weights, ends, single = fill.fit(Y[fit_rows], P[fit_rows], med, noisy[fit_rows])
    n = len(Y)
    usable = np.where(noisy, np.nan, Y)                               # the clean readings
    y, ratio = pd.DataFrame(usable), pd.DataFrame(usable / np.where(P > 0, P, np.nan))
    hours, near = "hours on each side (fill.py for longer gaps)", "pattern x level within 10 minutes (fill.py)"
    est = {"pattern": P, hours: np.full(Y.shape, np.nan),
           "mean of the two neighbours": (y.shift(1) + y.shift(-1)).to_numpy() / 2,
           "pattern x mean ratio of the two": P * ((ratio.shift(1) + ratio.shift(-1)).to_numpy() / 2).clip(*model.CLIP),
           near: np.full(Y.shape, np.nan)}
    inside = {hours: np.zeros(Y.shape, bool), near: np.zeros(Y.shape, bool)}
    scored = np.zeros(Y.shape, bool)
    for position in range(3):
        holes = (np.arange(n) % 3 == position) & hole_rows
        hidden = Y.copy()
        hidden[holes] = np.nan
        for name, how in ((hours, None), (near, single)):             # fill.estimate without and with the single-bin rule
            e, low, high, _, _ = fill.estimate(hidden, P, med, weights, ends, how, noisy=noisy)
            est[name][holes] = e[holes]
            inside[name][holes] = ((Y >= low) & (Y <= high))[holes]
        scored[holes] = (fill.nearby(hidden, P, noisy)[0] & np.isfinite(usable))[holes]
    ok = scored & np.all([np.isfinite(e) for e in est.values()], axis=0)
    count = ok.sum(axis=0)
    own = (fill.nearby(Y[fit_rows], P[fit_rows], noisy[fit_rows])[0] & np.isfinite(usable[fit_rows])).sum(axis=0) >= fill.MIN_CASES
    columns = {}
    for group, members in (("cameras with the dropout", family), ("other cameras", ~family)):
        use = members & (count >= 50) & (med > 0)
        if not use.any():
            columns[group] = {"cameras": "0"}
            continue
        column = {"cameras": str(int(use.sum())), "bins": str(int(count[use].sum()))}
        for name, e in est.items():
            column[name] = f"{np.mean((np.where(ok, np.abs(e - Y), 0).sum(axis=0) / np.maximum(count, 1) / med * 100)[use]):.2f}"
        for name, hit in inside.items():
            column[f"inside the 80% interval: {name.split(' (')[0]}"] = f"{hit[ok & use[None, :]].mean():.0%}"
        column["cameras with single-bin interval ends of their own"] = str(int((use & own).sum()))
        columns[group] = column
    return pd.DataFrame(columns).fillna("-")


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    tables = camera_tables(load_traffic(track_b_dir))                 # training weeks only
    local = tables["local"]
    dates = np.asarray(local.date)
    n_fit, n, n_before = int((dates < FIT_BEFORE).sum()), len(local), int((dates < DROPOUT_DAY).sum())
    clean, prepared = fill.prepare(tables)
    noisy = clean["dropout"].to_numpy()                               # as fill.py: a dropout bin's reading is not a neighbour
    family = clean["family"].reindex(tables["vehicles"].columns).to_numpy(bool)
    print(f"fitted on {local[0]:%d %b} to {local[n_fit - 1]:%d %b}, tested on {local[n_fit]:%d %b} to {local[-1]:%d %b}. "
          "Error: mean absolute error / camera median, %, mean over cameras.")
    for v, (Y, P, med) in prepared.items():
        fitted = fill.fit(Y[:n_fit], P[:n_fit], med, noisy[:n_fit])
        n_cams = Y.shape[1]
        print(f"\n\n########## {v}")
        five = {G: {m: [np.zeros(n_cams), np.zeros(n_cams)] for m in METHODS} for G in GAPS}
        hourly = {G: {m: [np.zeros(n_cams), np.zeros(n_cams)] for m in METHODS} for G in GAPS}
        cover = {G: [0, 0] for G in GAPS}
        by_near = {m: np.zeros((fill.MAX_HOURS + 1, 2)) for m in ("pattern", "both sides")}
        for G in GAPS:
            for g0 in range(n_fit, n - 12 * G - 12, 12):
                g1 = g0 + 12 * G
                est, low, high, near = hide_and_estimate(Y, P, med, fitted, noisy, g0, g1)
                truth = Y[g0:g1]
                ok = np.isfinite(truth) & np.all([np.isfinite(e) for e in est.values()], axis=0)
                for m in METHODS:
                    e = np.where(ok, np.abs(est[m] - truth) / med * 100, 0.0)
                    five[G][m][0] += e.sum(axis=0)
                    five[G][m][1] += ok.sum(axis=0)
                    k = ok.reshape(G, 12, n_cams).sum(axis=1)
                    mean = lambda x: np.where(ok, x, 0).reshape(G, 12, n_cams).sum(axis=1) / np.maximum(k, 1)
                    eh = np.where(k >= 6, np.abs(mean(est[m]) - mean(truth)) / med * 100, 0.0)
                    hourly[G][m][0] += eh.sum(axis=0)
                    hourly[G][m][1] += (k >= 6).sum(axis=0)
                    if m in by_near:
                        for h in range(fill.MAX_HOURS + 1):
                            sel = ok & (near == h)
                            by_near[m][h] += [e[sel].sum(), sel.sum()]
                cover[G][0] += int((ok & (truth >= low) & (truth <= high)).sum())
                cover[G][1] += int(ok.sum())

        # one set of cameras for every column of both tables: those with 50 or more scored 5-minute
        # bins at every length of gap (a count of hours must not be held against a count of bins)
        scored = np.all([five[G]["pattern"][1] >= 50 for G in GAPS], axis=0)

        def table(store):
            rows = {}
            for m in METHODS:
                rows[m] = [np.nanmean(np.where(scored & (store[G][m][1] > 0), store[G][m][0] / np.maximum(store[G][m][1], 1), np.nan)) for G in GAPS]
            return pd.DataFrame(rows, index=[f"{G} h gap" for G in GAPS]).T.round(1)

        print(f"cameras scored: {int(scored.sum())} (the same cameras in every column of both tables: 50 or more scored 5-minute bins at every length of gap)")
        print("\n5-minute bins, by length of the hidden stretch")
        print(table(five).to_string())
        print("\nmeans of whole hidden hours")
        print(table(hourly).to_string())
        print("\nshare of hidden 5-minute readings inside the 80% interval: " + "  ".join(f"{G} h: {cover[G][0] / max(cover[G][1], 1):.0%}" for G in GAPS))
        print("5-minute error by hours to the nearest reading (all stretches pooled over bins): "
              + "  ".join(f"{'none within 6' if h == 0 else h} h: {by_near['pattern'][h][0] / max(by_near['pattern'][h][1], 1):.1f} -> "
                          f"{by_near['both sides'][h][0] / max(by_near['both sides'][h][1], 1):.1f}" for h in list(range(1, fill.MAX_HOURS + 1)) + [0]) + "   (pattern -> both sides)")

        # single hidden bins, as the dropout leaves them, on two splits of the days
        print("\nsingle hidden bins: every third bin hidden, each of the three positions in turn. Scored: the hidden clean readings with a clean "
              "reading in the bin before and in the bin after (clean: not a dropout bin), the same bins for every method")
        for title, fit_rows, hole_rows in ((f"weights and interval ends from {local[n_fit]:%d %b} to {local[-1]:%d %b}, holes on {local[0]:%d %b} to {local[n_before - 1]:%d %b} (before the dropout)",
                                            slice(n_fit, n), np.arange(n) < n_before),
                                           (f"weights and interval ends from {local[0]:%d %b} to {local[n_fit - 1]:%d %b}, holes on {local[n_fit]:%d %b} to {local[-1]:%d %b} "
                                            "(the cameras with the dropout have no such bin on these days)", slice(0, n_fit), np.arange(n) >= n_fit)):
            print(f"\n{title}")
            print(single_holes(Y, P, med, noisy, family, fit_rows, hole_rows).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
