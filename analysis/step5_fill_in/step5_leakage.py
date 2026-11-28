"""Step 5 check: do the hidden readings, or the test days, leak into the fill-in test (step5_gaps.py)?

The ChatGPT audit found two ways in which step5_gaps.py lets information in that a real gap
would not have:
1. The patterns are built once, from every reading, before stretches are hidden. A hidden reading
   therefore enters the patterns of the other days (leave one day out keeps it out of its own
   day's pattern only).
2. The weights and interval ends are fitted on 27 Sep - 6 Oct, but with patterns and cleaning that
   saw 7-16 Oct as well.

Both are measured here, on the test days of step5_gaps.py (7-16 Oct), with the estimate from both
sides of the gap:
1. Every 12th hour of the test days (about 25 stretches per length), filled with the pattern as
   it is and with a pattern rebuilt from the readings with the stretch hidden. Both patterns are
   built the same way here (usual_pattern on the cleaned readings), so that the two differ only
   in the hidden readings.
2. Weights and interval ends fitted as in step5_gaps.py, and fitted on a table that stops on
   6 Oct (cleaning and patterns included), scored on all the stretches of step5_gaps.py.

Error: mean absolute error / camera median, %, over all hidden 5-minute bins (pooled).
Usage:  python analysis/step5_fill_in/step5_leakage.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np

import fill
import step5_gaps as s5
from load import load_traffic
from tables import camera_tables, usual_pattern

LENGTHS = (1, 6, 24)            # hours hidden


def pooled(Y, P, med, fitted, noisy, starts, G):
    """Error and interval coverage of the estimate from both sides, over all bins of the stretches."""
    e = c = cov = 0.0
    for g0 in starts:
        g1 = g0 + 12 * G
        est, low, high, _ = s5.hide_and_estimate(Y, P, med, fitted, noisy, g0, g1)
        truth, x = Y[g0:g1], est["both sides"]
        ok = np.isfinite(truth) & np.isfinite(x)
        e += (np.abs(x - truth) / med * 100)[ok].sum()
        c += ok.sum()
        cov += ((truth >= low) & (truth <= high))[ok].sum()
    return e / c, cov / c * 100, int(c)


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    tables = camera_tables(load_traffic(track_b_dir))                 # training weeks only
    local = tables["local"]
    dates = np.asarray(local.date)
    n_fit, n = int((dates < s5.FIT_BEFORE).sum()), len(local)
    cams = list(tables["vehicles"].columns)
    clean, prepared = fill.prepare(tables)
    noisy = clean["dropout"].to_numpy()
    cut = {k: (v[:n_fit] if k == "local" else v.iloc[:n_fit]) for k, v in tables.items()}
    clean_fit, prepared_fit = fill.prepare(cut)
    source = {"volume": clean["volume"].reindex(columns=cams),
              "speed": clean["speed"].reindex(columns=cams).where(~clean["low"])}
    print(f"test days {local[n_fit]:%d %b} to {local[-1]:%d %b}; estimate from both sides of the gap; "
          "error = mean absolute error / camera median, %, pooled over the hidden 5-minute bins")
    for v, (Y, P, med) in prepared.items():
        fitted = fill.fit(Y[:n_fit], P[:n_fit], med, noisy[:n_fit])
        print(f"\n########## {v}")
        print("1. the hidden readings in the patterns of the other days (every 12th hour of the test days)")
        base = usual_pattern(source[v], local).to_numpy(float)
        for G in LENGTHS:
            every = list(range(n_fit, n - 12 * G - 12, 12))
            starts = every[::max(1, len(every) // 25)]
            with_them = pooled(Y, base, med, fitted, noisy, starts, G)
            without = [0.0, 0.0, 0]
            for g0 in starts:                                          # one stretch at a time, its pattern rebuilt without it
                hidden = source[v].copy()
                hidden.iloc[g0:g0 + 12 * G] = np.nan
                P1 = usual_pattern(hidden, local).to_numpy(float)
                e, cov, c = pooled(Y, P1, med, fitted, noisy, [g0], G)
                without = [without[0] + e * c, without[1] + cov * c, without[2] + c]
            print(f"  {G:2d} h hidden, {len(starts)} stretches, {with_them[2]} bins: pattern with the hidden readings {with_them[0]:.2f}%, "
                  f"rebuilt without them {without[0] / without[2]:.2f}%")
        print("2. weights and interval ends fitted with or without the test days in the patterns and the cleaning (all stretches)")
        Yf, Pf, _ = prepared_fit[v]
        alone = fill.fit(Yf, Pf, med, clean_fit["dropout"].to_numpy())
        for G in LENGTHS:
            starts = list(range(n_fit, n - 12 * G - 12, 12))
            a, b = pooled(Y, P, med, fitted, noisy, starts, G), pooled(Y, P, med, alone, noisy, starts, G)
            print(f"  {G:2d} h hidden: as in step5_gaps.py {a[0]:.2f}%, intervals cover {a[1]:.1f}%;   "
                  f"fitted on a table that stops on {local[n_fit - 1]:%d %b} {b[0]:.2f}%, intervals cover {b[1]:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1])
