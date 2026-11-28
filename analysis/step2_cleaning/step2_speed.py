"""Step 2.2: which speed readings can be trusted?

Three checks on the training weeks (D17):

  1. Per camera, does its speed behave like traffic speed? For each camera:
       - median raw speed, and the share of bins under 1 km/h
       - "usual daily shape": correlation of its weekday hourly speed profile (relative to its own
         median) with the median of all cameras' profiles
       - night / midday: speed 00-05 divided by speed 10-16 (traffic is faster at night)
       - speed vs volume: correlation of its hourly speed and hourly volume profiles (traffic
         usually slows as volume rises, so this is normally negative)
       - dusk jump: weekday speed 18:20-18:50 divided by 17:30-18:00 (Step 1.2)
     and how the officially faulted camera (speed_faulted) compares.
  2. Noise against the number of vehicles in a bin: how far a bin's speed sits from the median of
     its neighbours (the bins either side), by vehicles in the bin. A speed averaged over a few
     vehicles should be noisier. On the cameras the speed rule keeps (D11); the first version used
     all 50, and the six left-out cameras made the 20-200 vehicle bands 18-45% noisier.
  3. Spikes: bins more than 3 times, or less than a third of, the median of the surrounding hour;
     and how many class rows sit exactly at the 80 km/h maximum (a cap?).

Usage:  python analysis/step2_cleaning/step2_speed.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys

import numpy as np
import pandas as pd

from clean import dropout_family, unusable_speed, without_dropout
from load import load_static, load_traffic
from tables import PEDESTRIAN, camera_tables


def hourly(table, local, mask):
    rel = table / table.median()
    return rel[mask].groupby(np.asarray(local[mask].hour)).mean()


def main(track_b_dir):
    df = load_traffic(track_b_dir)
    T = camera_tables(df)
    S, V, L = T["speed"], T["vehicles"], T["local"]
    cams = load_static(track_b_dir, "cameras").set_index("camera_code").loc[S.columns]
    weekday = np.asarray(L.dayofweek < 5)

    # 1. Per camera.
    hs, hv = hourly(S, L, weekday), hourly(V, L, weekday)
    typical = hs.median(axis=1)
    tod = np.asarray(L.hour * 60 + L.minute)
    rows = {}
    for c in S.columns:
        s = S[c]
        rows[c] = {
            "median km/h": s.median(),
            "bins < 1 km/h": (s < 1).sum() / s.notna().sum(),
            "usual daily shape (corr)": hs[c].corr(typical),
            "night / midday": s[(L.hour < 5)].mean() / s[(L.hour >= 10) & (L.hour < 16)].mean(),
            "speed vs volume (corr)": hs[c].corr(hv[c]),
            "dusk jump": s[weekday & (tod >= 18 * 60 + 20) & (tod < 18 * 60 + 50)].mean()
                         / s[weekday & (tod >= 17 * 60 + 30) & (tod < 18 * 60)].mean(),
            "calibration factor": cams.loc[c, "speed_calibration_factor"],
            "faulted flag": bool(cams.loc[c, "speed_faulted"]),
        }
    t = pd.DataFrame(rows).T
    num = [c for c in t.columns if c not in ("faulted flag",)]
    t[num] = t[num].astype(float)
    t = t.sort_values("median km/h")
    print("=== 1. Per camera, slowest first")
    print(t.round(2).to_string())
    others = t[(t["median km/h"] >= 1) & ~t["faulted flag"]]
    print("\nmedian over cameras reading 1 km/h or more (not flagged):")
    print(others[["usual daily shape (corr)", "night / midday", "speed vs volume (corr)", "dusk jump"]].median().round(2).to_string())
    print("lowest values among those cameras:")
    print(others[["usual daily shape (corr)", "night / midday", "speed vs volume (corr)"]].min().round(2).to_string())

    # 1b. The two camera families (D10): cameras that show the dropout against the others, by
    #     night / midday speed. Could that ratio tell them apart without the dropout?
    bad, shares = unusable_speed(S, T["reported"], V)
    family = dropout_family(without_dropout(V, L, hindsight=True)[1], T["reported"])
    print("\nthe speed rule (D11): share of speed readings under 1 km/h, and share of bins with 20+ vehicles that carry no "
          "speed; the six worst cameras on each, then the next")
    for col in shares.columns:
        top = shares[col].sort_values(ascending=False).head(7)
        print(f"  {col}: " + ", ".join(f"{c} {v:.2f}" for c, v in top.items()))
    print(f"  unusable: {', '.join(bad)}")
    nm = t["night / midday"].drop(bad)
    a, b = nm[family[nm.index]], nm[~family[nm.index]]
    print(f"\nnight / midday speed by family (cameras D11 keeps): with the dropout n={len(a)}, median {a.median():.2f}, "
          f"range {a.min():.2f}-{a.max():.2f}; without n={len(b)}, median {b.median():.2f}, range {b.min():.2f}-{b.max():.2f}; "
          f"cameras in the overlap {b.min():.2f}-{a.max():.2f}: {int((a >= b.min()).sum() + (b <= a.max()).sum())}")

    # 2. Noise against vehicles in the bin, on the cameras the speed rule keeps (D11).
    rel = S.drop(columns=bad) / S.drop(columns=bad).median()
    neighbours = pd.concat([rel.shift(1), rel.shift(-1)]).groupby(level=0).median()
    dev = (np.log(rel) - np.log(neighbours)).abs()
    bands = [1, 5, 10, 20, 50, 100, 200, 500, 100_000]
    vb = pd.cut(V.drop(columns=bad).stack(), bands, right=False)
    d = dev.stack()
    common = d.index.intersection(vb.index)
    g = d.loc[common].groupby(vb.loc[common], observed=True)
    print(f"\n=== 2. Typical distance of a bin's speed from its neighbours (|log ratio|, median), by vehicles in the bin "
          f"({rel.shape[1]} cameras; left out, D11: {', '.join(bad)})")
    print(pd.DataFrame({"median |log ratio|": g.median(), "bins": g.size()}).round(3).to_string())

    # 3. Spikes and the 80 km/h maximum, on all cameras (this is where the six show up).
    rel = S / S.median()
    hour_med = rel.rolling(13, center=True, min_periods=6).median()
    ratio = rel / hour_med
    enough = V >= 10
    spikes_up = ((ratio > 3) & enough).sum().sum()
    spikes_down = ((ratio < 1 / 3) & enough).sum().sum()
    n = (ratio.notna() & enough).sum().sum()
    print(f"\n=== 3. Spikes (bins with at least 10 vehicles): above 3x the surrounding hour's median: {spikes_up} "
          f"({spikes_up / n:.2%}); below a third: {spikes_down} ({spikes_down / n:.2%})")
    by_cam = ((ratio > 3) | (ratio < 1 / 3)).where(enough).sum().sort_values(ascending=False)
    print("  cameras with the most:", by_cam.head(6).astype(int).to_dict())
    veh = df[(df.vehicle_class != PEDESTRIAN) & df.avg_speed_kmh.notna()]
    at80 = veh.avg_speed_kmh == 80
    print(f"  class rows at exactly 80 km/h: {at80.sum()} of {len(veh):,} ({at80.mean():.2%}); "
          f"vehicles in those rows: median {veh[at80].vehicles.median():.0f}; "
          f"rows above 79 but below 80: {((veh.avg_speed_kmh > 79) & (veh.avg_speed_kmh < 80)).sum()}")
    print("  cameras with the most 80 km/h rows:", veh[at80].camera_code.value_counts().head(5).to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
