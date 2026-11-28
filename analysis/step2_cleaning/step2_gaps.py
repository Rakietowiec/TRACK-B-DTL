"""Step 2.5: missing data, zeros and gaps.

On the training weeks (D17):
  1. How often a camera reports a bin with no vehicles (only pedestrians), and how often it
     reports vehicles but no speed; and what a missing speed means. Step 1.1 found that the
     pipeline averages speed over moving vehicles only; if so, a class row has no speed exactly
     when none of its vehicles moved (added in the second version).
  2. Gaps: runs of bins with nothing sent, by length, and how much missing data each length holds.
  3. After an outage of 12 hours or more, does the camera come back changed? Its median speed and
     volume in the 2 days after, relative to its weekly pattern, against the 2 days before.
  4. Bins next to a gap (third version): the camera was only working for part of those 5 minutes.
     Volume in the last bins before and the first bins after a gap, as a share of the pattern,
     by length of the gap. Dropout and blind bins left out.

Usage:  python analysis/step2_cleaning/step2_gaps.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys

import numpy as np
import pandas as pd

from clean import detect_blind, without_dropout
from load import LOCAL_TZ, load_traffic
from tables import PEDESTRIAN, camera_tables, daily_profile, leave_one_day_out


def runs(mask):
    """Start index and length of each run of True."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return list(zip(starts, ends - starts))


def main(track_b_dir):
    df = load_traffic(track_b_dir)
    T = camera_tables(df)
    R, V, S, L = T["reported"], T["vehicles"], T["speed"], T["local"]

    # 1. Zeros and missing speed.
    zero = (V == 0) & R
    no_speed = R & (V > 0) & S.isna()
    print("=== 1. Reported bins")
    print(f"  with no vehicles (pedestrians only): {zero.values.sum()} of {R.values.sum():,} ({zero.values.sum() / R.values.sum():.2%})")
    print(f"  with vehicles but no speed: {no_speed.values.sum():,} ({no_speed.values.sum() / R.values.sum():.2%}); "
          f"vehicles in those bins: median {V[no_speed].stack().median():.0f}")
    top = (no_speed.sum() / R.sum()).sort_values(ascending=False).head(6)
    print("  cameras with the most:", {c: f"{v:.0%}" for c, v in top.items()})
    veh = df[df.vehicle_class != PEDESTRIAN]
    none_moved = veh.moving_vehicles == 0
    print(f"  class rows without a speed: {veh.avg_speed_kmh.isna().sum():,}; with moving_vehicles = 0 among them: "
          f"{(veh.avg_speed_kmh.isna() & none_moved).sum():,}; class rows with moving_vehicles = 0: {none_moved.sum():,}")
    print(f"  moving_vehicles / vehicles, median over class rows: {(veh.moving_vehicles / veh.vehicles).median():.2f}; "
          f"moving + stopped equals vehicles in {(veh.moving_vehicles + veh.stopped_vehicles == veh.vehicles).mean():.0%} "
          f"of rows; stopped_vehicles > 0 in {(veh.stopped_vehicles > 0).mean():.1%}")

    # 2. Gaps.
    lengths = []
    gap_list = []
    for c in R.columns:
        for s, n in runs(~R[c].to_numpy()):
            if s == 0 or s + n == len(R):          # before the camera's first or after its last bin
                continue
            lengths.append(n)
            gap_list.append((c, s, n))
    lengths = np.array(lengths)
    bands = [(1, 1, "5 min"), (2, 6, "10-30 min"), (7, 36, "35 min-3 h"), (37, 144, "3-12 h"), (145, 10**9, "over 12 h")]
    print("\n=== 2. Gaps inside each camera's reporting period")
    for lo, hi, name in bands:
        sel = (lengths >= lo) & (lengths <= hi)
        print(f"  {name:12s} gaps {sel.sum():5d}   missing camera-hours {lengths[sel].sum() * 5 / 60:7.0f}")

    # 3. Back changed after a long outage?
    prof_s = daily_profile(S, L, np.ones(len(L), bool))(L)
    prof_v = daily_profile(V, L, np.ones(len(L), bool))(L)
    rel_s, rel_v = S / prof_s, V / prof_v
    two_days = 2 * 288
    print("\n=== 3. Outages of 12 h or more: the camera's level in the 2 days after vs the 2 days before")
    print("  (median of value / weekly pattern; 1.00 = unchanged)")
    for c, s, n in sorted(gap_list, key=lambda x: (x[0], x[1])):
        if n < 145:
            continue
        b0, a1 = max(0, s - two_days), min(len(L), s + n + two_days)
        sb, sa = rel_s[c].iloc[b0:s].median(), rel_s[c].iloc[s + n:a1].median()
        vb, va = rel_v[c].iloc[b0:s].median(), rel_v[c].iloc[s + n:a1].median()
        print(f"  {c:16s} {L[s]:%d %b %H:%M} for {n * 5 / 60 / 24:4.1f} days   speed {sb:.2f} -> {sa:.2f}   volume {vb:.2f} -> {va:.2f}")

    # 4. Bins next to a gap.
    Vm, hit = without_dropout(V, L, hindsight=True)
    E = leave_one_day_out(Vm, L)
    ok = R & ~hit & (E >= 50) & ~detect_blind(V, R, E, dropout=hit, hindsight=True)
    ratio = (V / E).where(ok).to_numpy()
    rows = []
    for j, c in enumerate(R.columns):
        for s, n in runs(~R[c].to_numpy()):
            if s < 3 or s + n + 3 > len(R):
                continue
            kind = "1 bin" if n == 1 else "10-55 min" if n < 12 else "1 h or more"
            rows.append({"gap": kind, "3rd last": ratio[s - 3, j], "2nd last": ratio[s - 2, j], "last before": ratio[s - 1, j],
                         "first after": ratio[s + n, j], "2nd": ratio[s + n + 1, j], "3rd": ratio[s + n + 2, j]})
    e = pd.DataFrame(rows)
    cols = [c for c in e.columns if c != "gap"]
    print("\n=== 4. Volume / pattern in the bins next to a gap, median (and gaps counted)")
    t4 = e.groupby("gap")[cols].median().reindex(["1 bin", "10-55 min", "1 h or more"])
    t4["gaps"] = e.groupby("gap").size()
    print(t4.round(2).to_string())
    print("  lower quartile:")
    print(e.groupby("gap")[cols].quantile(0.25).reindex(["1 bin", "10-55 min", "1 h or more"]).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
