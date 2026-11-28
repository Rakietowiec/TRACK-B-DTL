"""Step 1.3: how predictable is the traffic, and where is there room to beat the baselines?

Three simple forecasts of each camera's value at time t, made h minutes earlier:

  last value       the value at the forecast origin, t - h
  last week        the value in the same 5-minute slot one week earlier
  daily profile    the camera's average for that day type (Mon-Fri, Sat, Sun) and slot, from
                   earlier days only

History: 27 Sep - 9 Oct (2 Oct left out as a likely holiday; provisional until D9).
Scored on: 10 - 16 Oct (one of each weekday; all inside the training weeks, D17).
Error: mean absolute error divided by the camera's median value, so cameras on different scales
can be averaged. All three forecasts are scored on exactly the same targets at each horizon.

Speed leaves out the six cameras whose speed isn't traffic speed (D11). Volume uses every camera,
with dropout bins, blind spells and edge bins masked (clean.trusted_tables), and is also shown for the
cameras with and without the dropout separately.

Second version (HISTORY.md; the first is in commit cf2bd80). The first used every camera for speed,
so the six cameras' near-zero medians blew up their relative errors and the average over cameras
(20%) sat far above the typical camera (11%). For volume it dropped the 20 dropout cameras whole,
using a provisional rule (now archive/dropout_cameras.py) that the Step 2.1 rule replaced.

Usage:  python analysis/step1_data/step1_predictability.py data/DTL_phase2_data/track_b [out/step1_predictability.json]
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from clean import trusted_tables
from load import LOCAL_TZ, load_traffic
from tables import BINS_PER_WEEK, camera_tables, daily_profile, usual_pattern

HORIZONS_MIN = [5, 15, 30, 60, 120, 180, 240, 300, 360]
HISTORY = ("2026-09-27", "2026-10-10")     # [start, end) local
SCORED = ("2026-10-10", "2026-10-17")
LIKELY_HOLIDAYS = [date(2026, 10, 2)]


def in_period(local, period):
    return (local >= pd.Timestamp(period[0], tz=LOCAL_TZ)) & (local < pd.Timestamp(period[1], tz=LOCAL_TZ))


def score(table, local, name, groups=None):
    """groups: optional {label: list of cameras}; the median camera's errors are then also shown
    per group at 1 h and 6 h."""
    hist, scored = in_period(local, HISTORY), in_period(local, SCORED)
    prof = daily_profile(table, local, hist, smooth_bins=3, exclude_dates=LIKELY_HOLIDAYS)(local)
    scale = table[hist].median()                                  # per camera
    y = table[scored]
    fc_profile = prof[scored]
    fc_week = table.shift(BINS_PER_WEEK)[scored]

    rows, by_hour, by_group = [], {}, {}
    for h in HORIZONS_MIN:
        k = h // 5
        fc_last = table.shift(k)[scored]
        ok = y.notna() & fc_last.notna() & fc_week.notna() & fc_profile.notna()
        row = {"horizon_min": h}
        for label, fc in [("last value", fc_last), ("last week", fc_week), ("daily profile", fc_profile)]:
            rel_err = ((fc - y).abs() / scale).where(ok)
            per_cam = rel_err.mean()
            row[label] = per_cam.mean()
            row[label + " (median camera)"] = per_cam.median()
            if groups and h in (60, 360):
                for g, cams in groups.items():
                    by_group.setdefault(g, {})[f"{label}, {h // 60} h"] = per_cam[cams].median()
            if h in (60, 360):
                hr = pd.Series(np.asarray(local[scored].hour), index=y.index)
                by_hour.setdefault(h, {})[label] = rel_err.groupby(hr).mean().mean(axis=1)
                if label == "daily profile" and h == 60:
                    # The same errors against the hour's own usual level (added after review): dividing
                    # by the all-day median makes busy hours look worse just because they are bigger.
                    level = table[hist].groupby(np.asarray(local[hist].hour)).median()
                    own = ((fc - y).abs().where(ok).groupby(hr).mean() / level).median(axis=1)
        row["targets"] = int(ok.values.sum())
        rows.append(row)
    res = pd.DataFrame(rows).set_index("horizon_min")

    print(f"\n=== {name}: mean absolute error as a share of each camera's median, averaged over cameras")
    print((res[["last value", "last week", "daily profile"]] * 100).round(1).to_string())
    print("(same, for the median camera)")
    print((res[[c for c in res if "median camera" in c]] * 100).round(1).to_string())
    if by_group:
        print(f"{name}, median camera per group (% of camera median):")
        print((pd.DataFrame(by_group).T * 100).round(1).to_string())

    for h, d in by_hour.items():
        t = pd.DataFrame(d) * 100
        print(f"\n{name}, horizon {h} min, error by local hour of the target (% of camera median):")
        print(t.round(1).T.to_string())
    print(f"\n{name}, daily profile, error by local hour as % of the camera's usual level in that hour (median camera):")
    print((own * 100).round(1).to_frame("daily profile").T.to_string())

    # How much of the variation the profile explains, and how noisy single bins are.
    resid = (y - fc_profile)
    explained = 1 - (resid ** 2).mean() / y.var()
    noise = (y.diff().where(y.notna() & y.shift(1).notna())).std() / np.sqrt(2) / scale
    print(f"\n{name}: share of the variance in the scored week explained by the daily profile: "
          f"median camera {explained.median():.0%} (range {explained.min():.0%} to {explained.max():.0%})")
    print(f"{name}: bin-to-bin noise (std of 5-minute changes / sqrt 2), as a share of the camera median: "
          f"median camera {noise.median():.0%}")
    for g, cams in (groups or {}).items():
        print(f"  {g}: profile explains median {explained[cams].median():.0%}, bin noise median {noise[cams].median():.0%}")
    return {"table": res.round(4).to_dict(orient="index"),
            "by_hour": {str(h): pd.DataFrame(d).round(4).to_dict() for h, d in by_hour.items()},
            "by_group": {g: {k: round(float(v), 4) for k, v in d.items()} for g, d in by_group.items()},
            "profile_explains_median": float(explained.median()), "bin_noise_median": float(noise.median())}


def main(track_b_dir, out_path=None):
    T = camera_tables(load_traffic(track_b_dir))
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)      # past data: hindsight masks
    bad, hit, Vm = C["unusable"], C["dropout"], C["volume"]
    family = C["family"]
    groups = {"cameras with the dropout": list(family.index[family]),
              "cameras without it": list(family.index[~family])}
    speed = C["speed"]
    print(f"Speed: {speed.shape[1]} cameras; left out (D11): {', '.join(bad)}")
    out = {"speed": score(speed, L, "Speed",
                          {g: [c for c in cams if c in speed.columns] for g, cams in groups.items()})}
    print(f"\nVolume: all {Vm.shape[1]} cameras, {int(hit.values.sum()):,} dropout bins masked "
          f"on {int(family.sum())} cameras")
    out["volume"] = score(Vm, L, "Volume", groups)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
