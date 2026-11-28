"""Before Step 3: is a slow level enough for a camera whose readings change regime?

CAM-125's speed breaks down from about 9 Oct (daily median 5-8 km/h before, 1.4-2.7 after) and
passes the speed rule (D11). Rather than add a rule for every way a camera can drift, check
whether the model's level term already follows it (D22): forecasts of speed 1 and 6 hours ahead
from the pattern alone, and from the pattern moved by the camera's average departure over the 24
hours, or the 1 hour, before the forecast is made.

The level is applied in full here, with no weight. That is the crudest version: it shows what the
term can do for a camera that has changed, and what it costs the cameras that haven't.

Pattern from 27 Sep-9 Oct (low episodes left out, D14), scored on 10-16 Oct, speed on the 44
cameras D11 keeps. Error: mean absolute error as % of the camera's median. Training weeks only (D17).

Usage:  python analysis/step3_evaluation/step3_level.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np
import pandas as pd

from clean import trusted_tables
from load import LOCAL_TZ, load_traffic
from tables import HOLIDAYS, camera_tables, daily_profile, usual_pattern

CAMERA = "CAM-125"
HISTORY, SCORED = ("2026-09-27", "2026-10-10"), ("2026-10-10", "2026-10-17")


def in_period(local, period):
    return np.asarray((local >= pd.Timestamp(period[0], tz=LOCAL_TZ)) & (local < pd.Timestamp(period[1], tz=LOCAL_TZ)))


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    T = camera_tables(load_traffic(track_b_dir))
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    S = C["speed"]
    hist, scored = in_period(L, HISTORY), in_period(L, SCORED)
    prof = daily_profile(S.mask(C["low"][S.columns]), L, hist, smooth_bins=3, exclude_dates=HOLIDAYS)(L)
    dep = np.log(S) - np.log(prof)
    scale = S[hist].median()

    rel = (S[CAMERA] / S[CAMERA].median()).groupby(np.asarray(L.date)).median()
    print(f"{CAMERA}, daily median speed as a share of its overall median: "
          + " ".join(f"{d:%d}:{v:.1f}" for d, v in rel.items()))

    rows = {}
    for hours in (1, 6):
        h = hours * 12
        slow = dep.rolling(288, min_periods=72).mean().shift(h)        # the 24 hours up to the forecast origin
        fast = dep.rolling(12, min_periods=6).mean().shift(h)          # the hour up to it
        fcs = {"pattern alone": prof, "pattern x 24-hour level": prof * np.exp(slow), "pattern x 1-hour level": prof * np.exp(fast)}
        ok = scored[:, None] & S.notna().to_numpy()
        for f in fcs.values():
            ok &= f.notna().to_numpy()
        for name, f in fcs.items():
            e = ((f - S).abs() / scale).where(ok).mean() * 100
            others = e.drop(CAMERA)
            rows[f"{hours} h ahead, {name}"] = {CAMERA: e[CAMERA], "median of the other 43": others.median(),
                                               "mean of the other 43": others.mean()}
    print("\nspeed, mean absolute error, % of the camera's median:")
    print(pd.DataFrame(rows).T.round(1).to_string())

    idx = S / S.median()
    with_it, without = idx[scored].mean(axis=1), idx.drop(columns=CAMERA)[scored].mean(axis=1)
    print(f"\nnetwork speed index, 10-16 Oct: {CAMERA} pulls it by {(with_it / without - 1).mean():+.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
