"""Step 2.5c: sustained low volume ("partial losses"). Flag them? At what level? Do they matter?

After the blind rule (D12), cameras still have episodes reading 10-50% of their pattern for an
hour or so. Pat: flag them in general, and factor them in if they affect what comes later.

  1. Is there an excess of low readings at all? Traffic that merely varies should be above its
     pattern about as often as below. For 45-minute windows: how many read under x of the pattern,
     against how many read over 1/x.
  2. Do they affect what comes later? The camera's pattern is built from 2 or 3 days per day
     type, so one bad episode is a third to a half of the pattern at those times. Patterns built
     with the episodes left out, at five thresholds, scored on later bins that are never low.
     And the share of the scored week's error that sits in flagged bins.
  3. What are they? For cameras with usable speed: speed and the share of vehicles moving during
     the episode, and what the other cameras at the same site read. A camera missing vehicles
     should leave speed alone; a real jam lowers speed and the moving share too.
  4. The kept threshold: every episode of half an hour or more, and how late the live flag is.
  5. Are they shared? Hours in which several cameras of one family are low at once. Traffic
     events don't follow camera type; measurement effects can.

Volume has dropout, blind and edge bins masked (clean.trusted_tables). The pattern episodes are
judged against is built for each day from the other days, without the low episodes themselves
(two passes). Training weeks only (D17).

Usage:  python analysis/step2_cleaning/step2_low.py data/DTL_phase2_data/track_b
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

from clean import detect_low, trusted_tables
from load import LOCAL_TZ, load_static, load_traffic
from tables import HOLIDAYS, PEDESTRIAN, camera_tables, daily_profile, leave_one_day_out, usual_pattern

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
KEPT = 0.5
HISTORY, SCORED = ("2026-09-27", "2026-10-10"), ("2026-10-10", "2026-10-17")


def in_period(local, period):
    return np.asarray((local >= pd.Timestamp(period[0], tz=LOCAL_TZ)) & (local < pd.Timestamp(period[1], tz=LOCAL_TZ)))


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    df = load_traffic(track_b_dir)
    T = camera_tables(df)
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    V, S = C["volume"], C["speed"]
    E = C["expected"]                                   # the volume pattern, fitted without the low episodes
    ES = leave_one_day_out(S.mask(C["low"][S.columns]), L)
    flags = {thr: detect_low(V, E, below=thr, hindsight=True)[0] for thr in THRESHOLDS}
    _, ratio = detect_low(V, E, hindsight=True)

    # 1. Low against high.
    x = np.log(ratio.stack().dropna())
    print(f"=== 1. 45-minute windows ({len(x):,}): reading under x of the pattern against over 1/x")
    rows = {}
    for q in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        lo, hi = int((x < np.log(q)).sum()), int((x > -np.log(q)).sum())
        rows[f"under {q:.1f} | over {1 / q:.2f}"] = {"under": lo, "over": hi, "under / over": lo / max(hi, 1),
                                                    "under, % of windows": 100 * lo / len(x)}
    print(pd.DataFrame(rows).T.round(2).to_string())

    # 2. Effect on the pattern and on the scores.
    hist, scored = in_period(L, HISTORY), in_period(L, SCORED)
    never_low = ~flags[max(THRESHOLDS)].to_numpy()
    print(f"\n=== 2. Patterns from {HISTORY[0][5:]} to {HISTORY[1][5:]} with low episodes left out; error on {SCORED[0][5:]} to "
          f"{SCORED[1][5:]}, on bins never under {max(THRESHOLDS)} (mean over cameras, % of camera median)")
    for name, tab in [("volume", V), ("speed", S)]:
        scale = tab[hist].median()
        cols = [V.columns.get_loc(c) for c in tab.columns]
        profs = {0: daily_profile(tab, L, hist, smooth_bins=3, exclude_dates=HOLIDAYS)(L)}
        for thr in THRESHOLDS:
            profs[thr] = daily_profile(tab.mask(flags[thr][tab.columns]), L, hist, smooth_bins=3, exclude_dates=HOLIDAYS)(L)
        ok = scored[:, None] & tab.notna().to_numpy() & never_low[:, cols]
        for p in profs.values():
            ok &= p.notna().to_numpy()
        base = ((profs[0] - tab).abs() / scale).where(ok).mean()
        rows = {}
        for thr, p in profs.items():
            e = ((p - tab).abs() / scale).where(ok).mean()
            d = (e - base) * 100
            left_out = int((flags[thr].to_numpy() & hist[:, None]).sum()) if thr else 0
            rows[f"under {thr}" if thr else "nothing left out"] = {
                "bins left out": left_out, "mean error": e.mean() * 100, "cameras better by 0.1+ pt": int((d < -0.1).sum()),
                "worse by 0.1+ pt": int((d > 0.1).sum()), "largest gain": f"{d.idxmin()} {d.min():+.1f}",
                "largest loss": f"{d.idxmax()} {d.max():+.1f}"}
        print(f"  {name}:")
        print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.2f}"))
    f = flags[KEPT]
    prof = daily_profile(V, L, hist, smooth_bins=3, exclude_dates=HOLIDAYS)(L)
    err = ((prof - V).abs() / V[hist].median()).where(scored[:, None] & V.notna().to_numpy() & prof.notna().to_numpy())
    print(f"  scored week, volume: bins under {KEPT} are {(f.to_numpy() & err.notna().to_numpy()).sum() / err.notna().values.sum():.2%} "
          f"of the targets and hold {err.where(f).sum().sum() / err.sum().sum():.1%} of the pattern's total error")

    # 3. What are they?
    veh = df[df.vehicle_class != PEDESTRIAN]
    moving = veh.pivot_table(index="bin_start_utc", columns="camera_code", values="moving_vehicles", aggfunc="sum",
                             observed=True).reindex(index=V.index, columns=V.columns)
    share = (moving / T["vehicles"]).where(V >= 10)
    ESH = leave_one_day_out(share.mask(C["low"]), L)
    site = load_static(track_b_dir, "cameras").set_index("camera_code").site.reindex(V.columns)
    rel = V / E
    rows = []
    for c in S.columns:
        m = f[c].to_numpy()
        if not m.any():
            continue
        others = [o for o in V.columns if o != c and site[o] == site[c]]
        rows.append(pd.DataFrame({"camera": c, "date": L[m].strftime("%d %b"), "volume": rel[c][m].to_numpy(),
                                  "speed": (S[c] / ES[c])[m].to_numpy(), "moving share": (share[c] / ESH[c])[m].to_numpy(),
                                  "same-site cameras' volume": rel[others][m].median(axis=1).to_numpy() if others else np.nan}))
    x = pd.concat(rows)
    all_f = f.values.sum()
    print(f"\n=== 3. Episodes under {KEPT}: {all_f / 12:.0f} camera-hours ({all_f / V.notna().values.sum():.2%} of volume bins) on "
          f"{int(f.any().sum())} cameras; {f[C['unusable']].values.sum() / all_f:.0%} of them on the cameras without usable speed (D11)")
    print(f"  on the cameras with usable speed: {len(x) / 12:.0f} camera-hours on {x.camera.nunique()} cameras. Each value as a share of "
          "its own pattern, quartiles:")
    print(x.drop(columns=["camera", "date"]).quantile([0.25, 0.5, 0.75]).round(2).to_string())
    xs = x.dropna(subset=["speed"])
    slow = xs.speed < 0.7
    usual = ((S / ES).stack().dropna() < 0.7).mean()
    print(f"  speed is also under 0.7 of its pattern in {slow.mean():.0%} of those bins (in all bins: {usual:.1%}); the moving share is "
          f"{xs['moving share'][slow].median():.2f} of its pattern where speed is low and {xs['moving share'][~slow].median():.2f} where it isn't")
    p = x["same-site cameras' volume"].dropna()
    print(f"  the other cameras at the site read under 0.7 of their pattern in {(p < 0.7).mean():.0%} of the bins that have one")

    # 4. The episodes, and the live flag.
    g = x.groupby(["camera", "date"]).agg(hours=("volume", lambda v: len(v) / 12), volume=("volume", "median"),
                                          speed=("speed", "median"), moving=("moving share", "median"),
                                          same_site=("same-site cameras' volume", "median"))
    g["looks like"] = np.where(g.speed.isna(), "few, no speed to compare",
                               np.where(g.speed < 0.7, "slow and few", "few, speed normal"))
    print(f"\n=== 4. Episodes of half an hour or more under {KEPT}, cameras with usable speed (medians, as shares of the pattern)")
    print(g[g.hours >= 0.5].sort_values("hours", ascending=False).round(2).to_string())
    live, _ = detect_low(V, E, below=KEPT)
    both = (f & live).values.sum()
    print(f"\n  live flag (last 45 minutes): {live.values.sum() / 12:.0f} camera-hours; it covers {both / all_f:.0%} of the hindsight "
          f"flag's bins, and {both / live.values.sum():.0%} of its own bins are in the hindsight flag")

    # 5. Shared within a family?
    family = C["family"]
    hour = L.strftime("%d %b %Hh").to_numpy()
    fam_low = f.loc[:, family].groupby(hour, sort=False).mean().sum(axis=1)       # cameras low, averaged over the hour
    oth_low = f.loc[:, ~family].groupby(hour, sort=False).mean().sum(axis=1)
    fam_n = V.loc[:, family].notna().groupby(hour, sort=False).mean().sum(axis=1)
    oth_n = V.loc[:, ~family].notna().groupby(hour, sort=False).mean().sum(axis=1)
    t5 = pd.DataFrame({"with the dropout: low": fam_low, "with data": fam_n, "without: low": oth_low, "with data ": oth_n})
    print(f"\n=== 5. Low camera-hours: {fam_low.sum():.0f} on the {int(family.sum())} cameras with the dropout, {oth_low.sum():.0f} on the "
          f"{int((~family).sum())} without. Hours with 3 or more cameras of one family low at once:")
    print(t5[(t5.iloc[:, 0] >= 3) | (t5.iloc[:, 2] >= 3)].round(1).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
