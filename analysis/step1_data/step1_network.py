"""Step 1.6: the network as a whole.

  1. A network-level index (for D24). The brief asks for network-level forecasts without defining
     them. Candidate: the average over cameras of each camera's value divided by its own median,
     in two versions: every camera reporting in the bin, or a steady panel (cameras that report
     at least 90% of the training bins, and for volume only cameras without the dropout, whose
     masked bins would otherwise drop out every 15 minutes). For each: how noisy it is and how
     the three baselines do on it (same split as Step 1.3).
  2. Does one camera lead another? For near pairs at different sites (under 700 m by road), the
     correlation of 15-minute departures with one camera shifted by up to 60 minutes either way.
     Step 1.4 looked at the same moment only.
  3. Does a slowdown spread? The brief: "congestion builds at one junction and spreads to its
     neighbours". Event study: each time a camera's speed falls sharply below its pattern, the
     average departure of its near neighbours, and of distant cameras as a control, from 1 hour
     before to 1.5 hours after. Spreading would show as near neighbours slowing after the
     camera does, more than distant ones.

Departures are from the leave-one-day-out pattern of Step 1.5. Speed on the 44 cameras D11 keeps;
volume on all 50 with dropout bins, blind spells and edge bins masked (clean.trusted_tables; second
version, the first masked only the dropout). Training weeks only (D17).

Usage:  python analysis/step1_data/step1_network.py data/DTL_phase2_data/track_b [out/step1_network.json]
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
from load import load_static, load_traffic
from step1_predictability import HISTORY, SCORED, in_period
from step1_space import block_mean, road_distances
from tables import BINS_PER_WEEK, camera_tables, daily_profile, leave_one_day_out, usual_pattern

HOLIDAY = date(2026, 10, 2)
NEAR_M, FAR_M = 700, 1500
DROP, CALM = -0.2, -0.05     # episode: a 15-minute block below -0.2 (about 18% slower than the pattern)
                             # after two blocks above -0.05
WINDOW = range(-4, 7)        # 15-minute blocks around the onset: -60 to +90 min


def index_errors(index, local):
    """Errors of the three baselines on one series, as % of its median (Step 1.3's split)."""
    hist, scored = in_period(local, HISTORY), in_period(local, SCORED)
    s = index.to_frame("i")
    prof = daily_profile(s, local, hist, smooth_bins=3, exclude_dates=[HOLIDAY])(local)["i"]
    y, scale = index[scored], index[hist].median()
    out = {}
    for h in (5, 60, 360):
        last = index.shift(h // 5)[scored]
        week = index.shift(BINS_PER_WEEK)[scored]
        ok = y.notna() & last.notna() & week.notna() & prof[scored].notna()
        for name, fc in [("last value", last), ("last week", week), ("daily profile", prof[scored])]:
            out[f"{name}, {h} min"] = float(((fc - y).abs() / scale)[ok].mean() * 100)
    out["bin noise"] = float(y.diff().std() / np.sqrt(2) / scale * 100)
    return out


def main(track_b_dir, out_path=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    T = camera_tables(load_traffic(track_b_dir))
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    bad, hit, V = C["unusable"], C["dropout"], C["volume"]
    tables = {"speed": C["speed"], "volume": V}
    family = C["family"]
    res = {}

    # 1. Network-level index.
    print("=== 1. A network-level index: average over cameras of value / camera median")
    phase = np.asarray(L.minute % 15)
    rows = {}
    for k, t in tables.items():
        rel = t / t.median()
        steady = t.columns[(T["reported"][t.columns].mean() >= 0.9)]
        if k == "volume":
            steady = [c for c in steady if not family[c]]
        for name, cols in [("every camera reporting", t.columns), (f"steady panel ({len(steady)} cameras)", list(steady))]:
            idx = rel[cols].mean(axis=1)
            r = index_errors(idx, L)
            # Flicker: the index at the :10/:25/:40/:55 bins against the mean of the bins either side.
            nb = (idx.shift(1) + idx.shift(-1)) / 2
            r["flicker at :10/:25/:40/:55, %"] = float(((idx / nb)[phase == 10].median() - 1) * 100)
            r["cameras per bin (median)"] = float(rel[cols].notna().sum(axis=1).median())
            rows[f"{k}, {name}"] = r
    t1 = pd.DataFrame(rows).T
    print(t1.round(1).to_string())
    res["index"] = t1.round(3).to_dict(orient="index")

    dep = {k: np.log(t + (1.0 if k == "volume" else 0.0)) - np.log(leave_one_day_out(t, L) + (1.0 if k == "volume" else 0.0))
           for k, t in tables.items()}
    cams = load_static(track_b_dir, "cameras").set_index("camera_code")
    road, _ = road_distances(track_b_dir, cams.loc[T["speed"].columns])

    # 2. Lead and lag between near cameras.
    print(f"\n=== 2. Near pairs (other sites, under {NEAR_M} m by road): correlation of 15-minute departures, "
          "one camera shifted by up to 60 min")
    lead = {}
    for k, d in dep.items():
        d15 = block_mean(d, 3)
        rows = []
        cols = list(d15.columns)
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                if cams.site[a] == cams.site[b] or not road.loc[a, b] < NEAR_M:
                    continue
                c = {l: d15[a].corr(d15[b].shift(l)) for l in range(-4, 5)}
                if pd.isna(c[0]):
                    continue
                best = max((l for l in c if pd.notna(c[l])), key=lambda l: c[l])
                rows.append({"lag 0": c[0], "best": c[best], "best lag": best, "n": int((d15[a].notna() & d15[b].notna()).sum())})
        r = pd.DataFrame(rows)
        lead[k] = {"pairs": len(r), "corr at lag 0 (median)": r["lag 0"].median(), "corr at best lag (median)": r.best.median(),
                   "best lag 0": (r["best lag"] == 0).mean(), "best lag 15 min": (r["best lag"].abs() == 1).mean(),
                   "best lag 30-60 min": (r["best lag"].abs() > 1).mean(),
                   "a lag beats lag 0 by more than 0.05": ((r.best - r["lag 0"]) > 0.05).mean(),
                   "chance level of a correlation (1/sqrt(blocks), median)": float((1 / np.sqrt(r.n)).median())}
        print(f"  {k}: " + "; ".join(f"{n} {v:.2f}" if isinstance(v, float) else f"{n} {v}" for n, v in lead[k].items()))
    res["lead_lag"] = lead

    # 3. Event study around sharp slowdowns.
    d15 = block_mean(dep["speed"], 3)
    cols = list(d15.columns)
    onsets, lasted = [], []
    for c in cols:
        x = d15[c].to_numpy()
        for i in range(-min(WINDOW), len(x) - max(WINDOW)):
            if x[i] < DROP and x[i - 1] > CALM and x[i - 2] > CALM:
                n = 1
                while i + n < len(x) and x[i + n] < DROP / 2:      # blocks the camera stays 10% or more below
                    n += 1
                onsets.append((c, i))
                lasted.append(n)
    lasted = np.array(lasted)
    curves = {"the camera itself": [], f"near cameras (other sites, under {NEAR_M} m)": [],
              f"distant cameras (over {FAR_M} m)": []}
    for c, i in onsets:
        near = [b for b in cols if b != c and cams.site[b] != cams.site[c] and road.loc[c, b] < NEAR_M]
        far = [b for b in cols if road.loc[c, b] > FAR_M]
        seg = d15.iloc[[i + w for w in WINDOW]]
        curves["the camera itself"].append(seg[c].to_numpy())
        if near:
            curves[f"near cameras (other sites, under {NEAR_M} m)"].append(seg[near].mean(axis=1).to_numpy())
        if far:
            curves[f"distant cameras (over {FAR_M} m)"].append(seg[far].mean(axis=1).to_numpy())
    print(f"\n=== 3. Sharp slowdowns: {len(onsets)} onsets (a camera's 15-minute speed departure below {DROP} after two "
          f"blocks above {CALM}). Mean departure, % (exp - 1), by minutes from the onset")
    t3 = pd.DataFrame({k: (np.exp(np.nanmean(np.array(v), axis=0)) - 1) * 100 for k, v in curves.items()},
                      index=[f"{w * 15:+d}" for w in WINDOW]).T
    t3["onsets with any such camera"] = [len(v) for v in curves.values()]
    print(t3.round(1).to_string())
    near_k, far_k = list(curves)[1], list(curves)[2]
    diff = t3.loc[near_k] - t3.loc[far_k]
    print("  near minus distant, by minutes from the onset:", {k: round(float(v), 1) for k, v in diff.drop("onsets with any such camera").items()})
    res["event_study"] = t3.round(3).to_dict(orient="index")

    # Most onsets are single noisy blocks. The same comparison for slowdowns that last (added after
    # review): the camera stays at least 10% below its pattern for 30 or 45 minutes or more.
    print("  near minus distant cameras, by how long the slowdown lasts (minutes from the onset; % points):")
    for label, keep in [("all onsets", lasted >= 1), ("30 minutes or more", lasted >= 2), ("45 minutes or more", lasted >= 3)]:
        nr, fr = [], []
        for (c, i), k in zip(onsets, keep):
            if not k:
                continue
            near = [b for b in cols if b != c and cams.site[b] != cams.site[c] and road.loc[c, b] < NEAR_M]
            far = [b for b in cols if road.loc[c, b] > FAR_M]
            if not near or not far:
                continue
            seg = d15.iloc[[i + w for w in WINDOW]]
            nr.append(seg[near].mean(axis=1).to_numpy())
            fr.append(seg[far].mean(axis=1).to_numpy())
        gap = (np.exp(np.nanmean(np.array(nr), axis=0)) - np.exp(np.nanmean(np.array(fr), axis=0))) * 100
        at = {f"{w * 15:+d}": gap[list(WINDOW).index(w)] for w in (-2, 0, 1, 2, 4, 6)}
        print(f"    {label:20s} {len(nr):3d} onsets: " + "  ".join(f"{k} {v:+.1f}" for k, v in at.items()))

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
