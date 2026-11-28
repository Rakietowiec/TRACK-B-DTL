"""Step 5: filling in where there is no working camera, tested by hiding cameras.

The brief's first task: what is the speed where no camera is working (a camera that went dark, or
a road that never had one)? There is no truth on unobserved roads, so the test hides a camera
that does work: its readings on a scored day are taken away, the methods estimate them from
everything else, and the hidden readings are the truth. Two ways of hiding:

  the camera alone     as when one camera goes offline; a second camera at the same site stays
  its whole site       every camera at the site hidden: the honest test for "a place without
                       cameras", since cameras at one site see nearly the same traffic

Methods, for each 5-minute bin of the hidden day:

  leg baseline         the brief's: speed interpolated along a road leg between the two end
                       cameras of each route past the camera's spot, averaged over the routes
                       whose ends report (raw speeds, as the production map does). The position
                       along a route is taken from the straight-line distances to its two ends;
                       the data has no drive times. Also without routes that end at a D11 camera
  own pattern          the hidden camera's day-type profile from its own past: what an offline
                       camera's history says, and nothing from anyone else
  pattern x level of   the pattern times how far the others are from their own patterns right now
    the route ends     (last hour): the leg baseline's idea in relative units,
    its family         or the other cameras of its family (D10),
    all cameras        or all other cameras.
                       "in full" applies the others' level as it is; "weighted" applies the share
                       of it that carried over on the earlier scored days (one number, refitted
                       before each day)

The first is the only one that needs no history of the hidden camera, so it is the only one that
applies to a road that never had a camera. The others are for a camera that went dark.

Error: mean absolute error / camera median, %, over the hidden camera's clean readings on the 13
scored days (4-16 Oct); patterns and weights use earlier days only. The camera families and the
D11 list do not: they are those judged on all training weeks (Bench.family, Bench.unusable), a
known, accepted look-ahead; the families enter the "pattern x family" rows only. Six hours
after a camera goes dark its last own readings are worth little (Step 4), so "dark all day" is
the case tested here; the first hours after it goes dark are the forecast model's job.

Usage:  python analysis/step5_fill_in/step5_fillin.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np
import pandas as pd

import model
from evaluate import Bench
from load import load_static
from step3_legs import distance_to_line, read_legs

NEAR_M = 30.0                  # a camera within this distance of a leg counts as on it
CLIP = (0.25, 4.0)


def geometry(track_b_dir, cams):
    """For each camera: the routes past its spot that don't end at it, with its position (0..1)
    between their ends; and its site."""
    static = load_static(track_b_dir, "cameras").set_index("camera_code")

    def lookup(code, column):
        parts = [c for c in code.split("+") if c in static.index]
        values = static.loc[parts, column]
        return values.mean() if column in ("x_m", "y_m") else values.iloc[0]

    xy = {c: np.array([lookup(c, "x_m"), lookup(c, "y_m")], float) for c in cams}
    site = {c: lookup(c, "site") for c in cams}
    _, routes, shapes = read_legs(track_b_dir)
    past = {}
    for c in cams:
        dist = {lid: distance_to_line(xy[c], pts) for lid, pts in shapes.items()}
        lid = min(dist, key=dist.get)
        rows = []
        if dist[lid] <= NEAR_M:
            for a, b in routes.loc[routes.leg == lid, ["from", "to"]].itertuples(index=False):
                if c not in (a, b) and a in xy and b in xy:
                    da, db = np.hypot(*(xy[c] - xy[a])), np.hypot(*(xy[c] - xy[b]))
                    rows.append((a, b, da / max(da + db, 1e-9)))
        past[c] = rows
    return past, site


def along_routes(values, routes, index, banned):
    """Interpolate `values` (bins, cameras) along each route past the spot, average over the routes
    whose two ends have a value. Returns (bins,), NaN where no route is active."""
    total, count = np.zeros(len(values)), np.zeros(len(values))
    for a, b, pos in routes:
        if a in banned or b in banned:
            continue
        va, vb = values[:, index[a]], values[:, index[b]]
        ok = np.isfinite(va) & np.isfinite(vb)
        total += np.where(ok, va + pos * (vb - va), 0.0)
        count += ok
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    bench = Bench(track_b_dir)
    cams, index = bench.cams, {c: j for j, c in enumerate(bench.cams)}
    past, site = geometry(track_b_dir, cams)
    d16 = {c for c, bad in zip(cams, bench.unusable) if bad}
    truth_all = bench.truth[("speed", "clean")]
    scale = bench.scale["speed"]
    family = bench.family
    methods = ["leg baseline", "leg baseline, no D11 ends", "own pattern",
               "pattern x route ends, in full", "pattern x route ends, weighted",
               "pattern x family, in full", "pattern x family, weighted",
               "pattern x all cameras, in full", "pattern x all cameras, weighted"]
    shared = ("route ends", "family", "all cameras")
    results = {mode: {m: {} for m in methods} for mode in ("camera", "site")}
    used_weights = {mode: {k: [] for k in shared} for mode in ("camera", "site")}
    history = {mode: {k: ([], []) for k in shared} for mode in ("camera", "site")}

    for d in bench.scored_days:
        day = bench.day(d)
        rows = np.arange(day.start, day.end)
        P = model.patterns(np.where(day.low, np.nan, day.speed), day.local, day.start, day.end - day.start)   # every camera's pattern
        y, p, n = model.window(model.sums(day.speed[:day.end], P), rows - 11, rows + 1)                      # the last hour, this bin included
        level = np.where(n >= 3, y / np.where(p > 0, p, np.nan), np.nan).clip(*CLIP)                         # (288, cameras): others' state now
        raw_now = day.raw_speed[rows]
        truth = truth_all[rows]
        for mode in ("camera", "site"):
            weights = {}
            for k in shared:
                x, t = (np.concatenate(v) if v else np.array([]) for v in history[mode][k])
                weights[k] = float((x * t).sum() / max((x * x).sum(), 1e-9)) if len(x) >= 500 else 0.0
                used_weights[mode][k].append(weights[k])
            for c in cams:
                j = index[c]
                if c in d16 or not np.isfinite(truth[:, j]).any() or not np.isfinite(P[rows, j]).any():
                    continue
                hidden = {x for x in cams if x == c or (mode == "site" and site[x] == site[c])}
                others = np.array([x not in hidden and x not in d16 for x in cams])
                pattern = P[rows, j]
                levels = {"route ends": along_routes(level, past[c], index, hidden | d16),
                          "family": np.where(np.isfinite(level[:, others & (family == family[j])]).sum(axis=1) >= 3,
                                             np.nanmean(level[:, others & (family == family[j])], axis=1), np.nan),
                          "all cameras": np.where(np.isfinite(level[:, others]).sum(axis=1) >= 3, np.nanmean(level[:, others], axis=1), np.nan)}
                est = {"leg baseline": along_routes(raw_now, past[c], index, hidden),
                       "leg baseline, no D11 ends": along_routes(raw_now, past[c], index, hidden | d16),
                       "own pattern": pattern}
                departure = truth[:, j] / pattern - 1
                for k, lv in levels.items():
                    est[f"pattern x {k}, in full"] = pattern * lv
                    est[f"pattern x {k}, weighted"] = pattern * (1 + weights[k] * (lv - 1))
                    ok = np.isfinite(lv) & np.isfinite(departure)
                    history[mode][k][0].append(lv[ok] - 1)
                    history[mode][k][1].append(departure[ok].clip(CLIP[0] - 1, CLIP[1] - 1))
                for m, e in est.items():
                    results[mode][m].setdefault(c, []).append(np.abs(e - truth[:, j]) / scale[j] * 100)

    def table(mode, chosen):
        """Mean and median over cameras of each camera's mean error, on the bins where every chosen
        method has an estimate; cameras with less than a day of such bins are left out."""
        errors, n_bins = {m: [] for m in chosen}, 0
        for c in cams:
            if not all(c in results[mode][m] for m in chosen):
                continue
            e = {m: np.concatenate(results[mode][m][c]) for m in chosen}
            ok = np.all([np.isfinite(e[m]) for m in chosen], axis=0)
            if ok.sum() < 288:
                continue
            n_bins += int(ok.sum())
            for m in chosen:
                errors[m].append(e[m][ok].mean())
        return {m: (np.mean(v), np.median(v)) for m, v in errors.items()}, len(errors[chosen[0]]), n_bins

    print(f"hidden-camera test, speed, 5-minute bins, {bench.scored_days[0]:%d %b} to {bench.scored_days[-1]:%d %b}. "
          "Error: mean absolute error / camera median, %; mean over cameras (median over cameras in brackets).")
    with_routes = [c for c in cams if past[c]]
    print(f"cameras within {NEAR_M:.0f} m of a leg that has a route past them not ending at them: {len(with_routes)} of {len(cams)}")
    for mode, label in (("camera", "the camera alone hidden"), ("site", "its whole site hidden")):
        print(f"\n=== {label}")
        for title, chosen in (("where the leg baseline has a value (all methods on the same bins)", methods),
                              ("all cameras with usable speed (methods that need no route)", [m for m in methods if "leg" not in m and "route" not in m])):
            scores, n_cams, n_bins = table(mode, chosen)
            print(f"  {title}: {n_cams} cameras, {n_bins} bins")
            for m in chosen:
                print(f"    {m:34s} {scores[m][0]:6.1f}  ({scores[m][1]:.1f})")
        print("    weights used (share of the others' level carried over; first and last scored day with one): "
              + "  ".join(f"{k} {next((w for w in v if w), 0):.2f} -> {v[-1]:.2f}" for k, v in used_weights[mode].items()))


if __name__ == "__main__":
    main(sys.argv[1])
