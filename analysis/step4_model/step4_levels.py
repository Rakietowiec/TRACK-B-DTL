"""Step 4: levels on top of the pattern (D21), on the bench (evaluate.py, D18).

The forecast for hour h ahead is

    pattern x (1 + a_h + sum over levels of b_h,level x (level - 1) + c_h x (family term - 1))

  level         the camera's traffic over the last 1, 3, 12 or 24 hours, divided by its pattern
                over the same bins (1 = exactly as usual)
  family term   the average 1-hour level of the other cameras of the camera's family (D10).
                The "family term" and the "per family" versions used Day.family, the list known
                at the time (it lags the true list by days), not the list judged on all weeks
  a, b, c       one set per hour ahead, fitted on the days before the scored day; errors are
                counted in units of the camera's median (of its cleaned readings so far). Common to
                all cameras, or a set per camera: the camera's own fit pulled towards the common
                one (a ridge regression on what the common weights leave; with pull 1 the common
                weights count as much as the camera's own data)

The weights are what "fades with the horizon" means: b near 1 says the level carries over in
full, b near 0 says it tells nothing about that hour. For the days before the scored day the
pattern of each day is built from the other days (leave one day out), so a day's own departure
is not hidden inside its pattern; for the scored day it is the pattern of all earlier days.

Versions compared, each on all 13 scored days:
  pattern                    the baseline to beat (Step 3)
  1 h level                  the fast level alone
  1 h + 24 h levels          fast and slow (D21)
  1 h + 24 h + family        D21 in full
  1, 3, 12, 24 h levels      the plain regression on levels: the competitor (review)
  1, 3, 12, 24 h + family
  1 h + 24 h, per family     the weights fitted separately for the two camera families
  1 h + 24 h, per camera     a set of weights per camera, pull 1; also with pull 0.25 and 4,
                             to see whether the strength matters
  ..., Huber / median        the common and the per-camera fit with a robust cost instead of
                             least squares (D15): Huber's, and the absolute error (the median
                             fit, on 5,000 sampled rows because it is slow)
  per camera, Huber          the model (D21)
  boosted trees              the same inputs and the hour of day, no formula (the outside check,
                             D1)

Second version (the first is archive/step4_levels_v1.py): fits through scikit-learn, the robust
costs, the pull strengths, and what the per-camera weights do camera by camera.

Usage:  python analysis/step4_model/step4_levels.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge

from evaluate import HOURS, STEPS, Bench, fitted_profile
from step3_baselines import pattern, show
from tables import usual_pattern

WINDOWS = {"1 h": 12, "3 h": 36, "12 h": 144, "24 h": 288}      # in 5-minute bins
CLIP = (0.25, 4.0)             # a level or a forecast outside a quarter to four times the pattern is cut back
TWO = ["1 h", "24 h"]
VERSIONS = {"1 h level": dict(names=["1 h"]),
            "1 h + 24 h levels": dict(names=TWO),
            "1 h + 24 h + family": dict(names=TWO, with_family=True),
            "1, 3, 12, 24 h levels": dict(names=list(WINDOWS)),
            "1, 3, 12, 24 h + family": dict(names=list(WINDOWS), with_family=True),
            "1 h + 24 h, per family": dict(names=TWO, by="family"),
            "1 h + 24 h, per camera": dict(names=TWO, by="camera"),
            "per camera, pull 0.25": dict(names=TWO, by="camera", pull=0.25),
            "per camera, pull 4": dict(names=TWO, by="camera", pull=4.0),
            "1 h + 24 h, Huber": dict(names=TWO, loss="huber"),
            "1 h + 24 h, median": dict(names=TWO, loss="median"),
            "per camera, Huber": dict(names=TWO, by="camera", loss="huber"),
            "boosted trees": dict(names=list(WINDOWS), with_family=True, trees=True)}
PER_CAMERA, MODEL = "1 h + 24 h, per camera", "per camera, Huber"
_prepared, weights, camera_weights = {}, {}, {}


def solve(A, z, loss):
    """The weights that fit z = A x weights best, under one of three costs."""
    if loss == "squares":
        return np.linalg.lstsq(A, z, rcond=None)[0]
    if loss == "huber":                     # squares for small errors, absolute for large ones
        return HuberRegressor(fit_intercept=False, alpha=0.0, max_iter=1000).fit(A, z).coef_
    pick = np.random.default_rng(0).choice(len(z), min(len(z), 5000), replace=False)
    return QuantileRegressor(quantile=0.5, alpha=0.0, fit_intercept=False, solver="highs").fit(A[pick], z[pick]).coef_


def pulled(a, left, loss, pull):
    """One camera's correction to the common weights: fitted on what the common weights leave
    (`left`), with a penalty on the correction. Each column is scaled to unit length first, so
    that with pull 1 the penalty weighs as much as the camera's own data, weight by weight."""
    norm = np.sqrt((a ** 2).sum(axis=0))
    norm[norm == 0] = 1.0
    if loss == "huber":
        fit = HuberRegressor(fit_intercept=False, alpha=pull / max(np.std(left), 1e-9), max_iter=1000)
    else:
        fit = Ridge(alpha=pull, fit_intercept=False)
    return fit.fit(a / norm, left).coef_ / norm


def prepare(day):
    """What every version needs for one scored day, worked out once: per variable the readings to
    take levels from and the pattern at every row (leave-one-day-out before the scored day, the
    pattern of all earlier days from it on, six hours past its end)."""
    if day.day not in _prepared:
        past, n = day.local[:day.start], day.volume.shape[1]
        frame = lambda x: pd.DataFrame(x[:day.start], index=past, columns=list(range(n)))
        later = pd.date_range(day.local[day.start], periods=day.end - day.start + STEPS, freq="5min")
        speed_usual = np.where(day.low, np.nan, day.speed)             # patterns are fitted without the low episodes (D14)
        out = {v: np.vstack([usual_pattern(frame(t), past).to_numpy(), fitted_profile(frame(t), past)(later)])
               for v, t in (("volume", day.usual), ("speed", speed_usual))}
        out["raw speed"] = fitted_profile(frame(day.raw_speed), past)(later)   # what the D11 cameras report
        _prepared[day.day] = out
    return _prepared[day.day]


def sums(Y, P):
    """Running totals of the readings, of the pattern where there is a reading, and of the number
    of readings, so that any window's total is one subtraction."""
    Y = Y[:len(P)]
    ok = np.isfinite(Y) & np.isfinite(P[:len(Y)]) & (P[:len(Y)] > 0)
    zero = np.zeros((1, Y.shape[1]))
    return [np.vstack([zero, np.cumsum(np.where(ok, x, 0.0), axis=0)]) for x in (Y, P[:len(Y)], ok)]


def window(S, a, b):
    """Totals over rows a to b-1, for arrays of row numbers: readings, pattern, count."""
    a, b = np.clip(a, 0, len(S[0]) - 1), np.clip(b, 0, len(S[0]) - 1)
    return [c[b] - c[a] for c in S]


def features(S, T, family, names, with_family):
    """For origins T: (origins, cameras, features) of level - 1. A level with too few readings
    takes the next longer one; the longest falls back to 1 (as usual)."""
    level, longer = {}, None
    for name in reversed(list(WINDOWS)):
        w = WINDOWS[name]
        y, p, n = window(S, T - w, T)
        L = np.where(n >= max(3, w // 8), y / np.where(p > 0, p, np.nan), np.nan).clip(*CLIP)
        if name == "1 h":
            own = L
        level[name] = np.where(np.isnan(L), 1.0 if longer is None else longer, L)
        longer = level[name]
    X = [level[name] - 1 for name in names]
    if with_family:
        shared = np.zeros_like(own)
        for g in (True, False):
            m = family == g
            x = own[:, m]
            has = np.isfinite(x)
            total, count = np.where(has, x, 0).sum(axis=1, keepdims=True), has.sum(axis=1, keepdims=True)
            others = (total - np.where(has, x, 0)) / np.maximum(count - has, 1)
            shared[:, m] = np.where(count - has >= 3, others - 1, 0.0)        # fewer than 3 others: no shared term
        X.append(shared)
    return np.stack(X, axis=2)


def targets(S, T, h):
    """The mean reading and the mean pattern of hour h after origins T, where 6+ bins have a reading."""
    y, p, n = window(S, T + 12 * (h - 1), T + 12 * h)
    good = n >= 6
    return np.where(good, y / np.maximum(n, 1), np.nan), np.where(good, p / np.maximum(n, 1), np.nan)


def levels(names, with_family=False, by=None, pull=1.0, loss="squares", trees=False, label=None):
    """A forecaster for the bench: make(day) -> predict(t0)."""
    def make(day):
        prep = prepare(day)
        hour_marks = np.where((np.asarray(day.local[:day.start].minute) == 0))[0]
        T = hour_marks[(hour_marks >= 288) & (hour_marks + STEPS <= day.start)]          # origins to learn from
        model = {}
        for variable in ("volume", "speed"):
            Y, P = getattr(day, variable), prep[variable]
            S = sums(Y[:day.start], P)
            med = np.nanmedian(Y[:day.start], axis=0)
            X = features(S, T, day.family, names, with_family)
            if trees:
                rows, ys, ws = [], [], []
                hour = np.asarray(day.local[T].hour + day.local[T].minute / 60)
                for h in HOURS:
                    ty, tp = targets(S, T, h)
                    ok = np.isfinite(ty) & np.isfinite(med)[None, :]
                    extra = np.stack([np.broadcast_to(((hour + h - 0.5) % 24)[:, None], ok.shape), np.full(ok.shape, float(h))], axis=2)
                    rows.append(np.concatenate([X, extra], axis=2)[ok])
                    ys.append((ty / tp).clip(*CLIP)[ok] - 1)
                    ws.append((tp / med)[ok])
                model[variable] = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.1, max_leaf_nodes=15,
                                                                min_samples_leaf=50, random_state=0).fit(
                    np.vstack(rows), np.concatenate(ys), sample_weight=np.concatenate(ws))
                continue
            beta, common = np.zeros((len(HOURS), Y.shape[1], X.shape[2] + 1)), []
            for i, h in enumerate(HOURS):
                ty, tp = targets(S, T, h)
                ok = np.isfinite(ty) & np.isfinite(med)[None, :]
                cam = np.nonzero(ok)[1]
                size = (tp / med)[ok]                                          # the hour's usual traffic, in camera medians
                A = np.column_stack([np.ones(ok.sum()), X[ok]]) * size[:, None]
                z = ((ty / tp).clip(*CLIP)[ok] - 1) * size
                common.append(solve(A, z, loss))
                beta[i] = common[-1]
                if by == "family":
                    for g in (True, False):
                        rows = day.family[cam] == g
                        if rows.sum() >= 500:
                            beta[i, day.family == g] = solve(A[rows], z[rows], loss)
                elif by == "camera":
                    left = z - A @ common[-1]
                    for c in np.unique(cam):
                        beta[i, c] = common[-1] + pulled(A[cam == c], left[cam == c], loss, pull)
            model[variable] = beta                                             # (hours, cameras, 1 + features)
            weights[(label, variable, day.day)] = np.array(common)
            camera_weights[(label, variable, day.day)] = beta

        def predict(t0):
            out = {}
            for variable in ("volume", "speed"):
                Y, P = getattr(day, variable), prep[variable]
                x = features(sums(Y[:t0], P), np.array([t0]), day.family, names, with_family)[0]      # (cameras, features)
                if trees:
                    hour = day.local[t0].hour + day.local[t0].minute / 60
                    ratio = np.stack([1 + model[variable].predict(np.column_stack(
                        [x, np.full(len(x), (hour + h - 0.5) % 24), np.full(len(x), float(h))])) for h in HOURS])
                else:
                    ratio = 1 + model[variable][:, :, 0] + (model[variable][:, :, 1:] * x[None]).sum(axis=2)   # (hours, cameras)
                out[variable] = P[t0:t0 + STEPS] * np.repeat(ratio.clip(*CLIP), 12, axis=0)
            raw = prep["raw speed"][t0 - day.start:t0 - day.start + STEPS]
            out["speed_reported"] = np.where(np.isnan(out["speed"]), raw, out["speed"])
            return out
        return predict
    return make


def show_differences(bench, fc, pairs, variable, cameras=None, network=False):
    for a, b in pairs:
        mean, se = bench.difference(fc, a, b, variable, cameras=cameras, network=network)
        print(f"  {a:24s} minus {b:24s} " + "  ".join(f"{h} {mean[h]:+.2f} ± {se[h]:.2f}" for h in mean.index))


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    bench = Bench(track_b_dir)
    fc = {"pattern": bench.run(pattern)}
    for label, options in VERSIONS.items():
        fc[label] = bench.run(levels(label=label, **options))
    usable = ~np.asarray(bench.unusable)
    print(f"scored days: {bench.scored_days[0]:%d %b} to {bench.scored_days[-1]:%d %b}, {len(bench.origins)} origins. "
          "Error: mean absolute error / camera median, %, mean over cameras, by hour ahead.")

    print("\n=== A. What the cameras report, hourly means")
    show("volume, 50 cameras", bench.score(fc, "volume", "reported", hourly=True))
    show("speed, the 44 cameras with usable speed", bench.score(fc, "speed", "reported", cameras=usable, hourly=True))
    short = {k: fc[k] for k in ("pattern", "1 h + 24 h levels", PER_CAMERA, MODEL, "boosted trees")}
    print("\n=== B. The same on 5-minute bins")
    show("volume", bench.score(short, "volume", "reported"))
    show("speed, 44 cameras", bench.score(short, "speed", "reported", cameras=usable))
    print("\n=== C. Clean bins, hourly means")
    show("volume", bench.score(short, "volume", "clean", hourly=True))
    show("speed, 44 cameras", bench.score(short, "speed", "clean", cameras=usable, hourly=True))
    print("\n=== D. Network level (D24), hourly means: error as % of the index")
    show("volume index", bench.score_network(fc, "volume", hourly=True))
    show("speed index", bench.score_network(fc, "speed", hourly=True))

    print("\n=== E. Is a difference real? Day by day, hourly means of what the cameras report: mean ± standard error")
    print("    over the 13 days, in points of error (negative: the first is better)")
    two = "1 h + 24 h levels"
    pairs = [("1 h level", "pattern"), (two, "1 h level"), ("1 h + 24 h + family", two),
             ("1, 3, 12, 24 h levels", two), ("1, 3, 12, 24 h + family", "1, 3, 12, 24 h levels"),
             ("1 h + 24 h, per family", two), (PER_CAMERA, two), ("per camera, pull 0.25", PER_CAMERA), ("per camera, pull 4", PER_CAMERA),
             ("1 h + 24 h, Huber", two), ("1 h + 24 h, median", two), (MODEL, PER_CAMERA),
             ("boosted trees", MODEL), (MODEL, "pattern")]
    for variable, cams in (("volume", None), ("speed", usable)):
        print(f" {variable}, cameras:")
        show_differences(bench, fc, pairs, variable, cameras=cams)
        print(f" {variable}, network level:")
        show_differences(bench, fc, pairs, variable, network=True)

    print("\n=== F. By family: what the cameras report, hourly means")
    some = {k: fc[k] for k in ("pattern", two, MODEL)}
    for label, sel in [("with the dropout", bench.family), ("without", ~bench.family)]:
        show(f"volume, cameras {label}", bench.score(some, "volume", "reported", cameras=sel, hourly=True))
        show(f"speed, usable cameras {label}", bench.score(some, "speed", "reported", cameras=sel & usable, hourly=True))

    print("\n=== G. The fitted common weights, by hour ahead (fit for the last scored day: all days before 16 Oct)")
    last = bench.scored_days[-1]
    hours = [f"{h} h" for h in HOURS]
    for label in ("1 h + 24 h levels", "1, 3, 12, 24 h + family"):
        options = VERSIONS[label]
        names = ["shift"] + options["names"] + (["family"] if options.get("with_family") else [])
        for variable in ("volume", "speed"):
            show(f"{label}: {variable}", pd.DataFrame(weights[(label, variable, last)], index=hours, columns=names).T.round(2))
    print("\n    how much they move from one scored day's fit to the next (1 h + 24 h levels, 3 hours ahead):")
    for variable in ("volume", "speed"):
        w = np.array([weights[(two, variable, d)][2] for d in bench.scored_days])
        print(f"      {variable}: " + "  ".join(f"{n} {w[:, i].min():+.2f} to {w[:, i].max():+.2f}" for i, n in enumerate(["shift", "1 h", "24 h"])))

    print("\n=== H. Weights per camera: who gains? Hourly means of what the cameras report, 3 hours ahead,")
    print("    weights per camera minus common weights (both least squares), camera by camera (points)")
    for variable, cams in (("volume", None), ("speed", usable)):
        each = bench.score({k: fc[k] for k in (two, PER_CAMERA)}, variable, "reported", cameras=cams, hourly=True, by_camera=True)
        gain = (each[PER_CAMERA]["3 h"] - each[two]["3 h"]).dropna().sort_values()
        print(f"  {variable}: better by 0.05+ on {(gain < -0.05).sum()} cameras, worse on {(gain > 0.05).sum()}, the same on "
              f"{(gain.abs() <= 0.05).sum()}; mean {gain.mean():+.2f}, median {gain.median():+.2f}, mean without the three most helped {gain.iloc[3:].mean():+.2f}")
        w = camera_weights[(PER_CAMERA, variable, last)][2]                      # 3 hours ahead: (cameras, shift / 1 h / 24 h)
        c0 = weights[(two, variable, last)][2]
        print(f"    common weights at 3 hours: shift {c0[0]:+.2f}, 1 h {c0[1]:.2f}, 24 h {c0[2]:.2f}")
        for title, chosen in (("most helped", gain.index[:4]), ("most hurt", gain.index[-2:])):
            for cam in chosen:
                j = bench.cams.index(cam)
                print(f"    {title}: {cam:16s} {gain[cam]:+.1f}  ({each[two].loc[cam, '3 h']:.1f} -> {each[PER_CAMERA].loc[cam, '3 h']:.1f})   "
                      f"its weights: shift {w[j, 0]:+.2f}, 1 h {w[j, 1]:.2f}, 24 h {w[j, 2]:.2f}")
        spread = np.nanpercentile(np.where(np.isfinite(bench.scale[variable])[:, None] & (cams if cams is not None else np.ones(len(bench.cams), bool))[:, None], w, np.nan), [10, 50, 90], axis=0)
        print("    across cameras (10th, 50th, 90th percentile): " + "  ".join(
            f"{n} {spread[0, i]:+.2f} / {spread[1, i]:+.2f} / {spread[2, i]:+.2f}" for i, n in enumerate(["shift", "1 h", "24 h"])))


if __name__ == "__main__":
    main(sys.argv[1])
