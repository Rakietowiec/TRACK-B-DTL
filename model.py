"""The forecast model (D21): pattern x two levels, weights per camera, Huber's cost.

For hour h ahead (h = 1 .. 6) and each camera:

    forecast = pattern x (1 + shift + b x (1-hour level - 1) + c x (24-hour level - 1))

  pattern   the day-type profile (D20) of the days before the forecast
  level     the camera's readings over the last 1 or 24 hours divided by its pattern over the
            same bins (1 = exactly as usual). With too few readings a level takes the next
            longer one (1, 3, 12, 24 hours), and the longest falls back to 1
  shift, b, c   fitted per hour ahead on the history: every past full hour is treated as if a
            forecast had been made there. These are fitted values, not forecasts made at the
            time: the pattern of a past day is built from the other days (later ones included)
            and the readings are the ones cleaned with hindsight. First common to all cameras,
            then a correction per camera on what the common weights leave, with a penalty that
            makes the common weights count about as much as the camera's own data (exactly so
            for least squares; approximately with Huber's cost). Both with Huber's cost (D15).
            Errors are counted in units of the camera's median (of its cleaned readings so far;
            the score uses its first-week median)

This file holds the model only. step4_levels.py compares it with the alternatives on the bench
and holds the same arithmetic with options; `python model.py <track_b dir>` checks that the two
give the same forecasts.

    fitted = fit(readings, usual, local, start)        # everything before row `start`
    forecast = predict(fitted, readings, t0)           # 72 bins x cameras, from row t0 >= start
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from tables import HOLIDAYS, daily_profile, usual_pattern

STEPS = 72                                   # six hours of 5-minute bins
HOURS = range(1, 7)
WINDOWS = {"1 h": 12, "3 h": 36, "12 h": 144, "24 h": 288}      # levels, in bins; the model uses the first and the last
USED = ("1 h", "24 h")
CLIP = (0.25, 4.0)                           # levels and forecasts are kept within a quarter to four times the pattern
PULL = 1.0                                   # the common weights count about as much as a camera's own data (exactly for least squares; Huber's cost: approximately)


def fitted_profile(table, local, holidays=HOLIDAYS):
    """Day-type profile fitted on `table`; returns f(times), holidays as weekend days (D9) and a
    camera's missing day type filled from its other day types."""
    prof = daily_profile(table, local, np.ones(len(local), bool), smooth_bins=3, exclude_dates=holidays)

    def at(times):
        out = prof(times).to_numpy().copy()
        hol = np.isin(np.asarray(times.date), list(holidays))
        if hol.any():
            out[hol] = prof(times[hol], as_type="weekend").to_numpy()
        return np.where(np.isnan(out), prof(times, as_type="any").to_numpy(), out)

    return at


def patterns(usual, local, start, rows_after):
    """The pattern at every row: before `start`, each day's pattern built from the other days
    (leave one day out), so that a day's own departure is not hidden inside its pattern; from
    `start` on, for `rows_after` rows, the pattern of all the days before `start`."""
    past = local[:start]
    frame = pd.DataFrame(usual[:start], index=past, columns=list(range(usual.shape[1])))
    later = pd.date_range(local[start - 1], periods=rows_after + 1, freq="5min")[1:]
    return np.vstack([usual_pattern(frame, past).to_numpy(), fitted_profile(frame, past)(later)])


def sums(Y, P):
    """Running totals of the readings, of the pattern where there is a reading, and of the number
    of readings, so that any window's total is one subtraction."""
    n = min(len(Y), len(P))
    Y, P = Y[:n], P[:n]
    ok = np.isfinite(Y) & np.isfinite(P) & (P > 0)
    zero = np.zeros((1, Y.shape[1]))
    return [np.vstack([zero, np.cumsum(np.where(ok, x, 0.0), axis=0)]) for x in (Y, P, ok)]


def window(S, a, b):
    """Totals over rows a .. b-1, for arrays of row numbers: readings, pattern, count."""
    a, b = np.clip(a, 0, len(S[0]) - 1), np.clip(b, 0, len(S[0]) - 1)
    return [c[b] - c[a] for c in S]


def level_features(S, T):
    """For origins T: (origins, cameras, 2) of the 1-hour and the 24-hour level, each minus 1."""
    level, longer = {}, None
    for name in reversed(list(WINDOWS)):
        w = WINDOWS[name]
        y, p, n = window(S, T - w, T)
        L = np.where(n >= max(3, w // 8), y / np.where(p > 0, p, np.nan), np.nan).clip(*CLIP)
        level[name] = np.where(np.isnan(L), 1.0 if longer is None else longer, L)
        longer = level[name]
    return np.stack([level[name] - 1 for name in USED], axis=2)


def hour_targets(S, T, h):
    """The mean reading and the mean pattern of hour h after origins T, where 6+ bins have a reading."""
    y, p, n = window(S, T + 12 * (h - 1), T + 12 * h)
    good = n >= 6
    return np.where(good, y / np.maximum(n, 1), np.nan), np.where(good, p / np.maximum(n, 1), np.nan)


@dataclass
class Fitted:
    pattern: np.ndarray        # (rows, cameras): leave-one-day-out before `start`, forward after
    weights: np.ndarray        # (hours, cameras, 3): shift, weight of the 1-hour level, of the 24-hour level
    common: np.ndarray         # (hours, 3): the weights before the per-camera correction
    start: int
    origins: np.ndarray        # the past full hours the weights were fitted on, each treated as a forecast origin
    fitted_ratio: np.ndarray   # (hours, origins, cameras): fitted value / pattern at those origins


def huber(A, z, alpha=0.0):
    return HuberRegressor(fit_intercept=False, alpha=alpha, max_iter=1000).fit(A, z).coef_


def fit(readings, usual, local, start, rows_after=288 + STEPS, pull=PULL):
    """Fit patterns and weights on rows before `start`.

    readings   (rows, cameras) cleaned readings: what the levels are taken from
    usual      the same without the low episodes (D14): what the patterns are fitted on
    local      local time of every row (pandas DatetimeIndex)
    """
    P = patterns(usual, local, start, rows_after)
    marks = np.where(np.asarray(local[:start].minute) == 0)[0]
    T = marks[(marks >= 288) & (marks + STEPS <= start)]              # past origins: every full hour with a day behind it
    S = sums(readings[:start], P)
    med = np.nanmedian(readings[:start], axis=0)
    X = level_features(S, T)
    n_cams = readings.shape[1]
    weights, common = np.zeros((len(HOURS), n_cams, 3)), np.zeros((len(HOURS), 3))
    for i, h in enumerate(HOURS):
        ty, tp = hour_targets(S, T, h)
        ok = np.isfinite(ty) & (med > 0)[None, :]                      # a camera without a positive median (none, or 0) is left out and keeps the common weights
        if not ok.any():                                               # no usable rows at all (say, a data set without speed): weights 0, forecast = pattern
            continue
        cam = np.nonzero(ok)[1]
        size = (tp / med)[ok]                                          # the hour's usual traffic, in camera medians
        A = np.column_stack([np.ones(ok.sum()), X[ok]]) * size[:, None]
        z = ((ty / tp).clip(*CLIP)[ok] - 1) * size
        common[i] = huber(A, z)
        weights[i] = common[i]
        left = z - A @ common[i]
        for c in np.unique(cam):
            a, l = A[cam == c], left[cam == c]
            norm = np.sqrt((a ** 2).sum(axis=0))
            norm[norm == 0] = 1.0                                      # each column to unit length: the penalty then
            weights[i, c] += huber(a / norm, l, alpha=pull / max(np.std(l), 1e-9)) / norm   # weighs about like the camera's own data
    ratio = (1 + weights[:, None, :, 0] + (weights[:, None, :, 1:] * X[None]).sum(axis=3)).clip(*CLIP)
    return Fitted(pattern=P, weights=weights, common=common, start=start, origins=T, fitted_ratio=ratio)


def ratios(fitted, readings, t0):
    """Forecast / pattern for the six hours after row t0: (hours, cameras). Uses rows before t0 only."""
    x = level_features(sums(readings[:t0], fitted.pattern), np.array([t0]))[0]
    w = fitted.weights
    return (1 + w[:, :, 0] + (w[:, :, 1:] * x[None]).sum(axis=2)).clip(*CLIP)


def predict(fitted, readings, t0):
    """The forecast for rows t0 .. t0+71: (72, cameras)."""
    return fitted.pattern[t0:t0 + STEPS] * np.repeat(ratios(fitted, readings, t0), 12, axis=0)


def first_week_median(raw, local):
    """Per camera: the median reading over the first seven dates of the data (the bench's scale).
    A camera with no reading in those dates, or with a median of 0 there, takes its median over all
    the rows passed in instead: the scale is divided by and is the floor of the interval widths, and
    neither works with no value or with 0. (Still 0 or empty if that median is: no scale.)"""
    dates = np.asarray(local[:len(raw)].date)
    first = np.nanmedian(raw[dates < dates[0] + pd.Timedelta(days=7)], axis=0)
    return np.where(first > 0, first, np.nanmedian(raw, axis=0))


DROPOUT_DAYS = 3 * 288          # the dropout factor looks at the last three days
DEFAULT_DROPOUT_FACTOR = 0.05   # a dropout bin reads about 5% of the pattern (Step 2.1)


def dropout_factor(raw_volume, dropout, pattern, start):
    """Per camera: what a dropout bin reads as a share of the pattern. The median over the camera's
    flagged bins of the last three days, if it has 20 or more; else the median over the cameras
    that do; else 5%. (The bench's first rule took the median over all history and fell back on
    every flagged bin, including one-bin shared dips; the share drifts upwards, and the fallback
    gave 21% on the first two scored days.)"""
    lo = max(0, start - DROPOUT_DAYS)
    ratio = np.where(dropout[lo:start], raw_volume[lo:start] / np.where(pattern[lo:start] > 0, pattern[lo:start], np.nan), np.nan)
    count = np.isfinite(ratio).sum(axis=0)
    own = np.where(count >= 20, np.nanmedian(np.where(count[None, :] >= 20, ratio, 0.0), axis=0), np.nan)
    shared = np.nanmedian(own) if np.isfinite(own).any() else DEFAULT_DROPOUT_FACTOR
    return np.where(np.isfinite(own), own, shared)


def forecaster(day):
    """The model as a forecaster for the bench (evaluate.py)."""
    low_free_speed = np.where(day.low, np.nan, day.speed)
    after = day.end - day.start + STEPS
    fv = fit(day.volume, day.usual, day.local, day.start, after)
    day.dropout_factor = dropout_factor(day.raw_volume, day.dropout, fv.pattern, day.start)     # used by day.as_reported
    fs = fit(day.speed, low_free_speed, day.local, day.start, after)
    past = day.local[:day.start]
    raw = fitted_profile(pd.DataFrame(day.raw_speed[:day.start], index=past), past)   # what the D11 cameras report

    def at(t0):
        speed = predict(fs, day.speed, t0)
        times = pd.date_range(day.local[t0 - 1], periods=STEPS + 1, freq="5min")[1:]
        return {"volume": predict(fv, day.volume, t0), "speed": speed, "speed_reported": np.where(np.isnan(speed), raw(times), speed)}
    return at


def main(track_b_dir):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    import step4_levels
    from evaluate import Bench
    bench = Bench(track_b_dir)
    mine = bench.run(forecaster)
    theirs = bench.run(step4_levels.levels(names=["1 h", "24 h"], by="camera", loss="huber"))
    for key in mine:
        a, b = mine[key], theirs[key]
        same = (np.isnan(a) == np.isnan(b)).all()
        note = "  (differs by design: the dropout factor of the last three days)" if key == ("volume", "reported") else ""
        print(f"{key[0]:6s} {key[1]:10s} largest difference from step4_levels' model: {np.nanmax(np.abs(a - b)):.2e}   same gaps: {same}{note}")
    usable = ~np.asarray(bench.unusable)
    print(bench.score({"model": mine}, "volume", "reported", hourly=True).round(1).to_string())
    print(bench.score({"model": mine}, "speed", "reported", cameras=usable, hourly=True).round(1).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
