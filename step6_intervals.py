"""Step 6: intervals around the model's forecasts (D23), on the bench.

The brief asks for forecasts "with uncertainty" and names no format. Here: an 80% interval, the
range the reading should fall in 8 times out of 10 (its ends are the 10th and 90th percentiles).

Where an interval comes from: the residuals of the model's fit. When the weights are fitted
(model.py) every past full hour is treated as if a forecast had been made there, which gives a
fitted value and an outcome. These are not forecasts that were made at the time: the pattern of
a past day is built from the other days of the history (later days included), the readings are
the ones cleaned with hindsight, and the weights are fitted on these same cases. The error is
counted relative to the fitted value (with a floor of a tenth of the camera's median, so that
near-empty night bins don't blow it up), and the interval's ends are the 10th and 90th
percentiles of those errors in a group of similar cases (D15: observed quantiles, no normal
distribution). What "similar" should mean is the question:

  one for all                  one pair of ends per hour ahead and time of day, all cameras together
  per camera                   per camera and hour ahead
  per camera and time of day   per camera, hour ahead and six-hour block of the day
  normal                       the same grouping, but mean ± 1.28 standard deviations (the contrast for D15)
  + conformal, all cameras     the third, then widened or narrowed by what its own intervals on the last
  + conformal, per camera      7 days missed by (conformalised quantile regression), one correction per
                               hour ahead, or per camera and hour ahead
  + ..., each end              the same per camera, but the lower and the upper end each get their own
                               correction (so that 10% of readings fall below and 10% above)

The errors are those of what the cameras report: blind spells and edge bins are in, dropout bins
form their own group per camera, and the six D11 cameras' speed has intervals around its raw
pattern. Network level: the same idea on the index's own residuals (the index of the fitted
values against the index of the cleaned readings, at the same past full hours).

The volume intervals are around the reported volume the model and forecast.py give: the
underlying forecast times model.dropout_factor (the last three days) in the dropout bins.

Scores, by hour ahead: coverage (should be 80%), width in % of the camera's median (narrower is
better at equal coverage), and the interval score (width plus a penalty of 10 times the miss
for readings outside; lower is better).

Usage:  python step6_intervals.py data/DTL_phase2_data/track_b
        python step6_intervals.py data/DTL_phase2_data/track_b --final      the final test on 17-23 Oct (D17); it loads
                                                                            the final week, so run it only when the code is frozen
        python step6_intervals.py data/DTL_phase2_data/track_b --rehearse   the same code path a week earlier, on training data
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
from datetime import date
import sys
import warnings

import numpy as np
import pandas as pd

import model
from evaluate import Bench, index_members

Q = (0.1, 0.9)
Z = 1.2816                     # the normal distribution's 90th percentile
BLOCKS = 4                     # six-hour blocks of the day
MIN = 30                       # fewer cases (past full hours) than this in a group: use the wider group
FLOOR = 0.1                    # errors are counted relative to max(forecast, a tenth of the camera's median)
MEMORY = 7 * 288               # the conformal correction looks at the last 7 days
BASIC = ("one for all", "per camera", "per camera and time of day", "normal")
VARIANTS = BASIC + ("+ conformal, all cameras", "+ conformal, per camera", "+ conformal, per camera, each end")
BASE = "per camera and time of day"


def positive(x):
    """x, empty where it is not above 0. A camera whose median is 0 has no floor, so max(forecast, floor) is 0
    where its forecast is 0: an error can't be counted relative to that, and the case is left out."""
    return np.where(x > 0, x, np.nan)


def corrected(lo, hi, below, above):
    """The base interval lo..hi with a correction added at each end (negative: narrower). A correction
    never shrinks an interval past zero width: where the ends would cross, both become the base
    interval's midpoint. The point forecast is not forced inside (a group whose residuals are all
    of one sign has both ends on one side of it). Neither end is below zero, and the upper end is
    never below the lower: 0 <= low <= high wherever both are numbers."""
    low, high = lo - below, hi + above
    crossed = low > high
    middle = (lo + hi) / 2
    low = np.maximum(np.where(crossed, middle, low), 0)
    return np.stack([low, np.fmax(np.where(crossed, middle, high), low)])


def tables(u, block):
    """Interval ends for one hour ahead. u: (cases, bins, cameras) relative errors, block:
    (cases, bins) block of the day. Returns {variant: (blocks, cameras, 2)}."""
    flat, b = u.reshape(-1, u.shape[-1]), block.reshape(-1)
    n_cams = flat.shape[1]
    everything = np.nanquantile(flat, Q) if np.isfinite(flat).any() else np.array([0.0, 0.0])
    count = np.isfinite(flat).sum(axis=0)
    camera = np.where((count >= MIN)[:, None], np.nanquantile(flat, Q, axis=0).T, everything[None])
    m, s = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
    camera_normal = np.where((count >= MIN)[:, None], np.stack([m - Z * s, m + Z * s], axis=1), everything[None])
    out = {k: np.empty((BLOCKS, n_cams, 2)) for k in BASIC}
    out["per camera"][:] = camera[None]
    for k in range(BLOCKS):
        part = flat[b == k]
        n = np.isfinite(part).sum(axis=0)
        enough = (n >= MIN)[:, None]
        out["one for all"][k] = np.nanquantile(part, Q) if n.sum() >= MIN else everything
        if n.max(initial=0) == 0:
            out["per camera and time of day"][k], out["normal"][k] = camera, camera_normal
            continue
        out["per camera and time of day"][k] = np.where(enough, np.nanquantile(part, Q, axis=0).T, camera)
        m, s = np.nanmean(part, axis=0), np.nanstd(part, axis=0)
        out["normal"][k] = np.where(enough, np.stack([m - Z * s, m + Z * s], axis=1), camera_normal)
    return out


def intervals():
    """The model with intervals, as a forecaster for the bench. It remembers its own intervals from
    one scored day to the next, for the conformal correction."""
    memory = []                                   # per past origin: rows, and per variable the base interval

    def make(day):
        start, after, n_cams = day.start, day.end - day.start + model.STEPS, day.volume.shape[1]
        hour_of_row = np.asarray(day.local.hour)
        offsets = np.arange(12)
        raw = {"volume": day.raw_volume, "speed": day.raw_speed}
        dates = np.asarray(day.local.date)
        scale = {v: model.first_week_median(raw[v], day.local) for v in raw}   # first-week medians, as the bench scores
        fits = {"volume": model.fit(day.volume, day.usual, day.local, start, after),
                "speed": model.fit(day.speed, np.where(day.low, np.nan, day.speed), day.local, start, after)}
        # the dropout factor by the model's rule (the last three days), as model.forecaster and forecast.with_factor set it, not the bench's first rule
        day.dropout_factor = model.dropout_factor(day.raw_volume, day.dropout, fits["volume"].pattern, start)
        raw_speed_pattern = model.patterns(day.raw_speed, day.local, start, after)
        reported_pattern = {"volume": fits["volume"].pattern,
                            "speed": np.where(np.isnan(fits["speed"].pattern), raw_speed_pattern, fits["speed"].pattern)}
        T = fits["volume"].origins
        ends, drop_ends, net = {}, {}, {}
        for v in ("volume", "speed"):
            F, P = fits[v], reported_pattern[v]
            floor = FLOOR * scale[v]
            member = np.stack([index_members(raw[v], t, raw["volume"], dates) for t in T])[:, None, :]    # the index's cameras at each past origin (D24)
            ratio = np.where(np.isnan(F.fitted_ratio), 1.0, F.fitted_ratio)          # 1 where there is no fitted ratio (no case on the training weeks: the D11 cameras get the common weights, ratio 0.9997-1.0011)
            dropped = day.dropout[:start] if v == "volume" else np.zeros((start, n_cams), bool)
            in_dropout = []
            for i, h in enumerate(model.HOURS):
                R = T[:, None] + 12 * (h - 1) + offsets                                # (origins, 12): rows of hour h
                yhat = P[R] * ratio[i][:, None, :]
                yhat = np.where(dropped[R], yhat * day.dropout_factor, yhat)
                y = raw[v][R]
                u = (y - yhat) / positive(np.maximum(yhat, floor))
                block = hour_of_row[R] // 6
                ends[(v, 5, h)] = tables(np.where(dropped[R], np.nan, u), block)
                in_dropout.append(np.where(dropped[R], u, np.nan).reshape(-1, n_cams))
                whole = np.isfinite(y).all(axis=1) & np.isfinite(yhat).all(axis=1)
                yh, fh = y.mean(axis=1), yhat.mean(axis=1)
                ends[(v, 60, h)] = tables(np.where(whole, (yh - fh) / positive(np.maximum(fh, floor)), np.nan)[:, None, :], block[:, 6:7])
                # network level (D24): the index over the cameras that reported in the hour before the origin
                # and have a fitted value, against the same average of the clean readings of those that have one
                clean, under = getattr(day, v)[R] / scale[v], F.pattern[R] * F.fitted_ratio[i][:, None, :] / scale[v]
                inside = member & np.isfinite(under)
                both = inside & np.isfinite(clean)
                k = both.sum(axis=2)
                truth = np.where(both, clean, 0).sum(axis=2) / np.maximum(k, 1)
                index = np.where(inside, under, 0).sum(axis=2) / np.maximum(inside.sum(axis=2), 1)
                un = np.where(k >= 10, truth / index - 1, np.nan)                      # (origins, 12)
                net[(v, 5, h)] = np.array([np.nanquantile(un[block == b], Q) if np.isfinite(un[block == b]).sum() >= MIN
                                           else np.nanquantile(un, Q) for b in range(BLOCKS)])
                unh = np.where((k >= 10).all(axis=1), truth.mean(axis=1) / index.mean(axis=1) - 1, np.nan)
                net[(v, 60, h)] = np.array([np.nanquantile(unh[block[:, 6] == b], Q) if np.isfinite(unh[block[:, 6] == b]).sum() >= MIN
                                            else np.nanquantile(unh, Q) for b in range(BLOCKS)])
            pile = np.vstack(in_dropout)
            count = np.isfinite(pile).sum(axis=0)
            drop_ends[v] = np.where((count >= MIN)[:, None], np.nanquantile(pile, Q, axis=0).T, np.array([[-1.0, 1.0]]))

        # the conformal correction: by how much (relative to the forecast) did the base intervals of the last
        # 7 days miss? Its 80th percentile is added to both ends (negative: the intervals were too wide).
        correction = {}
        for v in ("volume", "speed"):
            for res, per_hour in ((5, 12), (60, 1)):
                miss, under, over = [[] for _ in model.HOURS], [[] for _ in model.HOURS], [[] for _ in model.HOURS]
                for rec in memory:
                    if rec["t0"] < start - MEMORY:
                        continue
                    lo, hi, den = rec[(v, res)]
                    den = positive(den)
                    y = raw[v][np.minimum(rec["t0"] + np.arange(model.STEPS), len(raw[v]) - 1)]      # NaN from this day on
                    if res == 60:
                        y = np.where(np.isfinite(y.reshape(6, 12, -1)).all(axis=1), y.reshape(6, 12, -1).mean(axis=1), np.nan)
                    for i in range(6):
                        part = slice(i * per_hour, (i + 1) * per_hour)
                        miss[i].append((np.maximum(lo - y, y - hi) / den)[part])
                        under[i].append(((lo - y) / den)[part])
                        over[i].append(((y - hi) / den)[part])
                both = [np.zeros((6, n_cams)) for _ in range(4)]          # all cameras; per camera; per camera: lower end, upper end
                for i in range(6):
                    if miss[i]:
                        for k, (cases, level) in enumerate(((miss[i], 0.8), (miss[i], 0.8), (under[i], 0.9), (over[i], 0.9))):
                            pile = np.vstack(cases)
                            count = np.isfinite(pile).sum(axis=0)
                            pooled = np.nanquantile(pile, level) if count.sum() >= 200 else 0.0
                            both[k][i] = pooled if k == 0 else np.where(count >= 100, np.nanquantile(pile, level, axis=0), pooled)
                correction[(v, res)] = both

        def predict(t0):
            times = pd.date_range(day.local[t0 - 1], periods=model.STEPS + 1, freq="5min")[1:]
            block = np.asarray(times.hour) // 6
            volume, speed = model.predict(fits["volume"], day.volume, t0), model.predict(fits["speed"], day.speed, t0)
            point = {"volume": day.as_reported(t0, volume),
                     "speed": np.where(np.isnan(speed), reported_pattern["speed"][t0:t0 + model.STEPS], speed)}
            out = {"volume": volume, "speed": speed, "volume_reported": point["volume"], "speed_reported": point["speed"]}
            active, phase = day.dropout_state(t0)
            in_dropout = active[None, :] & ((np.asarray(times.minute) % 15)[:, None] == phase[None, :])
            record = {"t0": t0}
            for v in ("volume", "speed"):
                floor = FLOOR * scale[v]
                den5 = np.maximum(point[v], floor)
                hourly = point[v].reshape(6, 12, n_cams).mean(axis=1)
                den60 = np.maximum(hourly, floor)
                for name in BASIC:
                    q5 = np.stack([ends[(v, 5, k // 12 + 1)][name][block[k]] for k in range(model.STEPS)])      # (72, cameras, 2)
                    if v == "volume":
                        q5 = np.where(in_dropout[:, :, None], drop_ends[v][None], q5)
                    q60 = np.stack([ends[(v, 60, i + 1)][name][block[12 * i + 6]] for i in range(6)])
                    out[f"{v}|5|{name}"] = np.stack([np.maximum(point[v] + q5[..., 0] * den5, 0), point[v] + q5[..., 1] * den5])
                    out[f"{v}|60|{name}"] = np.stack([np.maximum(hourly + q60[..., 0] * den60, 0), hourly + q60[..., 1] * den60])
                for res, den, per_hour in ((5, den5, 12), (60, den60, 1)):
                    lo, hi = out[f"{v}|{res}|{BASE}"]
                    record[(v, res)] = (lo, hi, den)
                    c = [np.repeat(x, per_hour, axis=0) * den for x in correction[(v, res)]]
                    out[f"{v}|{res}|{VARIANTS[-3]}"] = corrected(lo, hi, c[0], c[0])
                    out[f"{v}|{res}|{VARIANTS[-2]}"] = corrected(lo, hi, c[1], c[1])
                    out[f"{v}|{res}|{VARIANTS[-1]}"] = corrected(lo, hi, c[2], c[3])
                out[f"{v}|net5"] = np.stack([net[(v, 5, k // 12 + 1)][block[k]] for k in range(model.STEPS)])   # (72, 2), relative
                out[f"{v}|net60"] = np.stack([net[(v, 60, i + 1)][block[12 * i + 6]] for i in range(6)])
            memory.append(record)
            return out
        return predict
    return make


def run(bench, make):
    """Like Bench.run, but keeps everything the forecaster returns: {key: (origins, ...)}."""
    out, i = {}, 0
    for d in bench.scored_days:
        full = bench.day(d)
        day = full.hidden()
        predict = make(day)
        for t0 in [t for t in bench.origins if bench.dates[t] == d]:
            day.reveal(full, t0)
            for key, value in predict(t0).items():
                out.setdefault(key, np.full((len(bench.origins),) + value.shape, np.nan, np.float32))[i] = value
            i += 1
    return out


def per_hour(x, per):
    """(origins, 6 x per, cameras) -> list over the six hours of (cases, cameras)."""
    return [x[:, i * per:(i + 1) * per].reshape(-1, x.shape[-1]) for i in range(6)]


def interval_scores(y, lo, hi, scale, cameras, per):
    """Coverage (%), width and interval score (% of camera median), by hour ahead: mean over cameras."""
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    inside = np.where(ok, (y >= lo) & (y <= hi), np.nan)
    width = np.where(ok, hi - lo, np.nan)
    score = width + np.where(ok, 10 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)), np.nan)
    rows = {}
    for name, x, unit in (("coverage", inside, 1 / 100), ("width", width, scale), ("score", score, scale)):
        rows[name] = [np.nanmean((np.nanmean(part, axis=0) / unit)[cameras]) for part in per_hour(x, per)]
    return pd.DataFrame(rows, index=[f"{h} h" for h in model.HOURS]).T, np.nanmean(inside, axis=(0, 1)) * 100


def main(track_b_dir, mode=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    first = {None: None, "--final": date(2026, 10, 17), "--rehearse": date(2026, 10, 10)}[mode]
    if first is None:
        bench = Bench(track_b_dir)
    else:            # the seven days before are run as well, unscored, so that the conformal correction has its memory
        bench = Bench(track_b_dir, include_test=(mode == "--final"), scored=(first - pd.Timedelta(days=7), first + pd.Timedelta(days=6)))
    if first is not None:
        from step7_results import freeze_groups
        freeze_groups(bench)                       # groups as judged on the training weeks
    out = run(bench, intervals())
    usable = ~np.asarray(bench.unusable)
    everyone = np.ones(len(bench.cams), bool)
    days = np.array([bench.dates[t] for t in bench.origins])
    scored = np.ones(len(days), bool) if first is None else days >= first
    scored_days = [d for d in bench.scored_days if first is None or d >= first]
    out = {k: v[scored] for k, v in out.items()}
    days = days[scored]
    origins = [t for t, s in zip(bench.origins, scored) if s]
    truth, hourly_truth = {}, {}
    for v in ("volume", "speed"):
        y = bench.targets(v, "reported")[scored]
        truth[v] = y
        parts = y.reshape(len(y), 6, 12, -1)
        hourly_truth[v] = np.where(np.isfinite(parts).all(axis=2), parts.mean(axis=2), np.nan)
    print(f"scored days: {scored_days[0]:%d %b} to {scored_days[-1]:%d %b}, {len(origins)} origins. 80% intervals for what the "
          "cameras report.\ncoverage in % (target 80); width and interval score in % of the camera's median; mean over cameras, by hour ahead.")

    keep = {}
    for v, cams, who in (("volume", everyone, "cameras"), ("speed", usable, "cameras with usable speed")):
        for res, y, per, label in ((60, hourly_truth[v], 1, "hourly means"), (5, truth[v], 12, "5-minute bins")):
            n_scored = int((np.isfinite(y).any(axis=(0, 1)) & cams).sum())
            print(f"\n=== {v}, {label}, the {n_scored} {who} that report on the scored days")
            for name in VARIANTS:
                lo, hi = out[f"{v}|{res}|{name}"][:, 0], out[f"{v}|{res}|{name}"][:, 1]
                table, by_camera = interval_scores(y, lo, hi, bench.scale[v] / 100, cams, per)
                keep[(v, res, name)] = by_camera
                spread = np.nanpercentile(by_camera[cams], [10, 90])
                print(f"  {name:28s} " + "   ".join(f"{k} " + " ".join(f"{x:5.1f}" for x in table.loc[k]) for k in table.index)
                      + f"   cameras' coverage, 10th-90th percentile: {spread[0]:.0f}-{spread[1]:.0f}")

    print("\n=== Where does coverage go wrong? Hourly means, coverage in %")
    for v, cams in (("volume", everyone), ("speed", usable)):
        y = hourly_truth[v]
        hours = np.array([[bench.local[min(t + 12 * i + 6, len(bench.local) - 1)].hour for i in range(6)] for t in origins])
        for name in ("one for all", BASE, "+ conformal, per camera", "+ conformal, per camera, each end"):
            lo, hi = out[f"{v}|60|{name}"][:, 0], out[f"{v}|60|{name}"][:, 1]
            ok = np.isfinite(y) & np.isfinite(lo) & cams[None, None, :]
            inside = (y >= lo) & (y <= hi)
            by_block = "  ".join(f"{6 * b:02d}-{6 * b + 6:02d} h: {inside[ok & (hours // 6 == b)[:, :, None]].mean():.0%}" for b in range(BLOCKS))
            by_family = "  ".join(f"{label}: {inside[ok & sel[None, None, :]].mean():.0%}" for label, sel in (("dropout cameras", bench.family), ("others", ~bench.family)))
            by_day = " ".join(f"{inside[ok & (days == d)[:, None, None]].mean() * 100:.0f}" for d in scored_days)
            below, above = (y < lo)[ok].mean(), (y > hi)[ok].mean()
            print(f"  {v}, {name}: {by_block} | {by_family}\n      by day ({scored_days[0]:%d} to {scored_days[-1]:%d %b}): {by_day}"
                  f"   readings below the interval {below:.1%}, above {above:.1%} (10% each if the ends are right)")
    y = truth["volume"]
    lo, hi = out[f"volume|5|{BASE}"][:, 0], out[f"volume|5|{BASE}"][:, 1]
    und, rep = out["volume"], out["volume_reported"]
    ok = np.isfinite(y) & np.isfinite(lo)
    called = rep < 0.5 * und
    print(f"  volume, 5-minute bins, {BASE}: bins forecast as dropout bins {((y >= lo) & (y <= hi))[ok & called].mean():.0%}, other bins "
          f"{((y >= lo) & (y <= hi))[ok & ~called].mean():.0%}")
    d16 = ~usable
    table, covered = interval_scores(hourly_truth["speed"], out[f"speed|60|{BASE}"][:, 0], out[f"speed|60|{BASE}"][:, 1], bench.scale["speed"] / 100, d16, 1)
    n_d16 = int((np.isfinite(covered) & d16).sum())               # D11 cameras with a scored hour: one that reports nothing on the scored days has none
    print(f"  speed of the {n_d16} D11 cameras that report on the scored days, hourly means, " + BASE + ": coverage " + " ".join(f"{x:.0f}" for x in table.loc["coverage"])
          + "   width " + " ".join(f"{x:.0f}" for x in table.loc["width"]))

    print("\n=== Network level (D24): 80% interval for the index, from the index's own residuals of the fit. Coverage %, width as % of the index")
    for v in ("volume", "speed"):
        y = bench.targets(v, "clean")[scored] / bench.scale[v]
        f = out[v] / bench.scale[v]
        raw, volume = bench.truth[(v, "reported")], bench.truth[("volume", "reported")]
        member = np.stack([index_members(raw, t, volume, bench.dates) for t in np.asarray(bench.origins)[scored]])[:, None, :]
        inside = member & np.isfinite(f) & (usable if v == "speed" else everyone)[None, None, :]
        ok = inside & np.isfinite(y)
        n = ok.sum(axis=2)
        t = np.where(ok, y, 0).sum(axis=2) / np.maximum(n, 1)
        idx = np.where(inside, f, 0).sum(axis=2) / np.maximum(inside.sum(axis=2), 1)
        good = n >= 10
        q = out[f"{v}|net5"]
        inside = (t >= idx * (1 + q[..., 0])) & (t <= idx * (1 + q[..., 1]))
        line5 = " ".join(f"{inside[:, 12 * i:12 * i + 12][good[:, 12 * i:12 * i + 12]].mean() * 100:.0f}" for i in range(6))
        width5 = " ".join(f"{(q[..., 1] - q[..., 0])[:, 12 * i:12 * i + 12].mean() * 100:.1f}" for i in range(6))
        whole = good.reshape(len(t), 6, 12).all(axis=2)
        th, ih = t.reshape(len(t), 6, 12).mean(axis=2), idx.reshape(len(t), 6, 12).mean(axis=2)
        q = out[f"{v}|net60"]
        inside = (th >= ih * (1 + q[..., 0])) & (th <= ih * (1 + q[..., 1]))
        line60 = " ".join(f"{inside[:, i][whole[:, i]].mean() * 100:.0f}" for i in range(6))
        width60 = " ".join(f"{(q[..., 1] - q[..., 0])[:, i].mean() * 100:.1f}" for i in range(6))
        print(f"  {v} index, hourly means: coverage {line60}   width {width60}\n  {v} index, 5-minute bins: coverage {line5}   width {width5}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
