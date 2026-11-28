"""Step 3: the baselines on the bench (evaluate.py, D18).

The brief's two forecast baselines, as naive as it states them, and the two patterns we already
have, all forecasting at every full hour of 4-16 Oct for the next six hours:

  last value        the camera's most recent reading in the hour before the forecast
  last week         the reading in the same 5-minute bin one week earlier
  pattern           the day-type profile (Mon-Fri, Sat, Sun) of the days before the scored day
  weekly curve      the continuous weekly curve (D20), speed only, fixed penalties

For "what the camera reports", last value and last week use the raw readings, dropout bins and
all, as the brief's baselines would. The patterns forecast the underlying traffic and get the
dropout factor in the dropout bins (D8).

Usage:  python analysis/step3_evaluation/step3_baselines.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np
import pandas as pd

from evaluate import STEPS, Bench, fitted_profile
from step2_weekly import WEEK, fit_continuous, penalty, week_slot
from tables import BINS_PER_WEEK, HOLIDAYS

CURVE_PENALTIES = (300.0, 3.0)        # D20: fixed, not tuned


def latest(block):
    """The most recent value per camera in a block of rows (NaN if the block has none)."""
    out = np.full(block.shape[1], np.nan)
    for row in block:                                  # oldest to newest: later rows overwrite
        out = np.where(np.isnan(row), out, row)
    return out


def last_value(day):
    def predict(t0):
        hour = slice(max(0, t0 - 12), t0)
        rep = lambda x: np.repeat(latest(x[hour])[None, :], STEPS, axis=0)
        return {"volume": rep(day.volume), "speed": rep(day.speed),
                "volume_reported": rep(day.raw_volume), "speed_reported": rep(day.raw_speed)}
    return predict


def last_week(day):
    def predict(t0):
        a = t0 - BINS_PER_WEEK

        def week_ago(x):
            out = np.full((STEPS, x.shape[1]), np.nan)
            if a + STEPS > 0:
                out[max(0, -a):] = x[max(0, a):a + STEPS]
            return out
        return {"volume": week_ago(day.volume), "speed": week_ago(day.speed),
                "volume_reported": week_ago(day.raw_volume), "speed_reported": week_ago(day.raw_speed)}
    return predict


def times_from(day, t0):
    return pd.date_range(day.local[t0], periods=STEPS, freq="5min")


def pattern(day, curve=False):
    past = day.local[:day.start]
    cams = range(day.volume.shape[1])
    frame = lambda x: pd.DataFrame(x[:day.start], index=past, columns=list(cams))
    low = day.low[:day.start]
    vol = fitted_profile(frame(day.usual), past)
    spd = fitted_profile(frame(np.where(low, np.nan, day.speed[:day.start])), past)
    raw_spd = fitted_profile(frame(day.raw_speed), past)             # for the D11 cameras: what they report
    if curve:
        speed = np.where(low, np.nan, day.speed[:day.start])
        speed[np.isin(np.asarray(past.date), list(HOLIDAYS))] = np.nan      # a holiday is not its weekday (as in step2_weekly.py)
        med = np.nanmedian(speed, axis=0)
        P, ws = penalty(*CURVE_PENALTIES), week_slot(past)
        F = np.full((WEEK, speed.shape[1]), np.nan)
        for j in cams:
            if np.isfinite(med[j]) and np.isfinite(speed[:, j]).sum() > 100:
                F[:, j] = fit_continuous(speed[:, j] / med[j], ws, P) * med[j]

    def predict(t0):
        t = times_from(day, t0)
        s = F[week_slot(t)] if curve else spd(t)
        return {"volume": vol(t), "speed": s, "speed_reported": np.where(np.isnan(s), raw_spd(t), s)}
    return predict


def show(title, table):
    print(f"\n{title}")
    print(table.round(1).to_string())


def n_scored(bench, forecasts, variable, kind, **how):
    """How many cameras have a score in the table bench.score gives with the same arguments. A
    camera has none, and is not in the table's mean, if it reports nothing on the scored days or
    if one of the forecasters has no forecast for it (last week, for a camera first seen later)."""
    by_camera = bench.score(forecasts, variable, kind, by_camera=True, **how)
    return int(next(iter(by_camera.values())).notna().any(axis=1).sum())      # every forecaster is scored on the same targets


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    bench = Bench(track_b_dir)
    fc = {"last value": bench.run(last_value), "last week": bench.run(last_week), "pattern (day types)": bench.run(pattern)}
    fc_speed = dict(fc, **{"weekly curve": bench.run(lambda day: pattern(day, curve=True))})
    usable = ~np.asarray(bench.unusable)
    print(f"scored days: {bench.scored_days[0]:%d %b} to {bench.scored_days[-1]:%d %b} ({len(bench.scored_days)}), "
          f"{len(bench.origins)} forecast origins, {len(bench.cams)} cameras in the data, {n_scored(bench, fc, 'volume', 'reported')} of them "
          "with a score (a camera has one only if it reports on a scored bin for which every baseline has a forecast). "
          "Error: mean absolute error / camera median, %, mean over cameras, by hour ahead.")

    print(f"targets on which all the baselines have a forecast (the scored ones): volume {bench.coverage(fc, 'volume', 'reported'):.1f}% "
          f"of the reported bins, speed {bench.coverage(fc_speed, 'speed', 'reported'):.1f}%")

    print("\n=== A. What the cameras report (the test): the reported bins on which every baseline has a forecast (the shares above)")
    show("volume, 5-minute bins", bench.score(fc, "volume", "reported"))
    show("volume, hourly means", bench.score(fc, "volume", "reported", hourly=True))
    show(f"speed, 5-minute bins, the {n_scored(bench, fc_speed, 'speed', 'reported', cameras=usable)} cameras with usable speed that have a score",
         bench.score(fc_speed, "speed", "reported", cameras=usable))
    show(f"speed, hourly means, the {n_scored(bench, fc_speed, 'speed', 'reported', cameras=usable, hourly=True)} cameras with usable speed that have a score",
         bench.score(fc_speed, "speed", "reported", cameras=usable, hourly=True))
    show(f"speed, hourly means, the {n_scored(bench, fc, 'speed', 'reported', cameras=~usable, hourly=True)} D11 cameras that have a score",
         bench.score(fc, "speed", "reported", cameras=~usable, hourly=True))

    print("\n=== B. The underlying traffic: clean bins only")
    show("volume, hourly means", bench.score(fc, "volume", "clean", hourly=True))
    not_low = ~bench.target_flag(bench.low)
    show("volume, hourly means, low episodes (D14) left out", bench.score(fc, "volume", "clean", keep=not_low, hourly=True))
    show("speed, hourly means", bench.score(fc_speed, "speed", "clean", cameras=usable, hourly=True))

    print("\n=== C. By camera family: what the cameras report, hourly means")
    for label, sel in [("with the dropout", bench.family), ("without", ~bench.family)]:
        show(f"volume, cameras {label}", bench.score(fc, "volume", "reported", cameras=sel, hourly=True))
        show(f"speed, usable cameras {label}", bench.score(fc_speed, "speed", "reported", cameras=sel & usable, hourly=True))

    print("\n=== D. Network level (D24): error as % of the index")
    show("volume index, 5-minute bins", bench.score_network(fc, "volume"))
    show("volume index, hourly means", bench.score_network(fc, "volume", hourly=True))
    show("speed index, hourly means", bench.score_network(fc_speed, "speed", hourly=True))

    print("\n=== E. How small a difference can the bench see? Day-by-day difference between two forecasters,")
    print("    hourly means of what the cameras report: mean over the scored days and its standard error (points)")
    for variable, a, b, f, cams in [("volume", "last week", "pattern (day types)", fc, None),
                                    ("speed", "last week", "pattern (day types)", fc_speed, usable),
                                    ("speed", "pattern (day types)", "weekly curve", fc_speed, usable)]:
        daily = bench.score(f, variable, "reported", cameras=cams, hourly=True, by_day=True)
        diff = pd.DataFrame({d: t.loc[a] - t.loc[b] for d, t in daily.items()}).T
        print(f"  {variable}: {a} minus {b}: " + "  ".join(
            f"{h} {diff[h].mean():+.2f} ± {diff[h].std() / np.sqrt(diff[h].count()):.2f}" for h in ("1 h", "3 h", "6 h")))
    print("    the same for the network level:")
    for variable, a, b, f in [("volume", "last week", "pattern (day types)", fc), ("speed", "last week", "pattern (day types)", fc_speed),
                              ("speed", "pattern (day types)", "weekly curve", fc_speed)]:
        daily = bench.score_network(f, variable, hourly=True, by_day=True)
        diff = pd.DataFrame({d: t.loc[a] - t.loc[b] for d, t in daily.items()}).T
        print(f"  {variable} index: {a} minus {b}: " + "  ".join(
            f"{h} {diff[h].mean():+.2f} ± {diff[h].std() / np.sqrt(diff[h].count()):.2f}" for h in ("1 h", "3 h", "6 h")))

    print("\n=== F. First six scored days (4-9 Oct) against the last seven (10-16 Oct): the pattern, hourly means,")
    print("    what the cameras report, mean over the days of the day's score")
    for variable, f, cams in [("volume", fc, None), ("speed", fc_speed, usable)]:
        daily = bench.score(f, variable, "reported", cameras=cams, hourly=True, by_day=True)
        per_day = pd.DataFrame({d: t.loc["pattern (day types)"] for d, t in daily.items()}).T
        early = per_day.index < pd.Timestamp("2026-10-10").date()
        print(f"  {variable}: 4-9 Oct " + "  ".join(f"{h} {per_day.loc[early, h].mean():.1f}" for h in ("1 h", "3 h", "6 h"))
              + "   10-16 Oct " + "  ".join(f"{h} {per_day.loc[~early, h].mean():.1f}" for h in ("1 h", "3 h", "6 h")))
        print("    by day (3 h): " + "  ".join(f"{d:%d}: {v:.1f}" for d, v in per_day["3 h"].items()))

    print("\n=== G. Is the dropout forecast right? Dropout cameras, the pattern's forecast of what they report:")
    print("    share of the true dropout bins (hindsight mask) forecast as dropout bins, and the error in those bins")
    f = fc["pattern (day types)"]
    y = bench.targets("volume", "reported")
    rep, und = f[("volume", "reported")], f[("volume", "underlying")]
    ok = (np.isfinite(y) & np.isfinite(rep))[:, :, bench.family]
    true = bench.target_flag(bench.final["dropout"].to_numpy())[:, :, bench.family] & ok
    called = (rep < 0.5 * und)[:, :, bench.family]
    err = (np.abs(rep - y) / bench.scale["volume"])[:, :, bench.family]
    hour = lambda x, h: x[:, 12 * (h - 1):12 * h]
    print("    " + "   ".join(f"{h} h: {hour(called, h)[hour(true, h)].mean():.1%}, {hour(err, h)[hour(true, h)].mean():.1%}" for h in (1, 2, 3, 4, 5, 6)))
    days = np.array([bench.dates[t] for t in bench.origins])
    by_day = {d: hour(called[days == d], 6)[hour(true[days == d], 6)] for d in bench.scored_days}
    print("    six hours ahead, by day: " + "  ".join(f"{d:%d}: {v.mean():.0%}" for d, v in by_day.items() if v.size))
    print(f"    other reported bins of these cameras forecast as dropout bins: {called[ok & ~true].mean():.2%}")


if __name__ == "__main__":
    main(sys.argv[1])
