"""Forecast the next six hours from a folder of data in the Track B format.

    python forecast.py <data folder> [--history <folder>] [--origin "2026-10-16 12:00"]
                       [--until "2026-10-17"] [--out out] [--score] [--no-intervals]

  <data folder>   holds camera_traffic_5m.parquet (the format of the Track B pack)
  --history       a second folder whose rows are put in front (the original pack, if the new
                  folder holds later days only). 8 days of data before the day of the forecast
                  are needed
  --origin        local time the forecast is made at; only rows before it are used. Default:
                  the end of the data. Any 5-minute time, not only full hours
  --until         ignore rows from this local time on (a guard: we keep our own final test week
                  out of everything with --until 2026-10-17)
  --score         if the data holds what happened after the origin, print the errors

What it does, in the order of the decisions:
  1. Builds the 5-minute tables (tables.camera_tables).
  2. Cleans the days before the origin's day with hindsight and the origin's day so far with the
     live rules only (D16), exactly as the bench does (evaluate.py). "Exactly" holds for the
     cleaning and the point forecasts (test_forecast.py); the interval correction of step 5
     also uses today's outcomes up to the origin, where the bench fixes it at the start of the day.
  3. Fits the pattern and the weights on the days before the origin's day (model.py, D21).
  4. Forecasts 72 five-minute bins per camera: the underlying traffic and what the camera will
     report (dropout bins, D8); speed of the D11 cameras from their raw pattern.
  5. 80% intervals from the residuals of the model's fit (every past full hour treated as if a
     forecast had been made there: fitted values, not forecasts made at the time), corrected by
     how its intervals did over the last 7 days (step6_intervals.py); for this it replays those
     days' forecasts first.
  6. Network level (D24): the average over cameras of underlying forecast / camera median.

Writes to <out>/ (never committed): forecast_5min.csv (camera x bin), forecast_hourly.csv
(camera x hour ahead), forecast_network.csv. Holidays are read from tables.HOLIDAYS.
The intervals are those of what the camera will report: the columns volume_reported_low,
volume_reported_high, speed_reported_low and speed_reported_high go with volume_reported and
speed_reported, not with volume and speed (the underlying forecast; in a dropout bin `volume`
lies far outside the interval).
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import model
import step6_intervals
from clean import trusted_tables
from evaluate import Day, fitted_profile, index_members, recent_cameras
from load import LOCAL_TZ, load_traffic
from tables import camera_tables, usual_pattern

CHOSEN = "+ conformal, per camera"        # the interval version (D23)
REPLAY_DAYS = 7                           # days replayed for the interval correction
MIN_DAYS = 8                              # days of data needed before the day of the forecast


def load_rows(data_dir, history_dir=None, until=None):
    frames = [load_traffic(d, include_test=True) for d in (history_dir, data_dir) if d]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["camera_code", "bin_start_utc", "vehicle_class"], keep="last")
    if until is not None:
        df = df[df["bin_start_utc"] < pd.Timestamp(until, tz=LOCAL_TZ)]
    if df.empty:
        raise SystemExit("the data holds no rows" + (f" before {until}" if until else ""))
    return df.reset_index(drop=True)


def extended(tables, extra):
    """The tables with `extra` empty rows after the data, so that times after the last row exist."""
    grid = pd.date_range(tables["local"][0], periods=len(tables["local"]) + extra, freq="5min")
    utc = grid.tz_convert("UTC")
    out = {k: v.reindex(utc) for k, v in tables.items() if k != "local"}
    out["reported"] = out["reported"].fillna(False).astype(bool)
    out["local"] = grid
    return out


def state(tables, start, upto):
    """What is known at row `upto` of the day that starts at row `start`: a Day as the bench builds
    it. Rows before `start` are cleaned with hindsight, rows start..upto-1 by the live rules against
    the pattern of the earlier days; everything from `upto` on is empty."""
    cams = list(tables["vehicles"].columns)
    local = tables["local"]
    cut = lambda n: {k: (v[:n] if k == "local" else v.iloc[:n]) for k, v in tables.items()}
    H = trusted_tables(cut(start), usual_pattern, hindsight=True)
    expected = fitted_profile(H["usual"], local[:start])
    fixed = lambda volume, index: pd.DataFrame(expected(index), index=volume.index, columns=volume.columns)
    live = trusted_tables(cut(upto), fixed, hindsight=False, unusable=H["unusable"])       # also at upto == start: the bench's dropout flags are the live ones

    def joined(key, fill):
        out = np.full((len(local), len(cams)), fill, dtype=bool if fill is False else float)
        out[:start] = H[key].reindex(columns=cams).to_numpy()[:start]
        out[start:upto] = live[key].reindex(columns=cams).to_numpy()[start:upto]
        return out

    raw_v, raw_s = tables["vehicles"].to_numpy(float).copy(), tables["speed"].to_numpy(float).copy()
    raw_v[upto:], raw_s[upto:] = np.nan, np.nan
    usual = np.full((len(local), len(cams)), np.nan)
    usual[:start] = H["usual"].to_numpy()
    dropout = np.zeros((len(local), len(cams)), bool)
    dropout[:upto] = live["dropout"].to_numpy()[:upto]
    return Day(day=local[start].date(), start=start, end=upto, local=local, volume=joined("volume", np.nan), speed=joined("speed", np.nan),
               low=joined("low", False), raw_volume=raw_v, raw_speed=raw_s, dropout=dropout, usual=usual, unusable=list(H["unusable"]),
               family=H["family"].reindex(cams).to_numpy(), dropout_factor=np.full(len(cams), model.DEFAULT_DROPOUT_FACTOR))


def with_factor(day):
    """Set the day's dropout factor by the model's rule (the last three days)."""
    pattern = model.patterns(day.usual, day.local, day.start, 1)
    day.dropout_factor = model.dropout_factor(day.raw_volume, day.dropout, pattern, day.start)
    return day


def run(tables, t0, intervals=True, say=print):
    """Forecast from row t0. Returns (day, forecast dict as step6_intervals' predict gives it)."""
    dates = np.asarray(tables["local"].date)
    start = int(np.argmax(dates == dates[t0]))
    day_starts = sorted({int(np.argmax(dates == d)) for d in set(dates[:start])})
    if (start // 288) < MIN_DAYS:
        raise SystemExit(f"only {start / 288:.1f} days of data before the day of the forecast; {MIN_DAYS} days before it are needed (add --history)")
    if not intervals:
        day = with_factor(state(tables, start, t0))
        f = model.forecaster(day)(t0)
        f["volume_reported"] = day.as_reported(t0, f["volume"])
        return day, f
    make = step6_intervals.intervals()
    replay = [s for s in day_starts if s >= start - REPLAY_DAYS * 288 and s // 288 >= MIN_DAYS]
    for s in replay:                                    # earlier days: their forecasts feed the interval correction
        say(f"  replaying {tables['local'][s]:%d %b} for the interval correction")
        past = with_factor(state(tables, s, s + 288))
        predict = make(past)
        for t in range(s, s + 288, 12):
            predict(t)
    day = with_factor(state(tables, start, t0))
    return day, make(day)(t0)


def frames(tables, day, f, t0, intervals):
    cams = list(tables["vehicles"].columns)
    n = len(cams)
    times = pd.date_range(tables["local"][t0 - 1], periods=model.STEPS + 1, freq="5min")[1:]
    scale = {"volume": model.first_week_median(day.raw_volume, day.local), "speed": model.first_week_median(day.raw_speed, day.local)}
    scale = {v: np.where(m > 0, m, np.nan) for v, m in scale.items()}      # a median of 0 is no scale: the camera is left out of the index and of --score
    unusable = np.array([c in set(day.unusable) for c in cams])
    active, phase = day.dropout_state(t0)
    in_dropout = active[None, :] & ((np.asarray(times.minute) % 15)[:, None] == phase[None, :])
    # A camera first seen (volume) less than a day before the day of the forecast has no pattern of its own
    # for most of the day. With 12 or more readings so far, where it has no forecast it gets the network's
    # shape at its own level (its median so far), underlying and reported (with the dropout, if its dropout
    # is on), flagged no_history; its intervals are left empty, since there is no history to size them.
    # Biased when the camera has only been seen for part of a day: `own` is then its median over those
    # hours only, while the index is relative to medians over whole days. Measured in review
    # (not by a script here): +27% for a camera first seen at 06:00 with the origin at 12:35.
    dates = np.asarray(day.local.date)
    recent = recent_cameras(day.raw_volume, t0, dates)
    no_history = recent & (np.isfinite(day.raw_volume[:t0]).sum(axis=0) >= 12)
    # the network index (D24): over the cameras that reported in the hour before the origin, less the
    # recent ones, where they have a forecast: the index the bench scores for the model alone. Which cameras
    # count in each bin, and their medians, are written out, so the index can be rebuilt over other cameras.
    member = {"volume": index_members(day.raw_volume, t0, day.raw_volume, dates),
              "speed": index_members(day.raw_speed, t0, day.raw_volume, dates) & ~unusable}
    counts = {v: member[v][None, :] & np.isfinite(f[v] / scale[v]) for v in ("volume", "speed")}      # (bins, cameras)
    index = {v: np.nanmean(np.where(counts[v], f[v] / scale[v], np.nan), axis=1) for v in ("volume", "speed")}
    for v, raw in (("volume", day.raw_volume), ("speed", day.raw_speed)):
        own = np.nanmedian(raw[:t0], axis=0)
        fill = np.isnan(f[f"{v}_reported"]) & (no_history & np.isfinite(own))[None, :]
        under = index[v][:, None] * own[None, :]
        f[v] = np.where(fill & np.isnan(f[v]), under, f[v])
        f[f"{v}_reported"] = np.where(fill, day.as_reported(t0, under) if v == "volume" else under, f[f"{v}_reported"])
    wide = lambda x: pd.DataFrame(x, index=times, columns=cams).rename_axis(index="bin_start_local", columns="camera").stack(future_stack=True)
    five = pd.DataFrame({"volume": wide(f["volume"]), "volume_reported": wide(f["volume_reported"]),
                         "speed": wide(f["speed"]), "speed_reported": wide(f["speed_reported"]),
                         "dropout_bin": wide(in_dropout), "speed_unusable": wide(np.repeat(unusable[None], len(times), 0)),
                         "no_history": wide(np.repeat(no_history[None], len(times), 0)),
                         "volume_median": wide(np.repeat(scale["volume"][None], len(times), 0)),
                         "speed_median": wide(np.repeat(scale["speed"][None], len(times), 0)),
                         "in_volume_index": wide(counts["volume"]), "in_speed_index": wide(counts["speed"])})
    hours = pd.Index(range(1, 7), name="hours_ahead")

    def hour_mean(x):                                   # the hour's mean over its bins with a forecast, if 6 or more (as the bench scores an hour)
        x = x.reshape(6, 12, n)
        k = np.isfinite(x).sum(axis=1)
        return np.where(k >= 6, np.nansum(x, axis=1) / np.maximum(k, 1), np.nan)

    hourly = pd.DataFrame({f"{v}_reported": pd.DataFrame(hour_mean(f[f"{v}_reported"]), index=hours, columns=cams)
                          .rename_axis(columns="camera").stack(future_stack=True) for v in ("volume", "speed")})
    blank = lambda x: np.where(no_history[None, :], np.nan, x)
    network = pd.DataFrame({f"{v}_index": index[v] for v in index}, index=times.rename("bin_start_local"))
    if intervals:
        for v in ("volume", "speed"):
            lo, hi = f[f"{v}|5|{CHOSEN}"]
            five[f"{v}_reported_low"], five[f"{v}_reported_high"] = wide(blank(lo)), wide(blank(hi))      # the interval of what the camera will report
            lo, hi = f[f"{v}|60|{CHOSEN}"]
            for name, x in (("low", lo), ("high", hi)):
                hourly[f"{v}_reported_{name}"] = pd.DataFrame(blank(x), index=hours, columns=cams).rename_axis(columns="camera").stack(future_stack=True)
            q = f[f"{v}|net5"]
            low = np.maximum(index[v] * (1 + q[:, 0]), 0)
            network[f"{v}_index_low"], network[f"{v}_index_high"] = low, np.fmax(index[v] * (1 + q[:, 1]), low)
    five = five.reset_index()
    five.insert(0, "origin_local", tables["local"][t0 - 1] + pd.Timedelta("5min"))
    five.insert(2, "bin_start_utc", five["bin_start_local"].dt.tz_convert("UTC"))
    five.insert(3, "hours_ahead", (np.arange(len(five)) // n) // 12 + 1)
    return five, hourly.reset_index(), network.reset_index(), scale


def score(tables, five, scale, intervals, say=print):
    """Errors against what the cameras reported after the origin, where the data has it. Speed is
    scored over the cameras with usable speed, as on the bench; the cameras whose speed is unusable
    (D11: medians of 0.5-1 km/h, so relative errors of hundreds of %) get a line of their own."""
    cams = list(tables["vehicles"].columns)
    utc = pd.DatetimeIndex(five["bin_start_utc"].unique())
    unusable = five["speed_unusable"].to_numpy(bool).reshape(len(utc), len(cams))[0]
    for v, table in (("volume", tables["vehicles"]), ("speed", tables["speed"])):
        truth = table.reindex(utc).to_numpy(float)
        if not np.isfinite(truth).any():
            say(f"  {v}: the data holds nothing after the origin")
            continue
        x = five[f"{v}_reported"].to_numpy(float).reshape(len(utc), len(cams))
        err = np.abs(x - truth) / scale[v] * 100
        groups = [(v, np.ones(len(cams), bool))] if v == "volume" else [
            ("speed, the cameras with usable speed", ~unusable), ("speed, the cameras whose speed is unusable (D11), not in the line above", unusable)]
        for label, sel in groups:
            if not np.isfinite(truth[:, sel]).any():                 # no such camera reports after the origin
                continue
            line = "  ".join(f"{h + 1} h {np.nanmean(np.nanmean(err[12 * h:12 * h + 12, sel], axis=0)):.1f}" for h in range(6))
            say(f"  {label}: mean absolute error / camera median, %, 5-minute bins, mean over cameras: {line}")
            if intervals:
                lo, hi = (five[f"{v}_reported_{k}"].to_numpy(float).reshape(len(utc), len(cams))[:, sel] for k in ("low", "high"))
                ok = np.isfinite(truth[:, sel]) & np.isfinite(lo)
                say(f"     80% intervals cover {((truth[:, sel] >= lo) & (truth[:, sel] <= hi))[ok].mean():.0%} of {int(ok.sum())} readings")


def main(argv):
    ap = argparse.ArgumentParser(description="Forecast the next six hours from a folder of Track B data.")
    ap.add_argument("data")
    ap.add_argument("--history")
    ap.add_argument("--origin")
    ap.add_argument("--until")
    ap.add_argument("--out", default="out")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--no-intervals", action="store_true")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    base = camera_tables(load_rows(args.data, args.history, args.until))
    rows = len(base["local"])
    tables = extended(base, 288 + model.STEPS)
    if args.origin:
        origin = pd.Timestamp(args.origin, tz=LOCAL_TZ)
        t0 = int(tables["local"].get_indexer([origin])[0])
        if t0 < 0 or t0 > rows:
            raise SystemExit(f"--origin must be a 5-minute time between {tables['local'][0]} and {tables['local'][rows]}")
    else:
        t0 = rows
    print(f"data: {base['local'][0]:%d %b %Y %H:%M} to {base['local'][-1]:%d %b %Y %H:%M} local, {len(base['vehicles'].columns)} cameras; "
          f"forecast made at {tables['local'][t0]:%d %b %Y %H:%M} for the next six hours")
    day, f = run(tables, t0, intervals=not args.no_intervals)
    five, hourly, network, scale = frames(tables, day, f, t0, not args.no_intervals)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("forecast_5min", five), ("forecast_hourly", hourly), ("forecast_network", network)):
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.3f")
    told = five.groupby("camera")[["volume_reported", "speed_reported"]].apply(lambda g: g.notna().any())
    print(f"wrote {out}/forecast_5min.csv ({len(five)} rows), forecast_hourly.csv, forecast_network.csv. Cameras with a volume forecast: "
          f"{int(told['volume_reported'].sum())}, with a speed forecast: {int(told['speed_reported'].sum())}; "
          f"dropout expected on {int(five.groupby('camera')['dropout_bin'].any().sum())}; without a pattern of their own: {int(five.groupby('camera')['no_history'].any().sum())}")
    if args.score:
        score(base, five, scale, not args.no_intervals)


if __name__ == "__main__":
    main(sys.argv[1:])
