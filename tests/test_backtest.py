"""Is the backtest a real forecast test, or a fit to known answers under another name?

Four things are checked on the bench (evaluate.py). Each line says what its check proves, and no
more; the conclusion rests on all four.

1. What a forecaster is handed, at all 312 forecast origins. A spy stands in for the model and
   looks at the arrays it is given (readings, cleaned readings, flags), when it is set up for a
   scored day and again at every origin. Proved: at set-up the rows of the scored day are blank,
   and at a forecast the rows from the origin on are blank. Not proved: that the rows before the
   origin were built without later readings (answers copied into an earlier row would pass).
2. What the forecasts are scored against, at all 312 origins. Proved: the targets are the rows
   the cameras reported in the 72 bins from the origin on.
3. The model, at 48 origins on two days. Nonsense is written over the whole scored day before the
   model is fitted, and stays in place from the origin on when it forecasts. Proved: its forecasts
   (underlying and as reported) are the same as without the nonsense, so at those origins the
   model reads nothing in the rows from the origin on. Like 1, this says nothing about how the
   rows before the origin were built.
4. The rows before the origin, at 13 origins: one on each scored day, at a different hour each
   day. The model's forecast is rebuilt from a table cut off at the origin, in which the scored
   readings do not exist at all (cleaning, patterns, weights and dropout factor from that table
   alone, with forecast.py's functions), and compared with the bench's forecast for the same
   origin. Proved: at those origins nothing from the origin on reaches the model's forecasts
   (underlying and as reported) by any route, earlier rows included. Not checked here: the other
   299 origins, other forecasters, the intervals (test_forecast.py: one origin).

Usage:  python tests/test_backtest.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np
import pandas as pd

import forecast
import model
from evaluate import STEPS, Bench
from load import load_traffic
from tables import camera_tables
from test_forecast import compare

SHOWN = ("volume", "speed", "low", "raw_volume", "raw_speed", "dropout")


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    bench = Bench(track_b_dir)
    seen = {"set-ups": 0, "origins": 0, "leaks": 0, "latest": []}

    def blank_from(day, row):
        return all(not (np.isfinite(getattr(day, k)[row:]).any() if getattr(day, k).dtype != bool else getattr(day, k)[row:].any()) for k in SHOWN)

    def spy(day):
        seen["set-ups"] += 1
        seen["leaks"] += not blank_from(day, day.start)          # at set-up: nothing of the scored day
        seen["leaks"] += bool(np.isfinite(day.usual[day.start:]).any())

        def predict(t0):
            seen["origins"] += 1
            seen["leaks"] += not blank_from(day, t0)             # at a forecast: nothing from the origin on
            rows = np.where(np.isfinite(day.raw_volume).any(axis=1))[0]
            seen["latest"].append((t0, int(rows.max())))         # the newest row in which the spy sees any reading
            nothing = np.full((STEPS, day.volume.shape[1]), np.nan)
            return {"volume": nothing, "speed": nothing}
        return predict

    bench.run(spy)
    raw = bench.T["vehicles"].to_numpy(float)
    just_before = sum(newest == t0 - 1 for t0, newest in seen["latest"])
    # where the newest visible reading is older than the bin before the origin, it must be because no camera sent anything in between
    held_back = sum(newest < t0 - 1 and np.isfinite(raw[newest + 1:t0]).any() for t0, newest in seen["latest"])
    after = sum(newest >= t0 for t0, newest in seen["latest"])
    print(f"1. the spy was set up for {seen['set-ups']} scored days and asked for {seen['origins']} forecasts; "
          f"times a row of the scored day (at set-up) or a row from the origin on (at a forecast) was not blank: {seen['leaks'] + after}. "
          "The newest reading it could see was in the bin just before "
          f"the origin {just_before} times; the other {seen['origins'] - just_before} times no camera had sent anything later than what it saw "
          f"(readings held back from it: {held_back})")
    targets = bench.targets("volume", "reported")
    same = all(np.array_equal(targets[i][:len(raw[t:t + STEPS])], raw[t:t + STEPS], equal_nan=True) for i, t in enumerate(bench.origins))
    print(f"2. the scored targets are the cameras' own rows for the 72 bins from each of the {len(bench.origins)} origins on: {same}")

    rng, worst, checked = np.random.default_rng(0), 0.0, 0
    for d in (bench.scored_days[3], bench.scored_days[9]):
        full = bench.day(d)
        honest, fooled = full.hidden(), full.hidden()
        for k in SHOWN:                                           # nonsense over the whole scored day, before the model is fitted
            x = getattr(fooled, k)
            x[fooled.start:] = (rng.random(x[fooled.start:].shape) > 0.5) if x.dtype == bool else rng.random(x[fooled.start:].shape) * 1000
        fooled.usual[fooled.start:] = rng.random(fooled.usual[fooled.start:].shape) * 1000
        predict_honest, predict_fooled = model.forecaster(honest), model.forecaster(fooled)
        for t0 in [t for t in bench.origins if bench.dates[t] == d]:
            honest.reveal(full, t0)
            fooled.reveal(full, t0)                               # the true rows up to the origin; nonsense stays from the origin on
            a, b = predict_honest(t0), predict_fooled(t0)
            for key in ("volume", "speed", "speed_reported"):
                same_gaps = (np.isnan(a[key]) == np.isnan(b[key])).all()
                worst = max(worst, float(np.nanmax(np.abs(a[key] - b[key]))) if same_gaps and np.isfinite(a[key]).any() else np.inf)
            both = honest.as_reported(t0, a["volume"]), fooled.as_reported(t0, b["volume"])
            worst = max(worst, float(np.nanmax(np.abs(both[0] - both[1]))))
            checked += 1
    print(f"3. the model's forecast with nonsense written over everything from the origin on, at {checked} origins on two days "
          f"({bench.scored_days[3]:%d %b}, {bench.scored_days[9]:%d %b}): largest change {worst:.2e}")

    df = load_traffic(track_b_dir)                                    # training weeks only
    cut_worst, cut_gaps, cut_checked = 0.0, True, 0
    for i, d in enumerate(bench.scored_days):
        row = int(np.argmax(bench.dates == d)) + 12 * ((3 + 5 * i) % 24)          # one of the bench's origins, a different hour each day
        if row not in bench.origins:
            continue
        origin = bench.local[row]
        short = forecast.extended(camera_tables(df[df["bin_start_utc"] < origin].reset_index(drop=True)), 288 + model.STEPS)   # the table stops at the origin
        t0 = int(short["local"].get_indexer([origin])[0])                         # the origin's row and the day's first row, as forecast.run finds them
        dates = np.asarray(short["local"].date)
        start = int(np.argmax(dates == dates[t0]))
        alone = forecast.with_factor(forecast.state(short, start, t0))           # not forecast.run: it refuses a day with under 8 days before it, and the bench scores 4 Oct
        mine = model.forecaster(alone)(t0)
        mine["volume_reported"] = alone.as_reported(t0, mine["volume"])
        full = bench.day(d)
        day = full.hidden()
        predict = model.forecaster(day)
        day.reveal(full, row)
        theirs = predict(row)
        theirs["volume_reported"] = day.as_reported(row, theirs["volume"])
        for key in ("volume", "volume_reported", "speed", "speed_reported"):
            # onto the bench's cameras: one with no row before the origin is not in the cut table, and the bench must have no forecast for it either
            on_bench = pd.DataFrame(mine[key], columns=list(short["vehicles"].columns)).reindex(columns=bench.cams).to_numpy()
            diff, same_gaps = compare(on_bench, theirs[key])                      # infinite unless both hold finite values
            cut_worst, cut_gaps = max(cut_worst, diff), cut_gaps and same_gaps
        cut_checked += 1
    print(f"4. the model's forecast rebuilt from a table cut off at the origin (the scored readings do not exist in it), at {cut_checked} origins, "
          f"one on each scored day: largest difference from the bench's forecast {cut_worst:.2e}, same gaps: {cut_gaps}")
    ok = (seen["leaks"] + after + held_back == 0 and same and worst < 1e-9
          and cut_checked == len(bench.scored_days) and cut_worst < 1e-9 and cut_gaps)
    print(f"the backtest is a forecast test: at all {seen['origins']} origins what a forecaster is handed is blank from the origin on (1) and "
          f"the targets are the cameras' later rows (2); the model reads nothing from the origin on ({checked} origins, 3); and at {cut_checked} "
          "origins, one on each scored day, its forecast is the one it makes from a table that stops at the origin (4)"
          if ok else "SOMETHING REACHES THE ANSWERS, OR A CHECK DID NOT RUN")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
