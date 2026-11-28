"""Two checks of forecast.py, on the training weeks only.

1. Does it give the bench's forecast? For a few origins the command's forecast is compared with
   the model's forecast on the bench (evaluate.py), which is what all reported scores come from;
   and the network index it writes with the index the bench scores (the same cameras, D24).
2. Does it use anything from after the moment of the forecast? The whole forecast (points,
   intervals, and the three files it writes) is made twice: once from a table that still holds the
   later days, once from a table that ends at the origin. The two must be identical.

Usage:  python tests/test_forecast.py data/DTL_phase2_data/track_b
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
from evaluate import Bench
from load import LOCAL_TZ, load_traffic
from tables import camera_tables

ORIGINS = ("2026-10-06 09:00", "2026-10-11 00:00", "2026-10-16 18:00")


def compare(a, b):
    """(largest absolute difference, same gaps) of two outputs. The difference is infinite unless
    both hold finite values and differ by a finite amount wherever they hold a value: an output
    that is empty (all NaN) must not pass as "no difference"."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    same = a.shape == b.shape and bool((np.isnan(a) == np.isnan(b)).all())
    if not same:
        return np.inf, False
    diff = np.abs(a - b)[~np.isnan(a)]
    return (float(diff.max()) if diff.size and np.isfinite(diff).all() else np.inf), True


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    bench = Bench(track_b_dir)
    base = camera_tables(load_traffic(track_b_dir))
    tables = forecast.extended(base, 288 + model.STEPS)
    worst, index_worst = 0.0, 0.0
    fc = bench.run(model.forecaster)
    for text in ORIGINS:
        t0 = int(tables["local"].get_indexer([pd.Timestamp(text, tz=LOCAL_TZ)])[0])
        _, mine = forecast.run(tables, t0, intervals=False)
        full = bench.day(bench.dates[t0])
        day = full.hidden()
        predict = model.forecaster(day)
        day.reveal(full, t0)
        theirs = predict(t0)
        theirs["volume_reported"] = day.as_reported(t0, theirs["volume"])
        for key in ("volume", "volume_reported", "speed", "speed_reported"):
            diff, same = compare(mine[key], theirs[key])
            worst = max(worst, diff)
            print(f"origin {text}  {key:16s} largest difference {diff:.2e}   same gaps: {same}")
        day_m, f_m = forecast.run(tables, t0, intervals=False)
        five_m, _, network, _ = forecast.frames(tables, day_m, f_m, t0, False)
        network_flags = {v: five_m[f"in_{v}_index"] for v in ("volume", "speed")}
        j = list(bench.origins).index(t0)
        for v in ("volume", "speed"):                                   # the index as the bench scores it, the model alone
            inside = bench.index_cameras({"model": fc}, v)[j]
            theirs_index = np.nanmean(np.where(inside, fc[(v, "underlying")][j] / bench.scale[v], np.nan), axis=1)
            diff, same = compare(network[f"{v}_index"], theirs_index)
            rel = diff / np.nanmean(theirs_index)
            index_worst = max(index_worst, rel)
            flags = network_flags[v].to_numpy(bool).reshape(model.STEPS, -1)
            print(f"origin {text}  {v} index ({int(inside[0].sum())} cameras) largest difference {rel:.1e} of the index   same gaps: {same};"
                  f" cameras flagged in_{v}_index as the bench counts them: {bool((flags == inside).all())}")
            index_worst = max(index_worst, 0.0 if (flags == inside).all() else 1.0)
    print("forecast.py reproduces the bench" if worst < 1e-9 else "DIFFERENT from the bench")
    print("its network index is the one the bench scores" if index_worst < 1e-6 else "ITS NETWORK INDEX IS NOT THE ONE THE BENCH SCORES")

    text = "2026-10-14 12:35"
    origin = pd.Timestamp(text, tz=LOCAL_TZ)
    df = load_traffic(track_b_dir)
    short = forecast.extended(camera_tables(df[df["bin_start_utc"] < origin].reset_index(drop=True)), 288 + model.STEPS)
    t0 = int(tables["local"].get_indexer([origin])[0])
    quiet = lambda *a, **k: None
    _, with_later = forecast.run(tables, t0, say=quiet)
    _, without = forecast.run(short, t0, say=quiet)
    pairs = [compare(with_later[k], without[k]) for k in with_later]
    largest, gaps = max(diff for diff, _ in pairs), all(same for _, same in pairs)
    print(f"origin {text}: {len(with_later)} outputs (points, intervals, network) made with and without the data after the origin: "
          f"largest difference {largest:.2e}, same gaps: {gaps}")
    files = [forecast.frames(t, *forecast.run(t, t0, say=quiet), t0, True)[:3] for t in (tables, short)]
    file_pairs = [compare(a[c].to_numpy(float), b[c].to_numpy(float)) for a, b in zip(*files) for c in a.columns
                  if pd.api.types.is_numeric_dtype(a[c]) or pd.api.types.is_bool_dtype(a[c])]
    file_largest, file_gaps = max(d for d, _ in file_pairs), all(g for _, g in file_pairs)
    print(f"origin {text}: the three files' {len(file_pairs)} numeric columns made with and without the data after the origin: "
          f"largest difference {file_largest:.2e}, same gaps: {file_gaps}")
    clean = largest < 1e-9 and gaps and file_largest < 1e-9 and file_gaps
    print("forecast.py uses nothing from after the origin" if clean else "THE FORECAST DEPENDS ON LATER DATA")
    return worst < 1e-9 and index_worst < 1e-6 and clean


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
