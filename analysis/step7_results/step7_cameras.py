"""Step 7: the errors camera by camera, on the bench (4-16 Oct) or, with --final, on the final week.

The brief asks for results broken down "for example by time of day or by camera"; step7_results.py
gives time of day, day type and camera family, and this script gives every camera. For each camera:
its family (the dropout or not), the hours scored one hour ahead, and the error of the pattern and
of the model at 1, 3 and 6 hours ahead. Error: mean absolute error of the hour's mean of what the
camera reports, as % of the camera's median, both methods on the same 5-minute bins (as in section 2
of step7_results.py). Volume for every camera; speed for the cameras with usable speed (D11).
A camera marked * has fewer than 72 scored hours, so its figures rest on few hours.

Usage:  python analysis/step7_results/step7_cameras.py data/DTL_phase2_data/track_b
        python analysis/step7_results/step7_cameras.py data/DTL_phase2_data/track_b --final     the final week
        python analysis/step7_results/step7_cameras.py data/DTL_phase2_data/track_b --rehearse  a week earlier, training data
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
from datetime import date
import warnings

import numpy as np
import pandas as pd

import model
from evaluate import Bench
from step3_baselines import pattern
from step7_results import FEW, freeze_groups, hourly_errors, with_new_factor

SHOWN = (1, 3, 6)               # hours ahead in the table


def main(track_b_dir, mode=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if mode == "--final":
        bench = Bench(track_b_dir, include_test=True, scored=(date(2026, 10, 17), date(2026, 10, 23)))
    elif mode == "--rehearse":
        bench = Bench(track_b_dir, scored=(date(2026, 10, 10), date(2026, 10, 16)))
    else:
        bench = Bench(track_b_dir)
    if mode in ("--final", "--rehearse"):
        freeze_groups(bench)
    runs = {"pattern": bench.run(with_new_factor(pattern)), "model": bench.run(model.forecaster)}
    cams = np.array(bench.cams)
    usable = ~np.asarray(bench.unusable)
    print(f"scored days {bench.scored_days[0]:%d %b} to {bench.scored_days[-1]:%d %b}, forecasts at every full hour ({len(bench.origins)}). "
          "Hourly means of what the camera reports; error = mean absolute error / camera median, %; pattern and model on the same bins.")
    for variable, group, label in (("volume", np.ones(len(cams), bool), "volume"),
                                   ("speed", usable, "speed, cameras with usable speed (D11)")):
        E = hourly_errors(bench, runs, variable)
        scored = np.isfinite(E["model"][:, 0]).sum(axis=0)
        rows = {}
        for j in np.nonzero(group & (scored > 0))[0]:
            per = {k: np.nanmean(E[k][:, :, j], axis=0) for k in E}
            row = {"family": "dropout" if bench.family[j] else "-", "hours": int(scored[j])}
            for h in SHOWN:
                row[f"pattern {h} h"], row[f"model {h} h"] = per["pattern"][h - 1], per["model"][h - 1]
            rows[cams[j] + (" *" if scored[j] < FEW else "")] = row
        table = pd.DataFrame(rows).T.sort_index()
        silent = cams[group & (scored == 0)]
        print(f"\n########## {label}: {len(table)} cameras with a scored hour; reporting nothing on the scored days: {', '.join(silent) or 'none'}")
        with pd.option_context("display.max_rows", None, "display.width", 200):
            print(table.to_string(float_format=lambda x: f"{x:.1f}"))
        main_rows = table[[not c.endswith("*") for c in table.index]]
        for h in SHOWN:
            gain = main_rows[f"model {h} h"].astype(float) - main_rows[f"pattern {h} h"].astype(float)
            print(f"  {h} h ahead, cameras with {FEW}+ scored hours ({len(main_rows)}): model better than the pattern by 0.1 point or more on "
                  f"{int((gain < -0.1).sum())}, worse on {int((gain > 0.1).sum())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
