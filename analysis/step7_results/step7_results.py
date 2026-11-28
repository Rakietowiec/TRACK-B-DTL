"""Step 7: the results tables for the write-up, on the bench (4-16 Oct) or, with --final, on the final week.

One place for the comparison the brief asks for: the model against last value, the same slot one
week earlier and the pattern, on the same targets, with the breakdowns. It scores with its own
arithmetic (not Bench.score), so the two check each other.

  last value, raw          the camera's latest reading in the hour before the forecast, as reported
                           (forecasts are made on the full hour, and the bin before the full hour is
                           a dropout bin on the dropout cameras: their worst case)
  last value               the latest reading that is not a dropout, blind or edge bin, with the
                           dropout applied to the forecast as the model does
  last week, raw           the reading in the same 5-minute bin one week earlier
  pattern                  the day-type profile of the earlier days
  model                    pattern x levels, weights per camera (D21), model.py

Targets: hourly means of what the cameras report, per hour ahead. Error: mean absolute error /
camera median, %. Three summaries, because a few cameras carry the mean: the mean over cameras
(every camera counts the same), the median camera, and all targets pooled.

Usage:  python analysis/step7_results/step7_results.py data/DTL_phase2_data/track_b
        python analysis/step7_results/step7_results.py data/DTL_phase2_data/track_b --final     the final test on 17-23 Oct (D17); it loads the
                                                                         final week, so run it only when the code is frozen
        python analysis/step7_results/step7_results.py data/DTL_phase2_data/track_b --rehearse  the same code path a week earlier, on training data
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
from clean import trusted_tables
from evaluate import HOURS, STEPS, Bench
from load import TEST_START
from step3_baselines import last_value, last_week, pattern
from tables import HOLIDAYS, usual_pattern

H = [f"{h} h" for h in HOURS]
FEW = 72            # a camera with fewer scored hours than this (three days) is shown apart


def with_new_factor(make):
    """A bench forecaster with the dropout factor of model.dropout_factor instead of the bench's first rule."""
    def wrapped(day):
        day.dropout_factor = model.dropout_factor(day.raw_volume, day.dropout, model.patterns(day.usual, day.local, day.start, 1), day.start)
        return make(day)
    return wrapped


def clean_last_value(day):
    """Last value from the cleaned readings, reported with the dropout applied (not the raw reading)."""
    inner = last_value(day)

    def predict(t0):
        f = inner(t0)
        return {"volume": f["volume"], "speed": f["speed"], "speed_reported": np.where(np.isnan(f["speed"]), f["speed_reported"], f["speed"])}
    return predict


def freeze_groups(bench):
    """For the final week: which cameras have usable speed (D11) and which show the dropout (D10) is
    judged on the training weeks only, so the tables' groups are fixed before the final week is seen."""
    n = int((bench.local < TEST_START).sum())
    cut = {k: (v[:n] if k == "local" else v.iloc[:n]) for k, v in bench.T.items()}
    H = trusted_tables(cut, usual_pattern, hindsight=True)
    bench.unusable = [c in H["unusable"] for c in bench.cams]
    bench.family = H["family"].reindex(bench.cams).to_numpy()


def hourly_errors(bench, runs, variable):
    """{name: (origins, 6, cameras)}: |forecast - reported| of the hour's mean, % of the camera's median,
    for each of the forecasts in `runs`. The hour's means are taken over the same 5-minute bins for all
    of them: the bins with a reported reading and a forecast from every one. NaN where the hour has
    fewer than 6 such bins."""
    y = bench.targets(variable, "reported")
    ok = np.isfinite(y)
    for f in runs.values():
        ok = ok & np.isfinite(f[(variable, "reported")])
    ok = ok.reshape(len(y), 6, 12, -1)
    n = ok.sum(axis=2)
    mean = lambda a: np.where(ok, a.reshape(ok.shape), 0).sum(axis=2) / np.maximum(n, 1)
    return {k: np.where(n >= 6, np.abs(mean(f[(variable, "reported")]) - mean(y)), np.nan) / bench.scale[variable] * 100
            for k, f in runs.items()}


def summary(errors, cameras, how="mean"):
    """errors: (cases, 6, cameras) -> six numbers. how: mean over cameras, median camera, or pooled."""
    e = errors[:, :, cameras]
    if how == "pooled":
        return np.nanmean(e, axis=(0, 2))
    per_camera = np.nanmean(e, axis=0)
    return np.nanmean(per_camera, axis=1) if how == "mean" else np.nanmedian(per_camera, axis=1)


def show(title, rows):
    print(f"\n{title}")
    print(pd.DataFrame(rows, index=H).T.round(1).to_string())


def main(track_b_dir, mode=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    final = mode in ("--final", "--rehearse")
    if mode == "--final":
        bench = Bench(track_b_dir, include_test=True, scored=(date(2026, 10, 17), date(2026, 10, 23)))
    elif mode == "--rehearse":
        bench = Bench(track_b_dir, scored=(date(2026, 10, 10), date(2026, 10, 16)))
    else:
        bench = Bench(track_b_dir)
    if final:
        freeze_groups(bench)
    holiday = np.array([[bench.local[min(t + 12 * i + 6, len(bench.local) - 1)].date() in HOLIDAYS for i in range(6)] for t in bench.origins])
    runs = {"last value, raw": bench.run(last_value), "last value": bench.run(with_new_factor(clean_last_value)),
            "last week, raw": bench.run(last_week), "pattern": bench.run(with_new_factor(pattern)),
            "model": bench.run(model.forecaster)}
    old_factor = bench.run(pattern)
    cams = np.array(bench.cams)
    usable = ~np.asarray(bench.unusable)
    days = np.array([bench.dates[t] for t in bench.origins])
    target_hour = np.array([[bench.local[min(t + 12 * i + 6, len(bench.local) - 1)].hour for i in range(6)] for t in bench.origins])
    weekend = np.array([[bench.local[min(t + 12 * i + 6, len(bench.local) - 1)].day_of_week >= 5 for i in range(6)] for t in bench.origins])
    print(f"scored days {bench.scored_days[0]:%d %b} to {bench.scored_days[-1]:%d %b}, forecasts at every full hour ({len(bench.origins)}). Hourly means of what the "
          "cameras report; error = mean absolute error / camera median, %.")

    for variable, group, label in (("volume", np.ones(len(cams), bool), "volume"), ("speed", usable, "speed, cameras with usable speed (D11)")):
        own = hourly_errors(bench, {"model": runs["model"]}, variable)["model"]      # the model's own targets
        scored = np.isfinite(own[:, 0]).sum(axis=0)                       # hours scored one hour ahead, per camera
        silent = group & (scored == 0)
        few = group & (scored > 0) & (scored < FEW)
        main_cams = group & (scored >= FEW)
        print(f"\n\n########## {label}")
        print(f"cameras: {group.sum()} in the group; {silent.sum()} report nothing on the scored days ({', '.join(cams[silent]) or 'none'}); "
              f"{few.sum()} have fewer than {FEW} scored hours ({', '.join(f'{c} {n}' for c, n in zip(cams[few], scored[few])) or 'none'}) "
              f"and are shown apart; {main_cams.sum()} in the tables below (median {int(np.median(scored[main_cams]))} scored hours).")

        C = hourly_errors(bench, runs, variable)                          # all five on the same 5-minute bins
        common = np.isfinite(C["model"])
        in_common = main_cams & (common[:, 0].sum(axis=0) >= FEW)
        print(f"\n=== 1. All five on the same targets ({int(common[:, :, in_common].sum())} camera-hours, {in_common.sum()} cameras; "
              f"{100 * common[:, :, in_common].sum() / np.isfinite(own[:, :, in_common]).sum():.0f}% of the model's targets on these cameras)")
        show("mean over cameras", {k: summary(e, in_common) for k, e in C.items()})
        show("median camera", {k: summary(e, in_common, "median") for k, e in C.items()})
        show("all targets pooled", {k: summary(e, in_common, "pooled") for k, e in C.items()})

        M = hourly_errors(bench, {"pattern": runs["pattern"], "model": runs["model"]}, variable)
        print(f"\n=== 2. The model against the pattern on all the model's targets ({main_cams.sum()} cameras)")
        rows = {f"{k}, {how}": summary(M[k], main_cams, how) for how in ("mean", "median", "pooled") for k in M}
        if variable == "speed":
            rest = main_cams & (cams != "CAM-125")
            rows.update({f"{k}, mean without CAM-125": summary(M[k], rest) for k in M})
        show("pattern and model", rows)
        if few.any():
            show(f"the {few.sum()} cameras with few scored hours, mean over them", {k: summary(M[k], few) for k in M})
        gain = np.nanmean(M["model"], axis=0)[2] - np.nanmean(M["pattern"], axis=0)[2]            # 3 hours ahead, per camera
        order = np.argsort(np.where(main_cams, np.nanmean(M["model"], axis=0)[2], np.nan))
        order = order[:main_cams.sum()]
        line = lambda js: "  ".join(f"{cams[j]} {np.nanmean(M['pattern'], axis=0)[2][j]:.1f}->{np.nanmean(M['model'], axis=0)[2][j]:.1f}" for j in js)
        print(f"\n  3 hours ahead, pattern -> model. Easiest cameras: {line(order[:5])}\n  hardest: {line(order[-5:])}")
        print(f"  the model is better than the pattern by 0.1+ points on {(gain[main_cams] < -0.1).sum()} of {main_cams.sum()} cameras, worse on {(gain[main_cams] > 0.1).sum()}")

        print("\n=== 3. Breakdowns (model against pattern, mean over cameras)")
        blocks = {f"{6 * b:02d}-{6 * b + 6:02d} h": (target_hour // 6 == b) for b in range(4)}
        blocks.update({"Mon-Fri": ~weekend & ~holiday, "Sat-Sun": weekend & ~holiday})
        if holiday.any():
            blocks["holiday"] = holiday
        rows = {}
        for name, mask in blocks.items():
            for k in M:
                rows[f"{name}: {k}"] = summary(np.where(mask[:, :, None], M[k], np.nan), main_cams)
        show("by time of day and day of week of the hour forecast", rows)
        rows = {}
        for name, sel in (("cameras with the dropout", bench.family), ("cameras without", ~bench.family)):
            for k in M:
                rows[f"{name} ({(sel & main_cams).sum()}): {k}"] = summary(M[k], sel & main_cams)
        show("by camera family", rows)

        print("\n=== 4. Last week against the pattern, where the dropout does not decide it")
        P2 = hourly_errors(bench, {"last week, raw": runs["last week, raw"], "pattern": runs["pattern"]}, variable)
        rows = {f"cameras without the dropout: {k}": summary(e, main_cams & ~bench.family) for k, e in P2.items()}
        if not final:
            late = (days >= date(2026, 10, 13))[:, None, None]
            rows.update({f"13-16 Oct, the same cameras: {k}": summary(np.where(late, e, np.nan), main_cams & ~bench.family) for k, e in P2.items()})
        show("mean over cameras", rows)

        if variable == "volume":
            print("\n=== 5. The dropout factor: first rule (median over all history) against the last three days (model.dropout_factor)")
            O = hourly_errors(bench, {"first rule": old_factor, "last three days": runs["pattern"]}, "volume")
            fam = main_cams & bench.family
            show("pattern, cameras with the dropout, mean over cameras", {k: summary(e, fam) for k, e in O.items()})
            if not final:
                early = (days <= date(2026, 10, 5))[:, None, None]
                show("the same on 4-5 Oct", {k: summary(np.where(early, e, np.nan), fam) for k, e in O.items()})

    print("\n\n########## network level (D24): error as % of the index, hourly means. The table: every method on the cameras where all\n"
          "of them have a forecast. 'model alone': the index forecast.py writes, over all the cameras where the model has one.")
    # the network table scores the underlying (cleaned) forecasts, last week's too: its row is not "raw" here
    net = {"last value": runs["last value"], "last week": runs["last week, raw"], "pattern": runs["pattern"], "model": runs["model"]}
    for variable in ("volume", "speed"):
        print(f"\n{variable} index")
        print(bench.score_network(net, variable, hourly=True).round(1).to_string())
        alone = bench.score_network({"model": runs["model"]}, variable, hourly=True).loc["model"]
        print("model alone  " + "  ".join(f"{h} {alone[h]:.1f}" for h in H))
        mean, se = bench.difference(net, "model", "pattern", variable, network=True)
        print("  model minus pattern, day by day: " + "  ".join(f"{h} {mean[h]:+.2f} ± {se[h]:.2f}" for h in H))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
