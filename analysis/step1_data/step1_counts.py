"""Step 1.1: what does the `vehicles` column count?

Track A has two hours of raw detection frames (26 Oct, 08:00-10:00 local) from 13 cameras that are
all among Track B's 50, plus the production 5-minute aggregates for the same cameras and window,
made by the same pipeline as Track B's table. For each camera and 5-minute bin this script counts
vehicles four ways from the frames and compares each with the aggregate's `vehicles`:

  line       vehicles crossing the camera's counting line (from its cumulative line counters)
  new_ids    tracker IDs seen for the first time in the bin (each tracked object once)
  ids_seen   distinct tracker IDs present at any point in the bin
  det_sum    detections summed over every frame in the bin (an object counts once per frame)

A ratio near 1 says which one the aggregate is. Pedestrians are kept apart, as in D6.
Track A's data is from after Track B's period; it is used only to understand the measurement.

It also asks what `avg_speed_kmh` and `moving_vehicles` are (the README leaves the pipeline's
method undocumented on purpose): per camera, bin and class, the aggregate's speed is compared with
three definitions computed from the frames, and the moving count with the tracked objects that move.

Third version (HISTORY.md; the second is in commit cf2bd80): medians skip missing ratios (the second
used np.median, which returns NaN if any ratio is missing, so the pedestrian line ratio printed
"nan"); pedestrians are also compared with their new tracker IDs; the speed check is per camera,
bin and class against three definitions, instead of one pooled ratio.

Usage:  python analysis/step1_data/step1_counts.py data/DTL_phase2_data/track_a [out/step1_counts.json]
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PEDESTRIAN = "person"


def frames_by_bin(path):
    """Per 5-minute bin (UTC, by observed_at): counts from one camera's frame file."""
    rows = defaultdict(lambda: defaultdict(float))
    first_seen = {}                         # tracker id -> bin of first appearance
    first_seen_ped = {}                     # the same for pedestrians
    seen_in_bin = defaultdict(set)          # bin -> tracker ids (vehicles)
    line_points = []                        # (time, vehicle line total, pedestrian line total)
    obj = defaultdict(lambda: [0.0, 0, 0.0, 0])   # (bin, class, id) -> [speed sum, frames, max speed, frames > 0]
    with gzip.open(path, "rt") as f:
        for line in f:
            fr = json.loads(line)
            t = pd.Timestamp(fr["observed_at"])
            b = t.floor("5min")
            r = rows[b]
            r["frames"] += 1
            for ob in fr.get("objects", []):
                ped = ob.get("class") == PEDESTRIAN
                r["det_sum_ped" if ped else "det_sum"] += 1
                if ped:
                    first_seen_ped.setdefault(ob["id"], b)
                else:
                    seen_in_bin[b].add(ob["id"])
                    if ob["id"] not in first_seen:
                        first_seen[ob["id"]] = b
                    sp = ob.get("speed_kmh")
                    if sp is not None:
                        acc = obj[(b, ob.get("class"), ob["id"])]
                        acc[0] += sp
                        acc[1] += 1
                        acc[2] = max(acc[2], sp)
                        acc[3] += sp > 0
            veh_line = ped_line = 0
            for a in fr.get("analytics", []):
                total = sum(l.get("total", 0) for l in a.get("lines", []))
                if a.get("use_case") == "vehicle_counting":
                    veh_line += total
                elif a.get("use_case") == "pedestrian_counting":
                    ped_line += total
            line_points.append((t, veh_line, ped_line))

    out = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    out["new_ids"] = pd.Series(first_seen).value_counts().reindex(out.index, fill_value=0)
    out["new_ids_ped"] = pd.Series(first_seen_ped, dtype=object).value_counts().reindex(out.index, fill_value=0)
    out["ids_seen"] = pd.Series({b: len(s) for b, s in seen_in_bin.items()}).reindex(out.index, fill_value=0)

    # Line crossings in a bin: the counter at the bin's last frame minus the counter at the previous
    # bin's last frame. The first bin has no previous value, so it is left out.
    lp = pd.DataFrame(line_points, columns=["t", "veh", "ped"]).sort_values("t")
    lp["bin"] = lp["t"].dt.floor("5min")
    last = lp.groupby("bin")[["veh", "ped"]].last()
    diffs = last.diff()
    out["line"] = diffs["veh"]
    out["line_ped"] = diffs["ped"]
    out["counter_went_down"] = (diffs["veh"] < 0) | (diffs["ped"] < 0)

    # One row per vehicle object and bin it appears in, by class: its speed sum, frames, maximum.
    objects = pd.DataFrame([(b, c, i, *v) for (b, c, i), v in obj.items()],
                           columns=["bin", "vehicle_class", "id", "sp_sum", "frames", "sp_max", "frames_moving"])
    objects["first_bin"] = objects["id"].map(first_seen)
    return out, objects


def speed_definitions(objects, agg):
    """Per camera, bin and class: the aggregate's speed and moving count next to what the frames give.

    objects: frames_by_bin's object table for all cameras (with a `camera` column).
    agg:     the aggregate rows for vehicle classes.
    """
    o = objects.assign(mean=objects.sp_sum / objects.frames, moving=objects.sp_max > 0)
    k = ["camera", "bin", "vehicle_class"]
    g = o.groupby(k)
    mv = o[o.moving].groupby(k)
    frames = pd.DataFrame({
        "mean of all detections": g.sp_sum.sum() / g.frames.sum(),
        "mean of detections with speed > 0": mv.sp_sum.sum() / mv.frames_moving.sum(),
        "mean over moving vehicles of each one's mean speed": mv["mean"].mean(),
    })
    # Moving count: objects counted in the bin they first appear in (as `vehicles` is, Step 1.1)
    # that move at any point of their track. Class: the one seen in that first bin.
    track = o.groupby(["camera", "id"]).agg(moved=("moving", "any"))
    first = o[o.bin == o.first_bin].drop_duplicates(["camera", "id"]).join(track, on=["camera", "id"])
    frames["objects that move"] = first[first.moved].groupby(k).size()
    a = agg.rename(columns={"camera_code": "camera", "bin_start_utc": "bin"}).set_index(k)
    return a[["vehicles", "moving_vehicles", "stopped_vehicles", "avg_speed_kmh"]].join(frames, how="left")


def main(track_a_dir, out_path=None):
    d = Path(track_a_dir)
    agg = pd.read_parquet(d / "existing_camera_aggregates_5m.parquet", engine="pyarrow")
    agg["is_ped"] = agg["vehicle_class"] == PEDESTRIAN
    a_veh = agg[~agg.is_ped].groupby(["camera_code", "bin_start_utc"])["vehicles"].sum()
    a_ped = agg[agg.is_ped].groupby(["camera_code", "bin_start_utc"])["vehicles"].sum()

    per_bin, objects = [], []
    for f in sorted((d / "camera_frames").glob("*.jsonl.gz")):
        cam = f.name.replace(".jsonl.gz", "")
        fb, ob = frames_by_bin(f)
        fb.index = fb.index.tz_convert("UTC")
        objects.append(ob.assign(camera=cam))
        fb["camera"] = cam
        fb["agg_vehicles"] = [a_veh.get((cam, b), np.nan) for b in fb.index]
        fb["agg_pedestrians"] = [a_ped.get((cam, b), np.nan) for b in fb.index]
        per_bin.append(fb)
        print(f"read {cam}: {int(fb.frames.sum()):,} frames, {fb.frames.sum() / (len(fb) * 300):.1f} frames/s, "
              f"{len(fb)} bins, counter went down in {int(fb.counter_went_down.sum())} bins", flush=True)
    pb = pd.concat(per_bin).rename_axis("bin").reset_index()
    pb = pb[pb.line.notna() & pb.agg_vehicles.notna()]           # bins with every measure

    # The every-third-bin dropout seen in Track B (bins starting at :10, :25, :40, :55): compare the
    # aggregate with the frames in those bins and in the others, per camera.
    pb["third_bin"] = pb["bin"].dt.minute % 15 == 10
    r = pb.assign(ratio=pb.agg_vehicles / pb.new_ids.replace(0, np.nan))
    third = r.groupby(["camera", "third_bin"])["ratio"].median().unstack()
    third.columns = ["agg/new_ids, other bins", "agg/new_ids, :10/:25/:40/:55 bins"]
    print("\nThe dropout: aggregate divided by new tracker IDs, in the third bins and the others:")
    print(third.round(3).to_string())
    hit_cams = third.index[third.iloc[:, 1] < 0.5]
    pb = pb[~pb.camera.isin(hit_cams) | ~pb.third_bin]                              # drop those bins below

    ways = ["line", "new_ids", "ids_seen", "det_sum"]
    print("\nAggregate `vehicles` divided by each frame-based count (median over bins), per camera:")
    tab = pb.groupby("camera").apply(
        lambda g: pd.Series({**{f"agg/{k}": (g.agg_vehicles / g[k].replace(0, np.nan)).median() for k in ways},
                             "frames_per_bin": g.frames.median(), "agg_veh_per_bin": g.agg_vehicles.median(),
                             "line_per_bin": g.line.median(),
                             "agg/frames": (g.agg_vehicles / g.frames).median(),
                             "det_per_frame": (g.det_sum / g.frames).median(),
                             "corr(agg,line)": g.agg_vehicles.corr(g.line),
                             "corr(agg,new_ids)": g.agg_vehicles.corr(g.new_ids)}),
        include_groups=False)
    print(tab.round(3).to_string())

    print("\nHow closely each count tracks the aggregate across all bins (correlation) and the overall ratio:")
    summ = pd.DataFrame({k: {"correlation": pb.agg_vehicles.corr(pb[k]),
                             "sum(agg)/sum(count)": pb.agg_vehicles.sum() / pb[k].sum()} for k in ways}).T
    print(summ.round(3).to_string())

    print("\nPedestrians: aggregate `vehicles` for class person divided by each pedestrian count (median over bins):")
    pp = pb[pb.agg_pedestrians.notna()]
    ped = {k: (pp.agg_pedestrians / pp[k].replace(0, np.nan)) for k in ("line_ped", "new_ids_ped", "det_sum_ped")}
    print("  " + "   ".join(f"agg/{k} {v.median():.3f} ({v.notna().sum()} bins)" for k, v in ped.items()))
    still = sorted(pp.groupby("camera").line_ped.sum().pipe(lambda x: x[x == 0]).index)
    print(f"  cameras whose pedestrian line counter never moved: {', '.join(still) or 'none'}")

    # What are the aggregate's speed and moving count? Per camera, bin and class, dropout bins left out.
    ob = pd.concat(objects, ignore_index=True)
    ob["bin"] = pd.to_datetime(ob["bin"]).dt.tz_convert("UTC").astype(agg.bin_start_utc.dtype)
    ob["first_bin"] = pd.to_datetime(ob["first_bin"]).dt.tz_convert("UTC").astype(agg.bin_start_utc.dtype)
    sd = speed_definitions(ob, agg[~agg.is_ped])
    cam, b = sd.index.get_level_values("camera"), sd.index.get_level_values("bin")
    sd = sd[~(cam.isin(hit_cams) & (b.minute % 15 == 10))]
    print(f"\nSpeed and the moving count, {len(sd):,} camera x bin x class rows:")
    no_speed = sd.avg_speed_kmh.isna()
    print(f"  aggregate speed missing in {no_speed.sum()} rows; moving_vehicles is 0 in {(sd.moving_vehicles == 0).sum()} rows, "
          f"and in {(no_speed & (sd.moving_vehicles == 0)).sum()} of the {no_speed.sum()}")
    r = sd.moving_vehicles / sd["objects that move"]
    print(f"  moving_vehicles / tracked objects that move at any point (counted in their first bin): "
          f"median {r.median():.3f}, correlation {sd.moving_vehicles.corr(sd['objects that move']):.3f}; "
          f"moving / vehicles median {(sd.moving_vehicles / sd.vehicles).median():.3f}")
    print(f"  moving + stopped equals vehicles in {(sd.moving_vehicles + sd.stopped_vehicles == sd.vehicles).mean():.0%} of rows; "
          f"stopped_vehicles > 0 in {(sd.stopped_vehicles > 0).mean():.1%} (max {sd.stopped_vehicles.max():.0f}), "
          "so it is not the rest of `vehicles`")
    print("  aggregate speed against three definitions from the frames:")
    defs = ["mean of all detections", "mean of detections with speed > 0", "mean over moving vehicles of each one's mean speed"]
    rows = {}
    for k in defs:
        ok = sd.avg_speed_kmh.notna() & sd[k].notna()
        q = (sd.avg_speed_kmh / sd[k])[ok]
        rows[k] = {"rows": int(ok.sum()), "median agg/def": q.median(), "IQR of the ratio": q.quantile(0.75) - q.quantile(0.25),
                   "correlation": sd.avg_speed_kmh[ok].corr(sd[k][ok])}
    speed_tab = pd.DataFrame(rows).T
    print(speed_tab.round(3).to_string())
    q = (sd.avg_speed_kmh / sd[defs[2]]).dropna()
    print("  agg / the last definition, median by camera:", q.groupby(level="camera").median().round(2).to_dict())
    print("  and by class:", q.groupby(level="vehicle_class").median().round(2).to_dict())

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"per_camera": tab.round(4).to_dict(orient="index"), "overall": summ.round(4).to_dict(orient="index"),
                   "speed_definitions": speed_tab.round(4).to_dict(orient="index")},
                  open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
