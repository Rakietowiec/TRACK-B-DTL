"""First-pass scan of the Track B static files. Usage: python analysis/step0_scan/scan_static.py <track_b dir>"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys, json, os
import numpy as np
import pandas as pd

pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 80)
root = sys.argv[1]


def head(title):
    print("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100)


# ---------------------------------------------------------------- CSVs
for name in ["cameras", "junctions", "camera_junctions", "junction_neighbours", "uturns"]:
    df = pd.read_csv(os.path.join(root, "static", name + ".csv"))
    head(f"static/{name}.csv  rows={len(df)}  cols={len(df.columns)}")
    info = pd.DataFrame({"dtype": df.dtypes.astype(str), "non_null": df.notna().sum(), "n_unique": df.nunique()})
    print(info)
    print("\nfirst 4 rows:")
    print(df.head(4).to_string())

cams = pd.read_csv(os.path.join(root, "static", "cameras.csv"))
head("cameras.csv: categorical columns")
for c in cams.columns:
    if cams[c].nunique() <= 15:
        print(f"\n{c}:")
        print(cams[c].value_counts(dropna=False).to_string())
head("cameras.csv: numeric columns")
print(cams.describe().T.to_string())

# ---------------------------------------------------------------- GeoJSON
for name in ["road_network", "camera_routing_legs"]:
    with open(os.path.join(root, name + ".geojson")) as f:
        g = json.load(f)
    feats = g["features"]
    head(f"{name}.geojson  features={len(feats)}  top-level keys={list(g.keys())}")
    gtypes = pd.Series([ft["geometry"]["type"] for ft in feats]).value_counts()
    print("geometry types:", gtypes.to_dict())
    props = pd.DataFrame([ft["properties"] for ft in feats])
    lens = []
    for ft in feats:
        xy = np.asarray(ft["geometry"]["coordinates"], float)
        if ft["geometry"]["type"] == "LineString":
            lens.append(np.hypot(*np.diff(xy, axis=0).T).sum())
        else:
            lens.append(np.nan)
    props["_length_m"] = lens
    simple = [c for c in props.columns if not props[c].map(lambda v: isinstance(v, (list, dict))).any()]
    nested = [c for c in props.columns if c not in simple]
    info = pd.DataFrame({"dtype": props[simple].dtypes.astype(str), "non_null": props[simple].notna().sum(),
                         "n_unique": props[simple].nunique()})
    print(info)
    print("nested property columns:", nested)
    print(f"\ntotal length: {np.nansum(lens)/1000:.1f} km; per-feature length m: "
          f"min {np.nanmin(lens):.1f}, median {np.nanmedian(lens):.1f}, max {np.nanmax(lens):.1f}")
    for c in simple:
        if c != "_length_m" and props[c].nunique() <= 12:
            vc = props.groupby(c, dropna=False)["_length_m"].agg(["count", "sum"])
            vc["km"] = (vc["sum"] / 1000).round(1)
            print(f"\n{c}:")
            print(vc[["count", "km"]].to_string())
    allxy = np.vstack([np.asarray(ft["geometry"]["coordinates"], float) for ft in feats
                       if ft["geometry"]["type"] == "LineString"])
    print(f"\nextent: x {allxy[:,0].min():.0f}..{allxy[:,0].max():.0f} m, y {allxy[:,1].min():.0f}..{allxy[:,1].max():.0f} m")
    for c in nested:
        ex = props[c].dropna().iloc[0]
        print(f"\nexample of nested '{c}' (first feature): {json.dumps(ex)[:400]}")
        n = props[c].map(lambda v: len(v) if isinstance(v, list) else 0)
        print(f"items per feature: min {n.min()}, median {n.median()}, max {n.max()}, total {n.sum()}")
        if isinstance(ex, list) and ex and isinstance(ex[0], dict):
            flat = pd.DataFrame([d for v in props[c] if isinstance(v, list) for d in v])
            print("keys:", list(flat.columns))
            camcols = [k for k in flat.columns if "camera" in k]
            used = pd.unique(flat[camcols].values.ravel())
            print(f"distinct cameras referenced: {len(used)}; distinct ordered pairs: {len(flat[camcols].drop_duplicates())}")
            with open(os.path.join(os.path.dirname(__file__), "leg_cameras.txt"), "w") as fo:
                fo.write("\n".join(sorted(map(str, used))))
