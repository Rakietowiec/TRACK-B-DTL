"""Before Step 3: what the fill-in baseline works with.

The brief's baseline for filling in space (README): on each road leg in camera_routing_legs.geojson,
the speed at a point is interpolated linearly between the speeds of the two end cameras of each
route covering the leg, by drive-time position, and averaged over the active routes (those whose
end cameras have a reading). Before we can evaluate against it, what does it work with?

  1. Legs and routes: how many, how long, how many routes cover a leg, which cameras end them.
  2. The routes' end cameras: how many have speed that isn't traffic speed (D11), the dropout,
     or a measured calibration factor.
  3. Scale: raw speeds sit on very different scales from camera to camera (Step 1), so a line
     between two raw readings mixes two scales. How different are a route's two ends, raw and
     with the calibration factors where both ends have one?
  4. Coverage over time: the share of legs with at least one active route in each bin, as the
     production map would see it (any reading counts) and without the D11 cameras.
  5. Hiding a camera: Step 3 will test fill-in by hiding cameras. If a camera is hidden, the routes
     ending at it go inactive. Does the baseline still give a value at its spot, from routes that
     pass by without ending there? For each camera: its nearest leg, and that leg's other routes.

Training weeks only (D17).

Usage:  python analysis/step3_evaluation/step3_legs.py data/DTL_phase2_data/track_b [out/step3_legs.json]
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from clean import dropout_family, unusable_speed, without_dropout
from load import load_static, load_traffic
from tables import camera_tables


def read_legs(track_b_dir):
    g = json.load(open(Path(track_b_dir) / "camera_routing_legs.geojson"))
    legs, routes, shapes = [], [], {}
    for ft in g["features"]:
        pts = np.array(ft["geometry"]["coordinates"], float)
        length = float(np.hypot(*np.diff(pts, axis=0).T).sum())
        lid = ft["properties"]["leg_id"]
        shapes[lid] = pts
        legs.append({"leg": lid, "length_m": length, "routes": len(ft["properties"]["camera_routes"])})
        for r in ft["properties"]["camera_routes"]:
            routes.append({"leg": lid, "from": r["from_camera_code"], "to": r["to_camera_code"]})
    return pd.DataFrame(legs).set_index("leg"), pd.DataFrame(routes), shapes


def distance_to_line(p, pts):
    """Shortest distance (m) from point p to the polyline pts."""
    a, b = pts[:-1], pts[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab ** 2).sum(axis=1), 1e-12), 0, 1)
    return float(np.hypot(*(a + t[:, None] * ab - p).T).min())


def main(track_b_dir, out_path=None):
    T = camera_tables(load_traffic(track_b_dir))
    L, S = T["local"], T["speed"]
    bad, _ = unusable_speed(S, T["reported"], T["vehicles"])
    _, hit = without_dropout(T["vehicles"], L, hindsight=True)
    family = dropout_family(hit, T["reported"])
    cams = load_static(track_b_dir, "cameras").set_index("camera_code")
    legs, routes, shapes = read_legs(track_b_dir)
    pairs = routes[["from", "to"]].drop_duplicates()
    ends = sorted(set(pairs["from"]) | set(pairs["to"]))
    res = {}

    # 1. Legs and routes.
    print("=== 1. Legs and routes")
    print(f"  {len(legs)} legs, {legs.length_m.sum() / 1000:.1f} km in all (median leg {legs.length_m.median():.0f} m); "
          f"{len(pairs)} distinct routes; routes per leg: median {legs.routes.median():.0f}, "
          f"range {legs.routes.min()}-{legs.routes.max()}")
    in_data = [c for c in ends if c in S.columns]
    print(f"  {len(ends)} cameras end a route; {len(in_data)} of them are in the traffic data")
    res["legs"] = {"legs": len(legs), "km": legs.length_m.sum() / 1000, "routes": len(pairs), "end cameras": len(ends)}

    # 2. The end cameras.
    calibrated = cams.speed_calibration_factor.notna()
    print("\n=== 2. The routes' end cameras")
    rows = {"speed not traffic speed (D11)": [c for c in ends if c in bad],
            "with the dropout": [c for c in ends if c in family.index and family[c]],
            "with a measured calibration factor": [c for c in ends if c in cams.index and calibrated[c]]}
    for k, v in rows.items():
        print(f"  {k}: {len(v)} of {len(ends)}  ({', '.join(v)})")
    routes_bad = pairs["from"].isin(bad) | pairs["to"].isin(bad)
    both_cal = pairs["from"].map(calibrated).fillna(False) & pairs["to"].map(calibrated).fillna(False)
    print(f"  routes with a D11 camera at either end: {routes_bad.sum()} of {len(pairs)}; "
          f"routes with a calibration factor at both ends: {int(both_cal.sum())}")
    legs_bad_only = routes.assign(bad=routes["from"].isin(bad) | routes["to"].isin(bad)).groupby("leg").bad.all()
    print(f"  legs whose every route has a D11 camera at an end: {int(legs_bad_only.sum())} of {len(legs)}")
    res["ends"] = {k: v for k, v in rows.items()}

    # 3. Scale.
    med = S.median()
    raw = pairs.assign(a=pairs["from"].map(med), b=pairs["to"].map(med)).dropna()
    raw = raw[~(raw["from"].isin(bad) | raw["to"].isin(bad))]
    ratio = np.maximum(raw.a, raw.b) / np.minimum(raw.a, raw.b)
    print("\n=== 3. How far apart a route's two ends read (median raw speed, larger / smaller), routes without D11 cameras")
    q = ratio.quantile([0.25, 0.5, 0.75, 0.9])
    print(f"  {len(ratio)} routes: median {q[0.5]:.2f}, quartiles {q[0.25]:.2f}-{q[0.75]:.2f}, 90th percentile {q[0.9]:.2f}, "
          f"max {ratio.max():.2f}; over 2: {(ratio > 2).mean():.0%} of routes")
    f = cams.speed_calibration_factor
    cal = raw[raw["from"].map(f).notna() & raw["to"].map(f).notna()]
    if len(cal):
        r_raw = np.maximum(cal.a, cal.b) / np.minimum(cal.a, cal.b)
        ca, cb = cal.a * cal["from"].map(f), cal.b * cal["to"].map(f)
        r_cal = np.maximum(ca, cb) / np.minimum(ca, cb)
        print(f"  the {len(cal)} routes with a factor at both ends: median ratio raw {r_raw.median():.2f}, "
              f"calibrated {r_cal.median():.2f}")
    res["scale"] = {"median": q[0.5], "q25": q[0.25], "q75": q[0.75], "q90": q[0.9], "over 2": float((ratio > 2).mean())}

    # 4. Coverage over time.
    has = S.notna()
    print("\n=== 4. Share of legs with at least one active route, per bin")
    cover = {}
    for name, ok in [("as the production map sees it (any reading)", has),
                     ("without the D11 cameras", has.drop(columns=[c for c in bad if c in has.columns]))]:
        active = []
        for _, r in pairs.iterrows():
            a = ok[r["from"]] if r["from"] in ok.columns else pd.Series(False, index=ok.index)
            b = ok[r["to"]] if r["to"] in ok.columns else pd.Series(False, index=ok.index)
            active.append((a & b).to_numpy())
        active = pd.DataFrame(np.array(active).T, index=ok.index,
                              columns=pd.MultiIndex.from_frame(pairs[["from", "to"]]))
        leg_cov = []
        for lid, g in routes.groupby("leg"):
            cols = list(zip(g["from"], g["to"]))
            leg_cov.append(active[cols].any(axis=1).to_numpy())
        share = np.array(leg_cov).mean(axis=0)
        q = np.quantile(share, [0.1, 0.5, 0.9])
        cover[name] = {"median": float(q[1]), "10th percentile": float(q[0]), "90th percentile": float(q[2])}
        print(f"  {name}: median {q[1]:.0%} of legs, 10th-90th percentile of bins {q[0]:.0%}-{q[2]:.0%}")
    res["coverage"] = cover

    # 5. Hiding a camera.
    rows = []
    for c in S.columns:
        p = cams.loc[c, ["x_m", "y_m"]].to_numpy(float)
        dist = {lid: distance_to_line(p, pts) for lid, pts in shapes.items()}
        lid = min(dist, key=dist.get)
        on_leg = routes[routes.leg == lid]
        others = on_leg[(on_leg["from"] != c) & (on_leg["to"] != c)]
        usable = others[~(others["from"].isin(bad) | others["to"].isin(bad))]
        rows.append({"camera": c, "nearest leg (m)": dist[lid], "routes on it": len(on_leg),
                     "not ending at the camera": len(others), "of those, without D11 cameras": len(usable),
                     "ends a route": c in ends})
    t5 = pd.DataFrame(rows).set_index("camera")
    near = t5[t5["nearest leg (m)"] <= 30]
    print(f"\n=== 5. Hiding a camera: {len(near)} of {len(t5)} cameras lie within 30 m of a leg "
          f"(median {near['nearest leg (m)'].median():.0f} m); {int(t5['ends a route'].sum())} end a route")
    can = near[near["of those, without D11 cameras"] > 0]
    print(f"  with the camera hidden, the baseline still has a route past its spot at {len(can)} of them "
          f"(median {can['of those, without D11 cameras'].median():.0f} routes); "
          f"at {len(near) - len(can)} it has none: {', '.join(near.index.difference(can.index))}")
    testable = [c for c in can.index if c not in bad]
    print(f"  of those {len(can)}, cameras whose own speed can serve as the hidden truth (not D11): {len(testable)}")
    print(f"  cameras further than 30 m from any leg: {', '.join(t5.index.difference(near.index)) or 'none'}")
    res["hiding"] = t5.round(1).to_dict(orient="index")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
