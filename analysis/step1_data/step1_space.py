"""Step 1.4: how do cameras relate in space?

For each camera, its departure from its own daily pattern (log of value / profile), averaged to
5, 15 and 60 minutes. Then the correlation of departures between every pair of cameras, against:

  - whether the two cameras are at the same site,
  - straight-line distance,
  - distance along the road network (shortest path, treating every street as two-way for now).

Also each camera's correlation with the average departure of all the others (a city-wide
component). Speed is done twice: all hours, and leaving out 17:00-20:00 local, because the dusk
step (Step 1.2) moves every camera at once and could look like real spatial agreement.

Training weeks only (D17). Speed leaves out the six cameras whose speed isn't traffic speed (D11).
Volume uses every camera, with dropout bins, blind spells and edge bins masked (clean.trusted_tables).

Second version (HISTORY.md; the first is in commit cf2bd80). The first used every camera for speed,
and for volume dropped the 20 dropout cameras whole (a provisional rule, now archive/dropout_cameras.py),
which also removed most of the same-site and near pairs from the volume table.

Usage:  python analysis/step1_data/step1_space.py data/DTL_phase2_data/track_b [out/step1_space.json]
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from clean import trusted_tables
from load import load_static, load_traffic
from tables import camera_tables, daily_profile, usual_pattern

LIKELY_HOLIDAYS = [date(2026, 10, 2)]
RESOLUTIONS = {"5 min": 1, "15 min": 3, "60 min": 12}
BANDS = [(0, 300), (300, 700), (700, 1500), (1500, 3000), (3000, 10_000)]
MIN_OVERLAP = {"5 min": 300, "15 min": 100, "60 min": 40}


def road_distances(track_b_dir, cams):
    """Shortest road distance (m) between cameras, each snapped to the nearest road node."""
    g = json.load(open(Path(track_b_dir) / "road_network.geojson"))
    node_id, xy, rows, cols, w = {}, [], [], [], []

    def node(p):
        k = (round(p[0]), round(p[1]))                          # join segment ends within ~1 m
        if k not in node_id:
            node_id[k] = len(xy)
            xy.append(k)
        return node_id[k]

    for ft in g["features"]:
        if ft["geometry"]["type"] != "LineString":
            continue
        pts = ft["geometry"]["coordinates"]
        for a, b in zip(pts[:-1], pts[1:]):
            i, j = node(a), node(b)
            d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            rows += [i, j]
            cols += [j, i]
            w += [d, d]
    xy = np.array(xy, float)
    graph = coo_matrix((w, (rows, cols)), shape=(len(xy), len(xy))).tocsr()
    cxy = cams[["x_m", "y_m"]].to_numpy()
    snap = np.array([np.argmin(np.hypot(*(xy - p).T)) for p in cxy])
    snap_dist = np.hypot(*(xy[snap] - cxy).T)
    dist = dijkstra(graph, directed=False, indices=np.unique(snap))
    lookup = {n: k for k, n in enumerate(np.unique(snap))}
    D = np.array([[dist[lookup[a], b] for b in snap] for a in snap])
    return pd.DataFrame(D, index=cams.index, columns=cams.index), pd.Series(snap_dist, index=cams.index)


def departures(table, local, log_offset=0.0):
    prof = daily_profile(table, local, np.ones(len(local), bool), smooth_bins=3, exclude_dates=LIKELY_HOLIDAYS)(local)
    return np.log(table + log_offset) - np.log(prof + log_offset)


def block_mean(dep, k):
    if k == 1:
        return dep
    grp = np.arange(len(dep)) // k
    m = dep.groupby(grp).mean()
    n = dep.notna().groupby(grp).sum()
    return m.where(n >= (k + 1) // 2)


def pair_table(dep, sites, straight, road, min_overlap):
    cams = dep.columns
    C = dep.corr(min_periods=min_overlap)
    rows = []
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            if pd.notna(C.loc[a, b]):
                rows.append({"a": a, "b": b, "corr": C.loc[a, b], "same_site": sites[a] == sites[b],
                             "straight_m": straight.loc[a, b], "road_m": road.loc[a, b]})
    return pd.DataFrame(rows)


def summarise(pairs, label):
    out = {"same site": pairs[pairs.same_site]["corr"].median()}
    other = pairs[~pairs.same_site]
    for lo, hi in BANDS:
        for kind in ("straight_m", "road_m"):
            sel = other[(other[kind] >= lo) & (other[kind] < hi)]
            out[f"{kind[:-2]} {lo}-{hi} m"] = sel["corr"].median() if len(sel) else np.nan
            out[f"n {kind[:-2]} {lo}-{hi} m"] = len(sel)
    out["rank corr(corr, road distance), other sites"] = other["corr"].corr(other["road_m"], method="spearman")
    return pd.Series(out, name=label)


def main(track_b_dir, out_path=None):
    df = load_traffic(track_b_dir)
    T = camera_tables(df)
    L = T["local"]
    cams = load_static(track_b_dir, "cameras").set_index("camera_code").loc[T["speed"].columns]
    straight = pd.DataFrame(np.hypot(cams.x_m.to_numpy()[:, None] - cams.x_m.to_numpy()[None, :],
                                     cams.y_m.to_numpy()[:, None] - cams.y_m.to_numpy()[None, :]),
                            index=cams.index, columns=cams.index)
    road, snap = road_distances(track_b_dir, cams)
    print(f"cameras snapped to the road network: median {snap.median():.0f} m away, max {snap.max():.0f} m "
          f"({snap.idxmax()}); unreachable pairs: {int(np.isinf(road.values).sum() / 2)}")
    print(f"road distance / straight-line distance for cameras at different sites: median "
          f"{np.nanmedian((road / straight).where(straight > 50).values):.2f}")

    C = trusted_tables(T, usual_pattern, hindsight=True)      # past data: hindsight masks
    bad, hit, Vm = C["unusable"], C["dropout"], C["volume"]
    print(f"speed: {T['speed'].shape[1] - len(bad)} cameras, left out (D11): {', '.join(bad)}; "
          f"volume: all {Vm.shape[1]} cameras, {int(hit.values.sum()):,} dropout bins masked")
    dusk = np.asarray((L.hour >= 17) & (L.hour < 20))
    speed_dep = departures(C["speed"], L)
    speed_no_dusk = speed_dep.copy()
    speed_no_dusk.loc[dusk] = np.nan
    variants = {
        "speed, all hours": speed_dep,
        "speed, without 17-20 h": speed_no_dusk,
        "volume, all hours": departures(Vm, L, log_offset=1.0),
    }
    res = {}
    for name, dep in variants.items():
        table = {}
        for rname, k in RESOLUTIONS.items():
            d = block_mean(dep, k)
            pairs = pair_table(d, cams.site, straight, road, MIN_OVERLAP[rname])
            s = summarise(pairs, rname)
            # Correlation with the average of all other cameras (a city-wide component).
            city = [d[c].corr(d.drop(columns=c).mean(axis=1)) for c in d.columns]
            s["with the city average (median camera)"] = np.nanmedian(city)
            table[rname] = s
        t = pd.DataFrame(table)
        print(f"\n=== {name}: median correlation of departures between camera pairs")
        show = [i for i in t.index if not i.startswith("n ")]
        print(t.loc[show].round(2).to_string())
        print("pairs per band (straight-line, 5 min):",
              {i.replace("n straight ", ""): int(t.loc[i, "5 min"]) for i in t.index if i.startswith("n straight")})
        res[name] = t.round(4).to_dict()

    # By camera family (added after review): do cameras agree by where they are, or by what type
    # they are? Pairs at different sites more than 300 m apart by road, 5-minute departures.
    family = C["family"]
    print("\n=== by camera family: median correlation of 5-minute departures, other sites more than 300 m apart by road")
    rows = {}
    for name in ("speed, all hours", "volume, all hours"):
        pairs = pair_table(variants[name], cams.site, straight, road, MIN_OVERLAP["5 min"])
        pairs = pairs[~pairs.same_site & (pairs.road_m > 300)]
        kind = pairs.a.map(family).astype(int) + pairs.b.map(family).astype(int)
        for k, label in [(0, "both without the dropout"), (2, "both with the dropout"), (1, "one of each")]:
            sel = pairs[kind == k]
            rows[f"{name.split(',')[0]}, {label}"] = {"all such pairs": sel["corr"].median(), "pairs": len(sel),
                                                      "beyond 1500 m": sel[sel.road_m > 1500]["corr"].median(),
                                                      "pairs beyond 1500 m": int((sel.road_m > 1500).sum())}
    print(pd.DataFrame(rows).T.round(2).to_string())
    res["by_family"] = pd.DataFrame(rows).T.round(4).to_dict(orient="index")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
