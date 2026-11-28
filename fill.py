"""Fill in the bins that have no working reading, camera by camera (the brief's first task).

    python fill.py <data folder> [--history <folder>] [--until "2026-10-17"] [--out out]
                   [--from "2026-10-15"] [--to "2026-10-17"]

For every camera and 5-minute bin without a trusted reading (no row, a dropout bin, a blind
spell, a partial bin next to a gap) it writes an estimate of the underlying volume and speed
with an 80% interval, and says why the bin was filled. Speed is filled only where it is
missing: a dropout bin or a partial bin that has a row keeps the speed the camera sent.

How a bin is estimated. A gap in the past has readings on both sides, so the estimate uses both:

    estimate = pattern x (1 + wb x (level before - 1) + wa x (level after - 1))

  pattern        the camera's usual value for that slot and kind of day, built from the other
                 days (leave one day out)
  level before   the camera's last hour of readings before the gap, divided by its pattern there
  level after    the same for the first hour of readings after the gap
  wb, wa         how much of each level carries to this bin; they depend on how many hours the
                 bin is from the readings on each side (1 to 6; beyond 6 hours a side tells
                 nothing and is left out). Fitted on gaps we make ourselves: every hour of the
                 data is hidden in turn, inside gaps of every length, and estimated from what is
                 around it (Huber's cost, one set of weights for all cameras)

A single missing bin with a reading in the bin before it and in the bin after it (every dropout
bin is one) is estimated from closer by:

    estimate = pattern x level of the readings within 10 minutes

  that level     the readings in the two bins before and the two bins after (those that have one),
                 divided by the pattern there. Nothing is fitted. On single hidden bins it is
                 closer than the hours on each side, most of all on the cameras with the dropout
                 (step5_gaps.py). A dropout bin's speed comes from about 5% of the vehicles and is
                 about twice as noisy (clean.py): it is not used as one of these readings

A camera that is dark at the end of the data has a "before" side only: that is the forecast's
situation, and the first six hours of it are better taken from forecast.py. Far from any reading
the estimate is the pattern alone. Speed of the six cameras whose speed is unusable (D11) is not
filled: there is no trusted speed to learn their pattern from.

Intervals: the 10th and 90th percentiles of the errors on the made-up gaps, per camera and per
distance to the readings on each side; for the single bins, of the errors on made-up single holes.

Roads with no camera at all: the only estimate there is the brief's baseline, interpolation
along a road leg between the end cameras of the routes that use it. --legs writes it for every
leg, at the leg's middle point (its middle vertex), from our completed camera series (so a route
does not drop out when an end camera is dark), without the D11 cameras. It is NOT validated:
hidden cameras show it is far off (step5_fillin.py).

step5_gaps.py tests all of this by hiding stretches of real readings.
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

import model
from clean import trusted_tables
from tables import camera_tables, usual_pattern

MAX_HOURS = 6                  # a side further than this from the bin is not used
FLOOR = 0.1                    # errors are counted relative to max(estimate, a tenth of the camera's median)
Q = (0.1, 0.9)
MIN_CASES = 200                # fewer made-up cases than this for a camera: all cameras' errors are used
NEAR = 2                       # a single missing bin is estimated from the readings within this many bins of it (10 minutes)


def level(S, a, b):
    """Level - 1 over rows a..b-1 (arrays of row numbers): readings / pattern, NaN with under 3 readings."""
    y, p, n = model.window(S, a, b)
    return np.where(n >= 3, y / np.where(p > 0, p, np.nan), np.nan).clip(*model.CLIP) - 1


def percentiles(u):
    """The 10th and 90th percentile of the relative errors u (cases, cameras), per camera: (cameras, 2).
    A camera with fewer than MIN_CASES cases takes all cameras' errors; -1 and +1 if those are too few."""
    cases = np.isfinite(u).sum(axis=0)
    everyone = np.nanquantile(u, Q) if cases.sum() >= MIN_CASES else np.array([-1.0, 1.0])
    return np.where((cases >= MIN_CASES)[:, None], np.nanquantile(u, Q, axis=0).T, everyone[None])


def fit(Y, P, med, noisy=None):
    """Weights and error percentiles from made-up gaps.

    Every hour of the table (rows s..s+11) is the target once for each pair (hb, ha): it is
    hidden inside a gap in which it is the hb-th hour from the gap's start and the ha-th from its
    end (the gap is rows s-12(hb-1) .. s+12ha-1). The hour of readings before the gap gives
    "level before", the hour after it "level after". hb or ha = 0: that side is not used. Returns
      weights  (7, 7, 2)            wb, wa per (hb, ha)
      ends     (7, 7, cameras, 2)   10th and 90th percentile of the relative error of a 5-minute bin
      single   (cameras, 2)         the same for a single missing bin estimated from the readings
                                    within 10 minutes (`nearby`): every reading with a reading on
                                    both sides is hidden in turn. `noisy` as in `nearby`; a noisy
                                    reading is not a case either
    """
    S = model.sums(Y, P)
    n, n_cams = Y.shape
    marks = np.arange(0, n - 12, 12)
    y, p, count = model.window(S, marks, marks + 12)
    good = count >= 6
    target = np.where(good, y / np.where(p > 0, p, np.nan), np.nan).clip(*model.CLIP) - 1      # (hours, cameras)
    size = np.where(good, p / np.maximum(count, 1), np.nan) / np.where(med > 0, med, np.nan)    # no positive median: the camera is left out of the fit
    rows = marks[:, None] + np.arange(12)                                                       # the target hour's bins
    weights = np.zeros((MAX_HOURS + 1, MAX_HOURS + 1, 2))
    ends = np.zeros((MAX_HOURS + 1, MAX_HOURS + 1, n_cams, 2))
    floor = FLOOR * med
    for hb in range(MAX_HOURS + 1):
        for ha in range(MAX_HOURS + 1):
            before = level(S, marks - 12 * hb, marks - 12 * (hb - 1)) if hb else np.zeros_like(target)
            after = level(S, marks + 12 * ha, marks + 12 * (ha + 1)) if ha else np.zeros_like(target)
            inside = ((marks - 12 * hb >= 0) | (hb == 0)) & ((marks + 12 * (ha + 1) <= n) | (ha == 0))
            ok = np.isfinite(target) & np.isfinite(before) & np.isfinite(after) & np.isfinite(size) & inside[:, None]
            used = [k for k, h in enumerate((hb, ha)) if h]
            if used and ok.sum() >= 100:
                A = np.stack([before, after], axis=2)[ok][:, used] * size[ok][:, None]
                weights[hb, ha, used] = HuberRegressor(fit_intercept=False, alpha=0.0, max_iter=1000).fit(A, target[ok] * size[ok]).coef_
            ratio = (1 + weights[hb, ha, 0] * before + weights[hb, ha, 1] * after).clip(*model.CLIP)
            estimate = P[rows] * np.where(ok, ratio, np.nan)[:, None, :]                        # (hours, 12, cameras)
            u = ((Y[rows] - estimate) / np.maximum(estimate, floor)).reshape(-1, n_cams)
            ends[hb, ha] = percentiles(u)
    both, near = nearby(Y, P, noisy)
    estimate = P * np.where(both, 1 + near, np.nan)
    truth = Y if noisy is None else np.where(noisy, np.nan, Y)
    return weights, ends, percentiles((truth - estimate) / np.maximum(estimate, floor))


def sides(Y, P):
    """For every bin and camera: hours to the nearest reading before and after (1..6, 0 = none
    within 6 hours) and the level - 1 of the hour of readings there (0 where not used)."""
    n, n_cams = Y.shape
    valid = np.isfinite(Y) & np.isfinite(P) & (P > 0)
    row = np.arange(n)[:, None]
    last = np.maximum.accumulate(np.where(valid, row, -1), axis=0)                       # last reading at or before
    nxt = np.minimum.accumulate(np.where(valid, row, n)[::-1], axis=0)[::-1]             # first reading at or after
    S = model.sums(Y, P)

    def span(a, b):                                                                      # per-camera windows
        a, b = np.clip(a, 0, n), np.clip(b, 0, n)
        y, p, c = (np.take_along_axis(x, b, axis=0) - np.take_along_axis(x, a, axis=0) for x in S)
        return np.where(c >= 3, y / np.where(p > 0, p, np.nan), np.nan).clip(*model.CLIP) - 1

    before, after = span(last - 11, last + 1), span(nxt, nxt + 12)
    hb = np.ceil((row - last) / 12).astype(int)
    ha = np.ceil((nxt - row) / 12).astype(int)
    hb = np.where((last >= 0) & (hb >= 1) & (hb <= MAX_HOURS) & np.isfinite(before), hb, 0)
    ha = np.where((nxt < n) & (ha >= 1) & (ha <= MAX_HOURS) & np.isfinite(after), ha, 0)
    return hb, ha, np.where(hb > 0, before, 0.0), np.where(ha > 0, after, 0.0)


def nearby(Y, P, noisy=None):
    """For every bin and camera: whether the bin before and the bin after both have a reading, and
    for those bins the level - 1 of the readings within 10 minutes (bins t-2, t-1, t+1, t+2 that
    have one; the bin's own reading is never used). `noisy` marks readings that do not count here
    (the dropout bins: their speed is about twice as noisy)."""
    n = len(Y)
    valid = np.isfinite(Y) & np.isfinite(P) & (P > 0)
    if noisy is not None:
        valid &= ~noisy
    S = model.sums(np.where(valid, Y, np.nan), P)
    t = np.arange(n)
    y, p, _ = (around - own for around, own in zip(model.window(S, t - NEAR, t + NEAR + 1), model.window(S, t, t + 1)))
    both = np.zeros(Y.shape, bool)
    both[1:-1] = valid[:-2] & valid[2:]
    return both, np.where(both, y / np.where(p > 0, p, np.nan), np.nan).clip(*model.CLIP) - 1


def estimate(Y, P, med, weights, ends, single, one_sided=False, noisy=None):
    """Estimates for every bin (used where there is no reading): (estimate, low, high, hb, ha).

    A bin with a reading on both sides is taken from the readings within 10 minutes (`nearby`),
    with the interval ends `single`, and counts as 1 hour from the readings on each side; every
    other bin from the hours of readings on each side of its gap. Not with one_sided=True (nothing
    after the bin is known) and not with single=None (the hours on each side everywhere, which is
    what step5_gaps.py compares with)."""
    hb, ha, before, after = sides(Y, P)
    if one_sided:
        ha, after = np.zeros_like(ha), np.zeros_like(after)
    cam = np.broadcast_to(np.arange(Y.shape[1])[None, :], Y.shape)
    ratio = (1 + weights[hb, ha, 0] * before + weights[hb, ha, 1] * after).clip(*model.CLIP)
    q = ends[hb, ha, cam]
    if single is not None and not one_sided:
        both, near = nearby(Y, P, noisy)
        ratio, q = np.where(both, 1 + near, ratio), np.where(both[..., None], single[cam], q)
        hb, ha = np.where(both, 1, hb), np.where(both, 1, ha)
    est = P * ratio
    width = np.maximum(est, FLOOR * med[None, :])
    return est, np.maximum(est + q[..., 0] * width, 0), est + q[..., 1] * width, hb, ha


def prepare(tables):
    """Cleaned tables (with hindsight), patterns and medians for volume and speed."""
    clean = trusted_tables(tables, usual_pattern, hindsight=True)
    cams = list(tables["vehicles"].columns)
    local = tables["local"]
    speed = clean["speed"].reindex(columns=cams)
    out = {"volume": (clean["volume"].to_numpy(float), clean["expected"].to_numpy(float), model.first_week_median(tables["vehicles"].to_numpy(float), local)),
           "speed": (speed.to_numpy(float), usual_pattern(speed.where(~clean["low"]), local).to_numpy(float),
                     model.first_week_median(tables["speed"].to_numpy(float), local))}
    return clean, out


def leg_baseline(track_b_dir, cams, series, banned):
    """The brief's baseline on the completed camera series: per leg, the average over its routes of
    the value interpolated between the route's end cameras at the leg's middle point (its middle
    vertex, not the point halfway along its length; straight-line distances, as the data has no
    drive times). Returns a table bins x legs."""
    from load import load_static
    from step3_legs import read_legs
    _, routes, shapes = read_legs(track_b_dir)
    index = {c: j for j, c in enumerate(cams)}
    static = load_static(track_b_dir, "cameras").set_index("camera_code")
    xy = {}
    for c in cams:
        parts = [x for x in c.split("+") if x in static.index]
        if parts:
            xy[c] = static.loc[parts, ["x_m", "y_m"]].to_numpy(float).mean(axis=0)
    out = {}
    for lid, pts in shapes.items():
        mid = pts[len(pts) // 2]
        total, count = np.zeros(len(series)), np.zeros(len(series))
        for a, b in routes.loc[routes.leg == lid, ["from", "to"]].itertuples(index=False):
            if a not in xy or b not in xy or a in banned or b in banned:
                continue
            da, db = np.hypot(*(mid - xy[a])), np.hypot(*(mid - xy[b]))
            va, vb = series[:, index[a]], series[:, index[b]]
            ok = np.isfinite(va) & np.isfinite(vb)
            total += np.where(ok, va + da / max(da + db, 1e-9) * (vb - va), 0.0)
            count += ok
        out[lid] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return pd.DataFrame(out)


def main(argv):
    from forecast import load_rows
    from load import LOCAL_TZ
    ap = argparse.ArgumentParser(description="Fill in the bins without a working reading.")
    ap.add_argument("data")
    ap.add_argument("--history")
    ap.add_argument("--until")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="stop")
    ap.add_argument("--out", default="out")
    ap.add_argument("--legs", action="store_true")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    tables = camera_tables(load_rows(args.data, args.history, args.until))
    local, cams = tables["local"], list(tables["vehicles"].columns)
    clean, prepared = prepare(tables)
    keep = np.ones(len(local), bool)
    if args.start:
        keep &= local >= pd.Timestamp(args.start, tz=LOCAL_TZ)
    if args.stop:
        keep &= local < pd.Timestamp(args.stop, tz=LOCAL_TZ)
    # Why a bin has no trusted reading; the first reason that holds is the one given. A bin without a
    # row is always "no row": the dropout and blind flags are also set inside an outage (the dropout
    # flag marks the position, row or no row). Speed is masked in blind spells only, so a row without
    # a speed outside them means that no vehicle moved, in a dropout or partial bin as in any other.
    reported, blind = tables["reported"].to_numpy(), clean["blind"].to_numpy()
    why = {"volume": np.select([~reported, clean["dropout"].to_numpy(), blind, clean["edge"].to_numpy()],
                               ["no row from the camera", "dropout bin", "blind spell", "partial bin next to a gap"], "no reading"),
           "speed": np.select([~reported, blind], ["no row from the camera", "blind spell"], "no vehicle moved")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"data: {local[0]:%d %b %Y %H:%M} to {local[-1]:%d %b %Y %H:%M} local, {len(cams)} cameras")
    noisy = clean["dropout"].to_numpy()        # volume has no reading in these bins anyway; speed has a noisy one
    complete = {}
    for v, (Y, P, med) in prepared.items():
        weights, ends, single = fit(Y, P, med, noisy)
        est, low, high, hb, ha = estimate(Y, P, med, weights, ends, single, noisy=noisy)
        fill_here = np.isnan(Y) & np.isfinite(est) & keep[:, None]
        from_nearby = int((fill_here & nearby(Y, P, noisy)[0]).sum())
        r, c = np.nonzero(fill_here)
        frame = pd.DataFrame({"camera": np.array(cams)[c], "bin_start_local": local[r], "bin_start_utc": local[r].tz_convert("UTC"),
                              v: est[r, c], f"{v}_low": low[r, c], f"{v}_high": high[r, c], "why": why[v][r, c],
                              "hours_since_last_reading": np.where(hb[r, c] > 0, hb[r, c], np.nan),
                              "hours_to_next_reading": np.where(ha[r, c] > 0, ha[r, c], np.nan)})
        frame.sort_values(["camera", "bin_start_local"]).to_csv(out / f"filled_{v}.csv", index=False, float_format="%.3f")
        no_estimate = int((np.isnan(Y) & ~np.isfinite(est) & keep[:, None]).sum())
        counts = frame["why"].value_counts()
        print(f"{v}: {len(frame)} bins filled ({', '.join(f'{k}: {n}' for k, n in counts.items())}); {no_estimate} bins without an estimate "
              f"({'the D11 cameras, or ' if v == 'speed' else ''}no pattern for the camera); wrote {out}/filled_{v}.csv")
        print(f"   {from_nearby} of them are single bins between two readings, taken from the readings within 10 minutes; the others from the hours on each side of the gap")
        print("   weight of the level before / after, by hours from the readings (rows: before 1, 3, 6; columns: after 1, 3, 6, none): "
              + "  |  ".join(" ".join(f"{weights[b, a, 0]:.2f}/{weights[b, a, 1]:.2f}" for a in (1, 3, 6, 0)) for b in (1, 3, 6)))
        complete[v] = np.where(np.isnan(Y), est, Y)
    if args.legs:
        banned = set(clean["unusable"])
        legs = leg_baseline(args.data, cams, complete["speed"][keep], banned)
        legs.insert(0, "bin_start_local", local[keep])
        long = legs.melt(id_vars="bin_start_local", var_name="leg", value_name="speed_baseline").dropna()
        long.to_csv(out / "filled_legs_baseline.csv", index=False, float_format="%.2f")
        print(f"legs: the brief's interpolation baseline for {long['leg'].nunique()} legs, {len(long)} rows; wrote {out}/filled_legs_baseline.csv (not validated)")


if __name__ == "__main__":
    main(sys.argv[1:])
