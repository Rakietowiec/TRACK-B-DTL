"""Step 1.2: is the evening speed jump traffic, or the cameras measuring differently after dark?

On every day, find the time and size of the sharpest rise in speed in the evening window and the
sharpest fall in the morning window, network-wide and per camera. Then check four things:

  1. Does the evening jump move earlier through October, the way sunset does? (Sunset in the
     tropics moves earlier through October by very roughly 0.5-1 minute a day; a light effect
     should follow it, a traffic effect needn't.)
  2. Does volume change across the jump? (Traffic easing would usually show in the counts.)
  3. Is it the same on weekdays and Sundays? (Traffic differs by day type; daylight doesn't.)
  4. Is there a mirror-image step down around sunrise?

Speeds are each camera's raw speed divided by its own median, so cameras can be averaged.
Training weeks only (D17).

Third version (HISTORY.md; the second, network-wide and per camera, is in commit cf2bd80):
  - The six cameras whose speed isn't traffic speed (D11, clean.unusable_speed) are left out. In
    the first version they were averaged in: read relative to their own median of about 1 km/h,
    their noise swamped the city average, inflated the rise and scattered its time.
  - Volume has the dropout bins masked (with hindsight, as this is past data). Also
    blind spells (D12) and edge bins (D13): clean.trusted_tables.
  - The network's rise is shown three ways (the first version's average, the average without the
    six, the median camera), and each camera's change is also measured at the city's common step
    time, so no noisy "largest rise" is picked per camera.

Usage:  python analysis/step1_data/step1_dusk.py data/DTL_phase2_data/track_b [out/step1_dusk.json]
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

from clean import trusted_tables
from load import load_traffic
from tables import camera_tables, day_type, usual_pattern

STEP_BINS = 3          # compare the 15 minutes after a boundary with the 15 minutes before it
EVENING = ("16:30", "20:30")
MORNING = ("04:30", "08:30")


def step_series(x, k=STEP_BINS):
    """For each boundary between bins: mean of the next k bins minus mean of the previous k bins."""
    after = x[::-1].rolling(k, min_periods=k).mean()[::-1]        # bins t..t+k-1
    before = x.shift(1).rolling(k, min_periods=k).mean()          # bins t-k..t-1
    return after - before


def find_step(series, local, window, sign):
    """Per local date: time of the largest step (sign=+1 rise, -1 fall) inside the window."""
    s = pd.Series(series.to_numpy(), index=local)
    out = {}
    for day, g in s.groupby(local.date):
        g = g.between_time(*window)
        st = step_series(g) * sign
        if st.notna().sum() < 10:
            continue
        t = st.idxmax()
        out[day] = (t, float(st.max()) * sign)
    return out


def minutes(t):
    return t.hour * 60 + t.minute


def hhmm(m):
    m = int(round(m))
    return f"{m // 60:02d}:{m % 60:02d}"


def change_over(series, i, k=STEP_BINS):
    """Relative change from the k bins before position i to the k bins from i on; NaN unless at
    least k-1 bins on each side have a value."""
    before, after = series.iloc[i - k:i], series.iloc[i:i + k]
    if before.notna().sum() < k - 1 or after.notna().sum() < k - 1:
        return np.nan
    return after.mean() / before.mean() - 1


def main(track_b_dir, out_path=None):
    df = load_traffic(track_b_dir)
    T = camera_tables(df)
    L, S, V = T["local"], T["speed"], T["vehicles"]
    C = trusted_tables(T, usual_pattern, hindsight=True)      # past data: hindsight masks
    bad, hit, Vm = C["unusable"], C["dropout"], C["volume"]
    rel_all = S / S.median()
    rel = C["speed"] / C["speed"].median()
    net_speed = rel.mean(axis=1)
    net_veh = (Vm / Vm.median()).mean(axis=1)
    print(f"speed: {len(bad)} cameras left out (D11): {', '.join(bad)}; {rel.shape[1]} used")
    print(f"volume: {int(hit.values.sum()):,} dropout bins masked ({int(C['family'].sum())} cameras show the dropout); "
          f"{int((C['blind'] & T['reported']).values.sum())} blind and {int(C['edge'].values.sum()):,} edge bins")

    # The first version averaged all cameras. The network's evening rise three ways:
    print("\n=== The network's evening rise, measured three ways (median over days)")
    three = {}
    for label, series in [("mean of all cameras (first version)", rel_all.mean(axis=1)),
                          (f"mean of the {rel.shape[1]} usable cameras (used below)", net_speed),
                          (f"median of the {rel.shape[1]} usable cameras", rel.median(axis=1))]:
        st = find_step(series, L, EVENING, +1)
        tm = np.array([minutes(t) for t, _ in st.values()])
        ch = np.array([change_over(series, L.get_loc(t)) for t, _ in st.values()])
        three[label] = {"median_change": float(np.median(ch)), "median_time": hhmm(np.median(tm)),
                        "iqr_min": float(np.subtract(*np.percentile(tm, [75, 25])))}
        print(f"  {label:42s} rise {np.median(ch):+.1%}  at {hhmm(np.median(tm))}  "
              f"day-to-day spread (IQR) {three[label]['iqr_min']:.0f} min")

    res = {"left_out_speed": bad, "three_ways": three}
    for name, window, sign in [("evening rise", EVENING, +1), ("morning fall", MORNING, -1)]:
        steps = find_step(net_speed, L, window, sign)
        days = sorted(steps)
        tmin = np.array([minutes(steps[d][0]) for d in days])
        size = np.array([steps[d][1] for d in days])
        dnum = np.array([(pd.Timestamp(d) - pd.Timestamp(days[0])).days for d in days])
        slope = np.polyfit(dnum, tmin, 1)[0]
        types = day_type(pd.DatetimeIndex([steps[d][0] for d in days]))

        # Volume and speed in the 15 minutes either side of each day's step.
        vchg = np.array([change_over(net_veh, L.get_loc(steps[d][0])) for d in days])
        schg = np.array([change_over(net_speed, L.get_loc(steps[d][0])) for d in days])

        print(f"\n=== Network-wide {name} ({window[0]}-{window[1]} local), {len(days)} days")
        print("date        day  time   speed change over the step   volume change")
        for d, t, s_, v_ in zip(days, tmin, schg, vchg):
            print(f"{d}  {pd.Timestamp(d).day_name()[:3]}  {t // 60:02d}:{t % 60:02d}   {s_:+7.1%}                    {v_:+7.1%}")
        print(f"time of the step: median {int(np.median(tmin)) // 60:02d}:{int(np.median(tmin)) % 60:02d}, "
              f"spread (IQR) {np.subtract(*np.percentile(tmin, [75, 25])):.0f} min, trend {slope:+.2f} min/day over the period")
        for dt in ("weekday", "sat", "sun"):
            m = types == dt
            if m.any():
                print(f"  {dt:8s} n={m.sum():2d}  median time {int(np.median(tmin[m])) // 60:02d}:{int(np.median(tmin[m])) % 60:02d}  "
                      f"median speed change {np.median(schg[m]):+.1%}  median volume change {np.median(vchg[m]):+.1%}")
        # Control: the same 15-minute changes 30 minutes before and after the step. If volume changes
        # as much there, the change at the step is just the time of day, not something at the step.
        ctrl = {}
        for off, label in [(-6, "30 min before"), (+6, "30 min after")]:
            ctrl[label] = {k: float(np.nanmedian([change_over(series, L.get_loc(steps[d][0]) + off) for d in days]))
                           for k, series in [("speed", net_speed), ("volume", net_veh)]}
        print("  for comparison, the same 15-minute change, median over days: at the step speed "
              f"{np.median(schg):+.1%}, volume {np.median(vchg):+.1%}; "
              + "; ".join(f"{k} speed {v['speed']:+.1%}, volume {v['volume']:+.1%}" for k, v in ctrl.items()))
        res[name] = {"dates": [str(d) for d in days], "minutes": tmin.tolist(), "speed_change": schg.round(4).tolist(),
                     "volume_change": vchg.round(4).tolist(), "trend_min_per_day": round(float(slope), 3),
                     "control": ctrl}

    # Per camera: the evening step time on each day, then the camera's median time and how much it
    # varies. The size here is each day's largest rise, so noise inflates it (see 5b for a fair size).
    print("\n=== Per camera (usable speed), evening rise: median time, day-to-day spread and median size")
    rows = []
    for c in rel.columns:
        st = find_step(rel[c], L, EVENING, +1)
        if len(st) < 8:
            continue
        tm = np.array([minutes(v[0]) for v in st.values()])
        sz = np.array([v[1] for v in st.values()])
        rows.append({"camera": c, "days": len(st), "median_time": int(np.median(tm)),
                     "iqr_min": float(np.subtract(*np.percentile(tm, [75, 25]))), "median_size": float(np.median(sz))})
    pc = pd.DataFrame(rows).set_index("camera").sort_values("median_time")
    pc["time"] = pc.median_time.map(lambda m: f"{m // 60:02d}:{m % 60:02d}")
    print(pc[["days", "time", "iqr_min", "median_size"]].round(3).to_string())
    big = pc[pc.median_size > 0.15]
    print(f"\ncameras with a median evening rise above 15% of their median speed: {len(big)} of {len(pc)}; "
          f"their median step times span {hhmm(big.median_time.min())}-{hhmm(big.median_time.max())}; "
          f"median day-to-day spread {big.iqr_min.median():.0f} min")
    res["per_camera"] = pc.drop(columns="time").round(4).to_dict(orient="index")

    # 5. Same moment across the city? Cameras whose step is sharp and regular (day-to-day spread up
    #    to 30 min): on each day, do they all step at the same time, and does that time move together?
    regular = pc.index[(pc.iqr_min <= 30) & (pc.median_size > 0.1)].tolist()
    per_day = pd.DataFrame({c: {d: minutes(t) for d, (t, _) in find_step(rel[c], L, ("17:00", "19:30"), +1).items()}
                            for c in regular})
    day_median = per_day.median(axis=1)
    within = (per_day.sub(day_median, axis=0)).abs().median(axis=1)
    dn = np.array([(pd.Timestamp(d) - pd.Timestamp(per_day.index[0])).days for d in per_day.index])
    print(f"\n=== The {len(regular)} cameras with a sharp, regular evening step: {', '.join(regular)}")
    print("date        cameras' median step time   typical distance of a camera from it (min)")
    for d in per_day.index:
        print(f"{d}  {int(day_median[d]) // 60:02d}:{int(day_median[d]) % 60:02d}                       {within[d]:.0f}")
    print(f"day-to-day spread of the cameras' common time: {day_median.std():.0f} min; "
          f"typical spread between cameras on one day: {within.median():.0f} min; "
          f"trend of the common time {np.polyfit(dn, day_median.to_numpy(), 1)[0]:+.2f} min/day")
    res["regular_cameras"] = {"cameras": regular,
                              "day_median_min": {str(k): v for k, v in day_median.round(1).items()},
                              "within_day_spread_min": {str(k): v for k, v in within.round(1).items()}}

    # 5b. A fair size per camera: each usable camera's speed change over the city's common step time
    #     of each day (the regular cameras' median, rounded to the bin), median over days. Nothing is
    #     picked per camera, so noise doesn't inflate it. For the regular cameras themselves the time
    #     comes partly from their own steps, so their sizes are a little favoured.
    family = C["family"]                                 # cameras that show the dropout (D10)
    at_common = {}
    for d, m in day_median.items():
        t = pd.Timestamp(d).tz_localize(L.tz) + pd.Timedelta(minutes=5 * round(m / 5))
        i = L.get_loc(t)
        at_common[d] = {c: change_over(rel[c], i) for c in rel.columns}
    at_common = pd.DataFrame(at_common).T                # days x cameras
    size = at_common.median()
    print("\n=== 5b. Each usable camera's speed change over the city's common step time (median over days)")
    q = size.quantile([0.25, 0.5, 0.75])
    print(f"  all {size.notna().sum()} cameras: median {q[0.5]:+.1%} (quartiles {q[0.25]:+.1%} to {q[0.75]:+.1%}); "
          f"above +5%: {(size > 0.05).sum()}, between -5% and +5%: {size.between(-0.05, 0.05).sum()}, "
          f"below -5%: {(size < -0.05).sum()}")
    for label, sel in [("cameras that show the dropout", family), ("the other cameras", ~family)]:
        s = size[sel.reindex(size.index)]
        print(f"  {label:30s} n={s.notna().sum():2d}  median {s.median():+.1%}  "
              f"(quartiles {s.quantile(0.25):+.1%} to {s.quantile(0.75):+.1%})")
    print("  per camera:", {c: f"{v:+.0%}" for c, v in size.sort_values().items()})
    res["size_at_common_time"] = size.round(4).to_dict()

    # 6. Class mix across the step: share of each vehicle class in the 25 minutes before and after
    #    each camera's own step time, pooled over the regular cameras and days. Dropout bins are left
    #    out (they lower every class alike, so they only move the total count).
    flagged = hit.stack()
    flagged = flagged[flagged].index                     # (bin, camera) pairs
    df = df[~pd.MultiIndex.from_arrays([df.bin_start_utc, df.camera_code]).isin(flagged)]
    df = df[df.vehicle_class != "person"].assign(local=lambda x: x.bin_start_utc.dt.tz_convert(L.tz))
    df["date"] = df.local.dt.date
    df["tod"] = df.local.dt.hour * 60 + df.local.dt.minute
    before, after = {}, {}
    for c in regular:
        g = df[df.camera_code == c]
        for d, t in per_day[c].dropna().items():
            gd = g[g.date == d]
            b = gd[(gd.tod >= t - 25) & (gd.tod < t)].groupby("vehicle_class", observed=True).vehicles.sum()
            a = gd[(gd.tod >= t + 5) & (gd.tod < t + 30)].groupby("vehicle_class", observed=True).vehicles.sum()
            for k, v in b.items():
                before[k] = before.get(k, 0) + v
            for k, v in a.items():
                after[k] = after.get(k, 0) + v
    mix = pd.DataFrame({"before": pd.Series(before), "after": pd.Series(after)})
    mix_share = mix / mix.sum()
    mix_share["after/before"] = mix_share["after"] / mix_share["before"]
    print("\n=== Class mix 25 min before vs 25 min after each camera's step (regular cameras, all days)")
    print(mix_share.sort_values("before", ascending=False).round(3).to_string())
    print(f"total count after/before: {mix['after'].sum() / mix['before'].sum():.3f}")
    res["class_mix"] = mix_share.round(4).to_dict(orient="index")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
