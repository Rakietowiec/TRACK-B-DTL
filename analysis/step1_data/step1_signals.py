"""Step 1.7: signals beyond speed and volume, and unusual days.

  1. The share of vehicles moving (moving_vehicles / vehicles). Step 1.1 found that the speed is
     an average over moving vehicles only, so a queue may show more in this share than in the
     speed. Its daily shape; whether it moves with speed; whether it jumps at dusk like speed does
     (which would make it a measurement effect too); and how it differs between the two camera
     families.
  2. Unusual days (the brief: "events and roadworks break the pattern"): camera-days whose
     departures from the pattern are far larger than usual, what the camera did on them, and the
     city's mean departure by day.
  3. Blind spells: a camera keeps reporting but sees almost nothing. Found here while checking
     the unusual days. The first version had its own rough scan (under 10% of expected for 45
     minutes); the rule that came out of it is clean.detect_blind (D12, threshold set in
     step2_blind.py), and this section now lists what that rule finds.

Second version: unusual days are judged with the blind spells and edge bins masked, so what is
left is not those faults again.

Departures are from the leave-one-day-out pattern of Step 1.5. Speed on the 44 cameras D11 keeps;
volume on all 50, with dropout bins, blind spells and edge bins masked (clean.trusted_tables). The moving share comes from the same
motion detection as speed, so it uses the 44 cameras too, and only bins with at least 20 vehicles.
Training weeks only (D17).

Usage:  python analysis/step1_data/step1_signals.py data/DTL_phase2_data/track_b [out/step1_signals.json]
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from clean import trusted_tables
from load import load_traffic
from step1_remainder import HOLIDAY
from step1_space import block_mean
from tables import PEDESTRIAN, camera_tables, leave_one_day_out, usual_pattern

MIN_VEHICLES = 20



def main(track_b_dir, out_path=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    df = load_traffic(track_b_dir)
    T = camera_tables(df)
    L = T["local"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    bad, hit, V, S = C["unusable"], C["dropout"], C["volume"], C["speed"]
    family = C["family"]
    veh = df[df.vehicle_class != PEDESTRIAN]
    moving = (veh.pivot_table(index="bin_start_utc", columns="camera_code", values="moving_vehicles",
                              aggfunc="sum", observed=True).reindex(index=V.index, columns=V.columns))
    share = (moving / V).where(V >= MIN_VEHICLES)[S.columns]
    family = family[S.columns]
    res = {}

    # 1a. Daily shape.
    hour = np.asarray(L.hour)
    print(f"=== 1. Share of vehicles moving (bins with at least {MIN_VEHICLES} vehicles)")
    shape = pd.DataFrame({
        "cameras without the dropout": share.loc[:, ~family].groupby(hour).median().median(axis=1),
        "cameras with the dropout": share.loc[:, family].groupby(hour).median().median(axis=1)}).T
    print("  median share by local hour (median camera):")
    print(shape.round(2).to_string())
    six = (moving / V).where(V >= MIN_VEHICLES)[bad]
    print("  the six cameras D11 leaves out (median share over all bins):",
          {c: round(float(six[c].median()), 2) for c in bad})

    # 1b. Does it move with speed? Departures from each camera's own pattern, 15-minute averages.
    dep_share = block_mean(np.log(share) - np.log(leave_one_day_out(share, L)), 3)
    dep_speed = block_mean(np.log(S) - np.log(leave_one_day_out(S, L)), 3)
    dep_vol = block_mean(np.log(V + 1) - np.log(leave_one_day_out(V, L) + 1), 3)
    rows = {}
    for label, cams in [("cameras without the dropout", [c for c in S.columns if not family[c]]),
                        ("cameras with the dropout", [c for c in S.columns if family[c]])]:
        rows[label] = {
            "corr(share, speed)": float(np.nanmedian([dep_share[c].corr(dep_speed[c]) for c in cams])),
            "corr(share, volume)": float(np.nanmedian([dep_share[c].corr(dep_vol[c]) for c in cams])),
            "corr(speed, volume)": float(np.nanmedian([dep_speed[c].corr(dep_vol[c]) for c in cams])),
            "cameras": len(cams)}
    t = pd.DataFrame(rows).T
    print("\n  correlation of 15-minute departures, same camera (median camera):")
    print(t.round(2).to_string())
    res["moves_with"] = t.round(4).to_dict(orient="index")

    # 1c. Dusk: weekday 18:20-18:50 against 17:30-18:00, as for speed in Step 2.2.
    weekday = np.asarray(L.dayofweek < 5)
    tod = np.asarray(L.hour * 60 + L.minute)
    after = weekday & (tod >= 18 * 60 + 20) & (tod < 18 * 60 + 50)
    before = weekday & (tod >= 17 * 60 + 30) & (tod < 18 * 60)
    dusk = {}
    for label, sel in [("cameras without the dropout", ~family), ("cameras with the dropout", family)]:
        sh = share.loc[:, sel]
        sp = S.loc[:, [c for c in S.columns if sel[c]]]
        r_sh = sh[after].mean() / sh[before].mean()
        dusk[label] = {"share after / before": float(r_sh.median()),
                       "share: quartiles over cameras": f"{r_sh.quantile(0.25):.2f}-{r_sh.quantile(0.75):.2f}",
                       "share: cameras up > 10%": int((r_sh > 1.1).sum()), "share: cameras down > 5%": int((r_sh < 0.95).sum()),
                       "speed after / before": float((sp[after].mean() / sp[before].mean()).median())}
    print("\n  across dusk (weekdays, 18:20-18:50 against 17:30-18:00, median camera):")
    print(pd.DataFrame(dusk).T.to_string(float_format=lambda x: f"{x:.3f}"))
    res["dusk"] = dusk

    # 2. Unusual days.
    print("\n=== 2. Unusual days")
    dates = np.asarray(L.date)
    unusual = {}
    typical_v = V.groupby(dates).mean().median()
    typical_s = S.groupby(dates).mean().median()
    for k, t, off in [("speed", S, 0.0), ("volume", V, 1.0)]:
        d = np.log(t + off) - np.log(leave_one_day_out(t, L) + off)
        day_size = d.abs().groupby(dates).mean()                 # camera-day: mean |departure|
        day_size = day_size.where(d.notna().groupby(dates).sum() >= 36)      # days with 3 hours of bins or more
        ratio = day_size / day_size.median()
        big = ratio.stack()
        big = big[big > 3]
        city = d.mean(axis=1).groupby(dates).mean()
        unusual[k] = {"camera-days over 3x the camera's median day": {f"{a} {c}": round(float(v), 1) for (a, c), v in big.items()},
                      "camera-days": int(day_size.notna().values.sum())}
        print(f"  {k}: {len(big)} of {int(day_size.notna().values.sum())} camera-days have a mean |departure| over 3 times "
              f"the camera's median day:")
        for (a, c), v in big.sort_index().items():
            day = dates == a
            sp = f"{S[c][day].mean() / typical_s[c]:.2f}" if c in S.columns else "-"
            print(f"      {a} ({pd.Timestamp(a).day_name()[:3]})  {c}  {v:.1f}x;  that day: reported {T['reported'][c][day].mean():.0%} "
                  f"of bins, volume {V[c][day].mean() / typical_v[c]:.2f} and speed {sp} times its typical day")
        print(f"  {k}: city's mean departure by day, % (2 Oct left out): "
              + " ".join(f"{str(x)[5:]} {(np.exp(v) - 1) * 100:+.0f}" for x, v in city.items() if x != HOLIDAY))
    res["unusual"] = unusual

    # 3. Blind spells, as the rule finds them (clean.detect_blind with hindsight).
    blind, R = C["blind"], T["reported"]
    rows = []
    for c in blind.columns[blind.any()]:
        x = np.r_[False, blind[c].to_numpy(), False].astype(int)
        for a, b in zip(np.where(np.diff(x) == 1)[0], np.where(np.diff(x) == -1)[0] - 1):
            sent = R[c].iloc[a:b + 1]
            if sent.any():
                last = a + np.where(sent.to_numpy())[0][-1]
                rows.append({"camera": c, "from": f"{L[a]:%d %b %H:%M}", "to": f"{L[last]:%d %b %H:%M}",
                             "hours": (last - a + 1) * 5 / 60, "bins sent": int(sent.sum()),
                             "vehicles seen": float(T["vehicles"][c].iloc[a:b + 1].sum())})
    sp = pd.DataFrame(rows)
    print("\n=== 3. Blind spells: the camera reports but sees under 5% of the volume its pattern expects (D12)")
    print(sp.round(1).to_string(index=False) if len(sp) else "  none")
    res["blind_spells"] = sp.to_dict(orient="records")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
