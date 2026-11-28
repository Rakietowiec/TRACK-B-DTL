"""Follow-up checks on three things the scan raised. Usage: python analysis/step0_scan/scan_checks.py <track_b dir>"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import numpy as np, pandas as pd

from load import LOCAL_TZ, load_traffic
pd.set_option("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.2f}".format)
df = load_traffic(sys.argv[1], include_test=True)  # the first scan covered every day
grid = pd.date_range(df.bin_start_utc.min(), df.bin_start_utc.max(), freq="5min")
L = grid.tz_convert(LOCAL_TZ)
veh = df[df.vehicle_class != "person"]
V = veh.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles", aggfunc="sum", observed=True).reindex(grid)
M = veh.pivot_table(index="bin_start_utc", columns="camera_code", values="moving_vehicles", aggfunc="sum", observed=True).reindex(grid)
sp = veh[veh.avg_speed_kmh.notna()].assign(w=lambda x: x.vehicles * x.avg_speed_kmh)
S = (sp.pivot_table(index="bin_start_utc", columns="camera_code", values="w", aggfunc="sum", observed=True) /
     sp.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles", aggfunc="sum", observed=True)).reindex(grid)
slot = L.minute % 15
late = L >= pd.Timestamp("2026-10-08", tz=LOCAL_TZ)
ratio = pd.Series({c: V.loc[late & (slot == 10), c].mean() / V.loc[late & (slot != 10), c].mean() for c in V.columns})
hit = ratio.index[ratio < 0.5]; clean = ratio.index[ratio >= 0.9]
print("A. affected cameras:", len(hit), " clean cameras:", len(clean), " neither:", sorted(set(V.columns) - set(hit) - set(clean)))

print("\nB. daily mean vehicles per camera per 5 min: clean cameras, affected cameras (all bins), affected cameras (only the two good bins per quarter hour)")
t = pd.DataFrame({"clean": V[clean].mean(axis=1).groupby(L.date).mean(), "affected_all": V[hit].mean(axis=1).groupby(L.date).mean(),
                  "affected_good_bins": V.loc[slot != 10, hit].mean(axis=1).groupby(L[slot != 10].date).mean()})
t["dow"] = pd.Series(L.day_name().str[:3], index=grid).groupby(L.date).first()
print(t.to_string())

print("\nC. when it starts: for affected cameras, volume in each ':10' bin divided by the mean of the two bins before it, 5 Oct local")
x = V[hit].sum(axis=1)
r = (x / ((x.shift(1) + x.shift(2)) / 2))[slot == 10]
r.index = r.index.tz_convert(LOCAL_TZ)
w = r[(r.index >= "2026-10-05 15:00") & (r.index <= "2026-10-05 21:00")]
print(w.round(2).to_string())
first = {}
for c in hit:
    rc = (V[c] / ((V[c].shift(1) + V[c].shift(2)) / 2))[slot == 10]
    low = (rc < 0.3).astype(int)
    run = low.rolling(4).sum() == 4
    first[c] = run.idxmax().tz_convert(LOCAL_TZ) - pd.Timedelta(minutes=45) if run.any() else None
print("first of four low ':10' bins in a row, per camera:")
print(pd.Series(first).astype(str).value_counts().to_string())
print("in the low bins, speed is still reported? share of low bins (affected cams, from 8 Oct) with a speed: %.1f%%; median speed there / median speed in good bins: %.2f" % (
    S.loc[late & (slot == 10), hit].notna().values.sum() / V.loc[late & (slot == 10), hit].notna().values.sum() * 100,
    np.nanmedian((S.loc[late & (slot == 10), hit] / S[hit].median()).values) / np.nanmedian((S.loc[late & (slot != 10), hit] / S[hit].median()).values)))
print("class mix in low bins vs good bins (affected cams, from 8 Oct), share of vehicles incl. person:")
a = df[df.camera_code.isin(hit) & (df.bin_start_utc >= pd.Timestamp("2026-10-08", tz=LOCAL_TZ))]
lowm = (a.bin_start_utc.dt.minute % 15 == 10)
mix = pd.DataFrame({"low": a[lowm].groupby("vehicle_class", observed=True).vehicles.sum(), "good": a[~lowm].groupby("vehicle_class", observed=True).vehicles.sum()})
print((mix / mix.sum() * 100).round(1).T.to_string())

print("\nD. Evening, Mon-Fri, by half hour (local): relative speed (each camera / its own median), moving share, vehicles per camera")
wk = L.dayofweek < 5
hh = L.hour + (L.minute // 30) * 0.5
rel = S / S.median()
tab = pd.DataFrame({"relspd": rel[wk].mean(axis=1).groupby(hh[wk]).mean(), "moving_share": (M[wk].sum(axis=1) / V[wk].sum(axis=1)).groupby(hh[wk]).mean(),
                    "veh": V[wk].mean(axis=1).groupby(hh[wk]).mean()})
print(tab.loc[4:9].T.to_string()); print(tab.loc[15.5:20].T.to_string())
h = L.hour
chg = (rel[wk & (h == 19)].mean() / rel[wk & (h == 17)].mean())
print("per camera, relative speed at 19h divided by 17h (Mon-Fri): min %.2f p25 %.2f median %.2f p75 %.2f max %.2f; cameras above 1.1: %d of %d" % (
    chg.min(), chg.quantile(.25), chg.median(), chg.quantile(.75), chg.max(), (chg > 1.1).sum(), chg.notna().sum()))
chg2 = (V[wk & (h == 19)].mean() / V[wk & (h == 17)].mean())
print("per camera, vehicles at 19h divided by 17h: min %.2f median %.2f max %.2f" % (chg2.min(), chg2.median(), chg2.max()))
print("\nE. speed values: exactly 80.0: %d rows; above 60: %d rows; below 1 km/h: %.1f%% of rows with a speed" % (
    (df.avg_speed_kmh == 80).sum(), (df.avg_speed_kmh > 60).sum(), (df.avg_speed_kmh < 1).sum() / df.avg_speed_kmh.notna().sum() * 100))
print("F. implied hourly rate at the busiest camera: median %.0f, p95 %.0f 'vehicles' per hour" % (V.median().max() * 12, V.quantile(.95).max() * 12))
print("   same using moving_vehicles: median %.0f per hour" % (M.median().max() * 12))
