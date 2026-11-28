"""First-pass scan of camera_traffic_5m. Usage: python analysis/step0_scan/scan_traffic.py <track_b dir> <out.json>"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys, os, json
import numpy as np
import pandas as pd

from load import LOCAL_TZ, load_traffic

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 120, "display.float_format", "{:.2f}".format)
root = sys.argv[1]
df = load_traffic(root, include_test=True)  # the first scan covered every day
cams = pd.read_csv(os.path.join(root, "static", "cameras.csv")).set_index("camera_code")
cj = pd.read_csv(os.path.join(root, "static", "camera_junctions.csv")).set_index("camera_code")
legcams = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "leg_cameras.txt")).read().split("\n"))
out = {}


def head(t):
    print("\n" + "=" * 110 + "\n" + t + "\n" + "=" * 110)


df["local"] = df["bin_start_utc"].dt.tz_convert(LOCAL_TZ)
num = ["vehicles", "moving_vehicles", "stopped_vehicles", "avg_speed_kmh", "wrong_way", "parking_violations",
       "speed_violations", "pedestrian_zone_violations"]

# ------------------------------------------------------------------ 1. shape
head("1. Shape")
grid = pd.date_range(df["bin_start_utc"].min(), df["bin_start_utc"].max(), freq="5min")
print(f"rows {len(df):,}; cameras {df.camera_code.nunique()}; locations {df.location_name.nunique()}; classes {df.vehicle_class.nunique()}")
print(f"first bin {df.local.min()}  last bin {df.local.max()}  -> {len(grid):,} five-minute bins = {len(grid)/288:.2f} days")
print("bins off the 5-minute grid:", int((df.bin_start_utc.dt.minute % 5 != 0).sum() + (df.bin_start_utc.dt.second != 0).sum()))
print("duplicate (camera, bin, class) rows:", int(df.duplicated(["camera_code", "bin_start_utc", "vehicle_class"]).sum()))
pairs = df[["camera_code", "location_name"]].drop_duplicates()
print("camera codes with more than one location name:", int((pairs.groupby("camera_code").size() > 1).sum()),
      "; location names with more than one code:", int((pairs.groupby("location_name").size() > 1).sum()))
print("camera codes not in cameras.csv:", sorted(set(df.camera_code.unique()) - set(cams.index)))

# ------------------------------------------------------------------ 2. columns
head("2. Numeric columns (all rows)")
d = df[num].describe(percentiles=[.01, .25, .5, .75, .99]).T
d["zeros_%"] = [(df[c] == 0).mean() * 100 for c in num]
d["null_%"] = [df[c].isna().mean() * 100 for c in num]
d["non_integer_%"] = [((df[c].dropna() % 1) != 0).mean() * 100 for c in num]
print(d.to_string())

# ------------------------------------------------------------------ 3. classes
head("3. Vehicle classes")
g = df.groupby("vehicle_class", observed=True)
cl = pd.DataFrame({"rows": g.size(), "vehicles_sum": g.vehicles.sum(), "moving_sum": g.moving_vehicles.sum(),
                   "stopped_sum": g.stopped_vehicles.sum(), "speed_null_%": g.avg_speed_kmh.apply(lambda s: s.isna().mean() * 100),
                   "speed_median": g.avg_speed_kmh.median()})
cl["share_of_vehicles_%"] = cl.vehicles_sum / cl.vehicles_sum.sum() * 100
cl["moving/vehicles"] = cl.moving_sum / cl.vehicles_sum
print(cl.sort_values("vehicles_sum", ascending=False).to_string())
out["class_share"] = cl["share_of_vehicles_%"].round(2).to_dict()

head("3b. moving + stopped against vehicles (row level)")
ms = df.moving_vehicles + df.stopped_vehicles
print(f"rows where moving+stopped == vehicles: {(ms == df.vehicles).mean()*100:.1f}%;  < vehicles: {(ms < df.vehicles).mean()*100:.1f}%;  > vehicles: {(ms > df.vehicles).mean()*100:.1f}%")
print(f"sum(moving+stopped)/sum(vehicles) overall: {ms.sum()/df.vehicles.sum():.3f}")
print("speed present but moving == 0 (rows):", int((df.avg_speed_kmh.notna() & (df.moving_vehicles == 0)).sum()),
      "; speed missing but moving > 0:", int((df.avg_speed_kmh.isna() & (df.moving_vehicles > 0)).sum()))

# ------------------------------------------------------------------ 4. camera x bin tables
veh = df[df.vehicle_class != "person"]
V = veh.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles", aggfunc="sum", observed=True).reindex(grid)
anyrow = df.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles", aggfunc="size", observed=True).reindex(grid)
sp = veh[veh.avg_speed_kmh.notna()].assign(w=lambda x: x.vehicles * x.avg_speed_kmh)
S = (sp.pivot_table(index="bin_start_utc", columns="camera_code", values="w", aggfunc="sum", observed=True) /
     sp.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles", aggfunc="sum", observed=True)).reindex(grid)
L = grid.tz_convert(LOCAL_TZ)
rep = anyrow.notna()

head("4. Coverage")
print(f"camera-bins possible {rep.size:,}; reported {int(rep.values.sum()):,} = {rep.values.mean()*100:.1f}%")
cov = rep.mean() * 100
print("share of bins reported, per camera: min %.1f  p10 %.1f  median %.1f  p90 %.1f  max %.1f" %
      (cov.min(), cov.quantile(.1), cov.median(), cov.quantile(.9), cov.max()))
print("cameras reporting <50% of bins:", {k: round(v, 1) for k, v in cov[cov < 50].items()})
ncam = rep.sum(axis=1)
print("cameras reporting per bin: min %d  p5 %d  median %d  max %d" % (ncam.min(), ncam.quantile(.05), ncam.median(), ncam.max()))
daily_n = ncam.groupby(L.date).mean().round(1)
print("mean cameras reporting, by local date:\n", daily_n.to_string())


def gaps(col):
    m = (~col.values).astype(int)
    d = np.diff(np.r_[0, m, 0])
    return (np.where(d == -1)[0] - np.where(d == 1)[0])


allg = np.concatenate([gaps(rep[c]) for c in rep.columns])
print(f"\ngaps (runs of missing bins): {len(allg):,} in total; length 1 bin: {(allg==1).mean()*100:.0f}%; 2-6 bins: {((allg>=2)&(allg<=6)).mean()*100:.0f}%; "
      f"7-72 bins (35 min-6 h): {((allg>=7)&(allg<=72)).mean()*100:.0f}%; >72 bins: {(allg>72).mean()*100:.1f}% (n={int((allg>72).sum())}); longest {allg.max()/288:.1f} days")
print(f"missing camera-bins by gap length: 1 bin {allg[allg==1].sum()/allg.sum()*100:.0f}%, 2-6 {allg[(allg>=2)&(allg<=6)].sum()/allg.sum()*100:.0f}%, "
      f"7-72 {allg[(allg>=7)&(allg<=72)].sum()/allg.sum()*100:.0f}%, >72 {allg[allg>72].sum()/allg.sum()*100:.0f}%")
print(f"speed missing in reported camera-bins (no class had a speed): {(rep & S.isna()).values.sum()/rep.values.sum()*100:.2f}%")

# ------------------------------------------------------------------ 5. per camera
head("5. Per camera (vehicles exclude 'person'; speed = vehicle-weighted mean of class speeds, raw as measured)")
pc = pd.DataFrame({"site": cams.loc[V.columns, "site"], "area": cams.loc[V.columns, "area"], "mount": cams.loc[V.columns, "mount"],
                   "junction": cj.reindex(V.columns)["junction_id"], "calib": cams.loc[V.columns, "speed_calibration_factor"],
                   "faulted": cams.loc[V.columns, "speed_faulted"], "in_legs": [c in legcams for c in V.columns],
                   "bins_%": cov, "veh_med": V.median(), "veh_p95": V.quantile(.95), "spd_med": S.median(),
                   "spd_p05": S.quantile(.05), "spd_p95": S.quantile(.95)})
pc["spd_med_x_calib"] = pc.spd_med * pc.calib
print(pc.sort_values(["site", "junction"]).to_string())
print(f"\nactive cameras: {len(pc)}; sites {pc.site.nunique()}; areas {pc.area.value_counts().to_dict()}; mounts {pc.mount.value_counts().to_dict()}")
print(f"with a junction link: {pc.junction.notna().sum()} at {pc.junction.nunique()} junctions; with calibration factor: {pc.calib.notna().sum()}; "
      f"faulted: {int(pc.faulted.sum())}; referenced in routing legs: {int(pc.in_legs.sum())}")
print("cameras per site:", pc.site.value_counts().value_counts().sort_index().to_dict(), "(key = cameras at the site, value = number of sites)")
print("raw median speed across cameras: min %.1f  p25 %.1f  median %.1f  p75 %.1f  max %.1f km/h" %
      (pc.spd_med.min(), pc.spd_med.quantile(.25), pc.spd_med.median(), pc.spd_med.quantile(.75), pc.spd_med.max()))
print("median vehicles per 5 min across cameras: min %.0f  p25 %.0f  median %.0f  p75 %.0f  max %.0f" %
      (pc.veh_med.min(), pc.veh_med.quantile(.25), pc.veh_med.median(), pc.veh_med.quantile(.75), pc.veh_med.max()))
xy = cams.loc[V.columns, ["x_m", "y_m"]]
print(f"active-camera extent: {xy.x_m.max()-xy.x_m.min():.0f} m east-west by {xy.y_m.max()-xy.y_m.min():.0f} m north-south")

# ------------------------------------------------------------------ 6. time-of-day and day-of-week
head("6. Time of day (local), mean over cameras then over days")
hr = L.hour
dow = L.dayofweek
vm, sm = V.mean(axis=1), (S / S.median()).mean(axis=1)          # speed relative to each camera's own median
prof = pd.DataFrame({"veh_Mon-Fri": vm[dow < 5].groupby(hr[dow < 5]).mean(), "veh_Sat": vm[dow == 5].groupby(hr[dow == 5]).mean(),
                     "veh_Sun": vm[dow == 6].groupby(hr[dow == 6]).mean(),
                     "relspd_Mon-Fri": sm[dow < 5].groupby(hr[dow < 5]).mean(), "relspd_Sat": sm[dow == 5].groupby(hr[dow == 5]).mean(),
                     "relspd_Sun": sm[dow == 6].groupby(hr[dow == 6]).mean()})
print(prof.round(2).to_string())
out["hourly"] = prof.round(3).to_dict(orient="list")

head("7. By local date: mean vehicles per camera per 5 min, mean relative speed, cameras reporting")
day = pd.DataFrame({"dow": pd.Series(L.day_name().str[:3], index=grid).groupby(L.date).first(), "veh": vm.groupby(L.date).mean(),
                    "relspd": sm.groupby(L.date).mean(), "cams": ncam.groupby(L.date).mean(), "bins": vm.groupby(L.date).size()})
print(day.round(2).to_string())
out["daily"] = {"date": [str(d) for d in day.index], "dow": day.dow.tolist(), "veh": day.veh.round(2).tolist(),
                "relspd": day.relspd.round(3).tolist()}

# ------------------------------------------------------------------ 8. position within the quarter hour
head("8. Volume by position in the quarter hour (minute mod 15), by local date: ratio to that day's mean")
slot = pd.Series(L.minute % 15, index=grid)
tab = (V.sum(axis=1) / rep.sum(axis=1)).groupby([L.date, slot.values]).mean().unstack()
tab = tab.div(tab.mean(axis=1), axis=0)
print(tab.round(2).to_string())
percam_ratio = {}
late = L >= pd.Timestamp("2026-10-08", tz=LOCAL_TZ)
for c in V.columns:
    a = V.loc[late, c]
    s = slot[late]
    if a.notna().sum() > 500:
        percam_ratio[c] = a[s.values == 10].mean() / a[s.values != 10].mean()
r = pd.Series(percam_ratio)
print(f"\nfrom 8 Oct on, per camera: mean volume in the ':10/:25/:40/:55' bins divided by the other bins")
print("cameras below 0.5:", len(r[r < .5]), sorted(r[r < .5].round(2).items(), key=lambda kv: kv[1]))
print("other cameras: min %.2f median %.2f max %.2f (n=%d)" % (r[r >= .5].min(), r[r >= .5].median(), r[r >= .5].max(), (r >= .5).sum()))

# ------------------------------------------------------------------ 9. events
head("9. Event counts")
ev = df[["wrong_way", "parking_violations", "speed_violations", "pedestrian_zone_violations"]]
print(pd.DataFrame({"total": ev.sum(), "rows_nonzero_%": (ev > 0).mean() * 100,
                    "cameras_with_any": [(df[df[c] > 0].camera_code.nunique()) for c in ev.columns]}).to_string())

json.dump(out, open(sys.argv[2], "w"))
