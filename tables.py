"""Camera x 5-minute tables built from the raw rows.

Step 1 uses these as they are. Step 2 adds the cleaning rules (clean.py) on top.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from load import LOCAL_TZ


def read_holidays(path=Path(__file__).with_name("holidays.txt")):
    """The dates in holidays.txt (one YYYY-MM-DD per line; '#' starts a comment, on a line of its
    own or straight after a date; anything else after the date is ignored too)."""
    lines = [line.split("#")[0].split() for line in Path(path).read_text().splitlines()]
    return tuple(date.fromisoformat(words[0]) for words in lines if words)


# D9: public holidays follow a weekend pattern; they are left out when a pattern is built.
# The list is an input (holidays.txt), so that later days can be forecast without a code change.
HOLIDAYS = read_holidays()

# D6: volume counts vehicle classes only; pedestrians ("person") are left out.
PEDESTRIAN = "person"
BIN = pd.Timedelta(minutes=5)
BINS_PER_DAY = 288
BINS_PER_WEEK = 7 * BINS_PER_DAY


def camera_tables(df):
    """Wide tables with one row per 5-minute bin (a complete grid) and one column per camera.

    reported  True where the camera sent any row for the bin.
    vehicles  Sum of `vehicles` over vehicle classes. 0 if the camera reported only pedestrians,
              NaN if it sent nothing.
    speed     Raw camera speed (km/h, before calibration): the mean of the class speeds, weighted
              by each class's `vehicles`, over vehicle classes that have a speed. NaN if none.
    local     The bins' start times in local time.
    """
    grid = pd.date_range(df["bin_start_utc"].min(), df["bin_start_utc"].max(), freq=BIN)
    cams = sorted(df["camera_code"].unique())

    reported = (df.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles",
                               aggfunc="size", observed=True)
                .reindex(index=grid, columns=cams).notna())

    veh = df[df["vehicle_class"] != PEDESTRIAN]
    vehicles = (veh.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles",
                                aggfunc="sum", observed=True)
                .reindex(index=grid, columns=cams))
    vehicles = vehicles.where(reported)                      # nothing sent -> NaN
    vehicles = vehicles.mask(reported & vehicles.isna(), 0)  # only pedestrians -> 0

    sp = veh[veh["avg_speed_kmh"].notna()].assign(w=lambda x: x["vehicles"] * x["avg_speed_kmh"])
    num = sp.pivot_table(index="bin_start_utc", columns="camera_code", values="w", aggfunc="sum", observed=True)
    den = sp.pivot_table(index="bin_start_utc", columns="camera_code", values="vehicles", aggfunc="sum", observed=True)
    speed = (num / den).reindex(index=grid, columns=cams)

    return {"reported": reported, "vehicles": vehicles, "speed": speed, "local": grid.tz_convert(LOCAL_TZ)}


def day_type(local_index):
    """'weekday' (Mon-Fri), 'sat' or 'sun' for each local timestamp."""
    dow = np.asarray(local_index.dayofweek)
    return np.where(dow < 5, "weekday", np.where(dow == 5, "sat", "sun"))


def slot_of_day(local_index):
    """Position of the 5-minute bin in the local day, 0..287."""
    return np.asarray(local_index.hour * 12 + local_index.minute // 5)


def daily_profile(table, local_index, use_rows, smooth_bins=3, exclude_dates=()):
    """Average value per camera, day type and 5-minute slot, from the rows where use_rows is True.

    Returns a function that maps a local DatetimeIndex to the profile table for those times.
    smooth_bins: centred moving average across neighbouring slots (wrapping round midnight).
    exclude_dates: local dates (datetime.date) left out of the average, e.g. likely holidays.
    """
    keep = np.asarray(use_rows) & ~np.isin(local_index.date, list(exclude_dates))
    t = table[keep]
    prof = t.groupby([day_type(local_index[keep]), slot_of_day(local_index[keep])]).mean()

    types = ["weekday", "sat", "sun"]
    cube = np.full((len(types), BINS_PER_DAY, table.shape[1]), np.nan)   # day type x slot x camera
    for i, dt in enumerate(types):
        if dt not in prof.index.get_level_values(0):
            continue
        p = prof.loc[dt].reindex(range(BINS_PER_DAY))
        if smooth_bins > 1:
            pad = smooth_bins // 2
            wrapped = pd.concat([p.iloc[-pad:], p, p.iloc[:pad]])
            p = wrapped.rolling(smooth_bins, center=True, min_periods=1).mean().iloc[pad:-pad]
        cube[i] = p.to_numpy()

    def lookup(idx, as_type=None):
        """The profile at the times `idx`. as_type forces a day type: 'weekday', 'sat', 'sun',
        'weekend' (the average of Saturday and Sunday, D9) or 'any' (the average of all three)."""
        slot = slot_of_day(idx)
        if as_type == "weekend":
            values = (cube[1, slot] + cube[2, slot]) / 2
        elif as_type == "any":
            part = cube[:, slot]
            n = (~np.isnan(part)).sum(axis=0)
            values = np.where(n > 0, np.nansum(part, axis=0) / np.maximum(n, 1), np.nan)
        else:
            kinds = day_type(idx) if as_type is None else np.full(len(idx), as_type)
            values = cube[pd.Series(kinds).map({t: i for i, t in enumerate(types)}).to_numpy(), slot]
        return pd.DataFrame(values, index=idx, columns=table.columns)

    return lookup


def leave_one_day_out(table, local_index, exclude_dates=HOLIDAYS, fill=False):
    """The day-type profile at every bin, built for each day from all the other days.

    With only 2 or 3 days of each day type, a profile that includes the day itself would absorb a
    third to a half of that day's own departure (Step 1.5). For analysing past data only: it
    uses later days too.

    fill=False: the dates in `exclude_dates` (holidays) get no profile, and neither does a camera
    on a day whose type it reported on no other day. fill=True gives those a value too, as the
    cleaning rules need one everywhere: a holiday takes the weekend profile (the average of
    Saturday and Sunday, D9), and a gap is filled from the average of the three day types.
    """
    out = pd.DataFrame(np.nan, index=table.index, columns=table.columns)
    dates = np.asarray(local_index.date)
    everything = np.ones(len(local_index), bool)
    for d in sorted(set(dates)):
        holiday = d in set(exclude_dates)
        if holiday and not fill:
            continue
        prof = daily_profile(table, local_index, everything, smooth_bins=3, exclude_dates=[d, *exclude_dates])
        day = dates == d
        values = prof(local_index[day], as_type="weekend" if holiday else None).to_numpy()
        if fill:
            other = prof(local_index[day], as_type="any").to_numpy()
            values = np.where(np.isnan(values), other, values)
        out.loc[day] = values
    return out


def usual_pattern(table, local_index):
    """The pattern the cleaning rules judge past data against: leave_one_day_out with a value
    everywhere it can have one (holidays as weekend days, gaps from the other day types)."""
    return leave_one_day_out(table, local_index, fill=True)
