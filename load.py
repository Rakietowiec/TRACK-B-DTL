"""Load the Track B data with pandas (Parquet via pyarrow).

Every other script gets its data from here, so the reading rules live in one place.
"""
from pathlib import Path

import pandas as pd

# The data README: "local time is UTC+05:30, and daily patterns follow local time".
# Asia/Kolkata is UTC+05:30 all year (no daylight saving), so it gives the same clock.
LOCAL_TZ = "Asia/Kolkata"

# D17: the last week (17-23 Oct local) is our final test, kept out of everything until the final run (Step 7).
# Everything before it is training data.
TEST_START = pd.Timestamp("2026-10-17 00:00", tz=LOCAL_TZ)


def load_traffic(track_b_dir, include_test=False):
    """The 5-minute table: one row per camera, 5-minute bin and vehicle class.

    By default the test week is left out, so no analysis can look at it by accident.
    Pass include_test=True only for the first data scan, the reader check and Step 7.
    Also loading it: step6_intervals.py and step7_results.py with --final; and forecast.py and
    fill.py, which load every day in the folder they are given (they are the commands for new
    data) and are kept off the final week with --until.

    bin_start_utc comes back as a UTC timestamp. A missing row means the camera sent
    nothing for that bin, which the README says is not the same as zero traffic.
    """
    df = pd.read_parquet(Path(track_b_dir) / "camera_traffic_5m.parquet", engine="pyarrow")
    df = df.drop_duplicates(["camera_code", "bin_start_utc", "vehicle_class"], keep="last")   # a row sent twice must not be counted twice (as forecast.load_rows)
    if not include_test:
        df = df[df["bin_start_utc"] < TEST_START].reset_index(drop=True)
    return df


def load_static(track_b_dir, name):
    """One of the CSV files in static/, e.g. load_static(d, "cameras")."""
    return pd.read_csv(Path(track_b_dir) / "static" / f"{name}.csv")
