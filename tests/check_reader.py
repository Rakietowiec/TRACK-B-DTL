"""One-off check: does pyarrow read exactly the values the first data scan used?

The first scan read the Parquet file with a hand-written reader, because pyarrow
could not be installed in that session. Before that reader was deleted, each column it read
was fingerprinted with SHA-256. This script reads the file with pyarrow, fingerprints it the
same way and compares.

If every column matches, the two readers agree on every value, so the numbers from the first
scan stand. Once this has passed, the script has done its job and can be deleted.

Usage:  python tests/check_reader.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import hashlib
import sys

import numpy as np
import pandas as pd

from load import load_traffic

EXPECTED_ROWS = 2_283_685
EXPECTED = {
    "location_name": "b097dc655cb5e34e685efb97d376500db16c26dcb16edf2c18f0998c34f955b7",
    "camera_code": "25285004b73272fe03213d0d26d7a89ee840c0510104a367f9bc02564946d081",
    "bin_start_utc": "ec309b65c7433a3ea68f60207c10e3d55990f0041994262082c057051a30b06f",
    "vehicle_class": "0d9a6e10f933991d5da07e3697940963c81a94aee3fc311f4cb606e6c5df8347",
    "vehicles": "5d97b6062e8b691c17855b368ad6e8050557f752cc7d46b37d4f6667a485cb87",
    "moving_vehicles": "79c6f19f702004ab4471a3791fed67fae487d3a21fd652c3af01f266ba64d708",
    "stopped_vehicles": "54ff5fbc739d884041248400df3f00c3af8f97ba41d22ec17099b5eb6df08d68",
    "avg_speed_kmh": "e44c5580c286f70208bea2f59c41f024da8a971375feb7d24f229fbf461aa6d5",
    "wrong_way": "49e360ddb02e6207a67c8a54399ef9d30c39c37503920e2fffcaefc39ff17b76",
    "parking_violations": "6d2e3d7c0615369b17cef05ddcdf08542c67f91a2b203d853ce4ea1a9843cf3e",
    "speed_violations": "7853375b55f2075aaae64bce87dd93d2a61d071767274262f5af940786474af3",
    "pedestrian_zone_violations": "17e8ec7446814bc793566bbee3bfe40d1cae9c5274237b505e8a6078ee9c2e84",
}


def fingerprint(series):
    """SHA-256 of a column's values in file order, in a form that doesn't depend on the reader.

    Timestamps become whole microseconds since 1970, numbers become their 8-byte float values
    plus a list of which ones are missing, and text becomes the strings joined by a zero byte.
    """
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        us = (series - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(microseconds=1)
        raw = us.to_numpy("int64").tobytes()
    elif pd.api.types.is_numeric_dtype(series):
        a = series.to_numpy("float64", na_value=np.nan)
        raw = np.nan_to_num(a, nan=0.0).tobytes() + np.isnan(a).tobytes()
    else:
        raw = "\x00".join(series.astype(object).tolist()).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main(track_b_dir):
    df = load_traffic(track_b_dir, include_test=True)
    ok = len(df) == EXPECTED_ROWS
    print(f"rows: {len(df):,} (expected {EXPECTED_ROWS:,})  {'OK' if ok else 'MISMATCH'}")
    for col, want in EXPECTED.items():
        if col not in df.columns:
            print(f"  {col:28s} MISSING")
            ok = False
            continue
        same = fingerprint(df[col]) == want
        ok &= same
        print(f"  {col:28s} {str(df[col].dtype):22s} {'OK' if same else 'MISMATCH'}")
    extra = set(df.columns) - set(EXPECTED)
    if extra:
        print("  columns not checked:", sorted(extra))
    print("ALL COLUMNS MATCH" if ok else "SOMETHING DIFFERS: tell Claude which columns")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
