"""Retired (was tables.dropout_cameras). Replaced by clean.detect_dropout, used through
clean.without_dropout. See HISTORY.md, "Step 1, second version".

Used by the first versions of step1_predictability.py and step1_space.py, and by step2_calendar.py
(third version) and step2_weekly.py (second version), to drop the dropout cameras from volume
altogether. It judged whole cameras over a fixed period after a hand-picked date, so it couldn't
run on new data and threw away the 20 cameras' good bins along with the bad ones.
"""
import pandas as pd

from load import LOCAL_TZ


def dropout_cameras(vehicles, local_index, after="2026-10-08", threshold=0.5):
    """Provisional (Step 2.1 replaces it): cameras whose ':10, :25, :40, :55' bins carry less than
    `threshold` of the volume of the other bins, from local date `after` on."""
    late = local_index >= pd.Timestamp(after, tz=LOCAL_TZ)
    third = (local_index.minute % 15) == 10
    a = vehicles[late & third].mean()
    b = vehicles[late & ~third].mean()
    ratio = a / b
    return sorted(ratio.index[ratio < threshold]), ratio
